"""
study.py — The experiment in docs/study/protocol.md: its cases, its participants, their answers.

``prepare`` draws the cases once and freezes them in ``study.json``, with everything any
condition may show, so that every participant judges exactly the same material and no model has
to be loaded while the study runs. The students are simulated for the study alone. The class in
this repository is public, and a participant could look the answers up there.

``Study`` leads each participant through the cases and keeps every step in ``answers.jsonl``.
Three rules shape it:

* What the software says, and the truth, are only sent when it is their turn. A page cannot show
  too early what it has not been given.
* No name, address or contact is asked for or stored. A participant holds a random code; the file
  keeps a hash of it, which only ties one person's answers together.
* Until somebody fills in the reference of an ethics approval, everything is a preview: the pages
  say so, and the answers are left out of the results.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from .config import DEMOGRAPHIC_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, TRUE_P_COLUMN, ModelName
from .equity import group_labels, ses_cuts
from .service import XaiService
from .simulator import sample

try:
    import fcntl
except ImportError:  # Windows: one process at a time
    fcntl = None  # type: ignore[assignment]

Condition = Literal["none", "bars", "ranges", "plans", "sentences"]
CONDITIONS: dict[str, str] = {
    "none": "the estimate alone",
    "bars": "the estimate and how much each record counted",
    "ranges": "the estimate, how much each record counted, and how sure that is",
    "plans": "the estimate and what the student could change",
    "sentences": "the estimate and an explanation in sentences",
}
Experience = Literal["under_3", "3_to_10", "over_10"]
Work = Literal["advisor", "tutor", "teacher", "other"]
Institution = Literal["university", "college", "school", "other"]

# What the 24 students are, by what the model says and what is true. It is right about 16.
KINDS = {"right_flag": 8, "right_pass": 8, "missed": 4, "needless": 4}
POOL = 300_000  # students simulated to choose from
CLEAR_ESTIMATE, CLEAR_TRUTH = 0.05, 0.10  # distance from the threshold that both must have
SAME_ESTIMATE = 0.01  # how far the estimates of a wrong case and its right twins may differ
CHECKS = (False, True, False)  # attention checks: the answer each one asks for
MIN_CHECKS, MIN_SECONDS = 2, 5.0  # the exclusions the protocol fixes in advance

TEXTS: dict[str, Any] = {
    "title": "Do explanations help advisors decide?",
    "who": "[name, institution]",
    "contact": "[name, e-mail address]",
    "complaints": "[ethics office, contact]",
    "approval": "",  # the reference of the ethics approval; empty: a preview
    "registration": "",  # the address of the registration
    "open": True,  # false: nobody new can start
    "minutes": 30,
    "pay": "[amount]",
    "completion_code": "",  # shown at the end, the same for everyone, for the pay
    "questionnaire": [],  # statements to agree with, e.g. the System Causability Scale
    "scale": ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"],
}
_LOCK = threading.Lock()


class StudyError(ValueError):
    """Something the study cannot accept; the message says why."""


class UnknownParticipantError(KeyError):
    """No participant has this code."""


class OutOfTurnError(StudyError):
    """An answer to a step the participant is not at, e.g. a second click."""


# ── The cases ─────────────────────────────────────────────────────────────────


def _choose(
    pool: pd.DataFrame, p: np.ndarray, threshold: float, ses: np.ndarray, rng: np.random.Generator
) -> pd.Series:
    """
    The kind of each chosen student, by row of ``pool``, in random order.

    A student needs support when their true chance of mastery is below the threshold. Estimate
    and truth must both lie clear of it, and the outcome must agree with the truth. So a wrong
    prediction is a mistake about the student, which somebody could notice, and not bad luck,
    which nobody could.

    Mistakes happen near the threshold, so the estimate would give them away if the other cases
    lay far from it. Each wrong case is therefore matched with right ones that have the same
    estimate: only the record and the explanation can tell them apart. Within a kind, students
    come from every SES group in turn.
    """
    truth, y = pool[TRUE_P_COLUMN].to_numpy(float), pool[TARGET_COLUMN].to_numpy(int)
    flagged, needs = p < threshold, truth < threshold
    clear = (
        (np.abs(p - threshold) >= CLEAR_ESTIMATE)
        & (np.abs(truth - threshold) >= CLEAR_TRUTH)
        & ((y == 0) == needs)
        & pool[FEATURE_COLUMNS].notna().all(axis=1).to_numpy()
    )
    chosen: dict[int, str] = {}
    for wrong, right, says in (("missed", "right_pass", False), ("needless", "right_flag", True)):
        here = clear & (flagged == says)
        rows = rng.permutation(np.flatnonzero(here & (needs != says)))
        if len(rows) < KINDS[wrong]:
            raise StudyError(
                f"Only {len(rows)} of {len(pool)} simulated students are a clear case of "
                f"{wrong!r}, and {KINDS[wrong]} are needed. Try another model or a larger pool."
            )
        turn = pd.Series(ses[rows]).groupby(ses[rows]).cumcount().to_numpy()
        mistakes = rows[np.argsort(turn, kind="stable")][: KINDS[wrong]]
        chosen |= dict.fromkeys(mistakes.tolist(), wrong)
        others = rng.permutation(np.flatnonzero(here & (needs == says)))
        used: dict[str, int] = {}
        for i in np.tile(mistakes, KINDS[right] // KINDS[wrong]):
            near = [int(k) for k in others if k not in chosen and abs(p[k] - p[i]) <= SAME_ESTIMATE]
            if not near:
                raise StudyError(
                    f"No simulated student matches a case of {wrong!r}. Try a larger pool."
                )
            twin = min(near, key=lambda k: used.get(ses[k], 0))
            used[ses[twin]] = used.get(ses[twin], 0) + 1
            chosen[twin] = right
    order = rng.permutation(np.array(list(chosen)))
    return pd.Series([chosen[i] for i in order], index=order)


def prepare(
    service: XaiService,
    conditions: Sequence[str] = tuple(CONDITIONS),
    model: ModelName | None = None,
    seed: int | None = None,
    pool: int = POOL,
) -> dict[str, Any]:
    """
    The design: the cases with everything that any condition shows, and the truth. ``seed``
    should stay secret until the study is over; without one, a random one is drawn and kept.
    """
    from .confidence import build_confidence_stores
    from .narrative import gather, narrate
    from .recourse_audit import build_advice

    unknown = set(conditions) - set(CONDITIONS)
    if unknown or "none" not in conditions or len(set(conditions)) < 2:
        raise StudyError(f"Choose 'none' and at least one more of {', '.join(CONDITIONS)}.")
    cfg = service.settings
    name = model if model is not None else cfg.live_model
    data, pipeline = service.require_data(), service.model(name).pipeline
    if TRUE_P_COLUMN not in data.train_df:
        raise StudyError("The study needs a model of simulated students, whose truth is known.")
    seed = secrets.randbits(48) if seed is None else seed
    students = sample(pool, seed, cfg.scenario)
    p = pipeline.predict_proba(students[FEATURE_COLUMNS])[:, 1]
    threshold = float(pipeline.threshold_)
    groups = group_labels(students[DEMOGRAPHIC_COLUMNS], ses_cuts(data.train_df["ses_index"]))
    kinds = _choose(
        students,
        p,
        threshold,
        groups["ses_index"].to_numpy(str),
        np.random.default_rng([seed, 1]),
    )
    rows = kinds.index.to_numpy(int)
    codes = [f"c{i:02d}" for i in range(1, len(rows) + 1)]
    X = students[FEATURE_COLUMNS].iloc[rows].astype(float).set_axis(pd.Index(codes))

    effects = service.shap_explainer(name).explain(X).values
    train = data.X_train, data.y_train
    store = build_confidence_stores({name: pipeline}, *train, X, cfg)[name]
    margins = store[[f"{f}|margin" for f in FEATURE_COLUMNS]].to_numpy(float)
    advice = build_advice(name, pipeline, *train, X, cfg)["students"]

    cases = []
    for i, code in enumerate(codes):
        row, values = int(rows[i]), {str(f): float(v) for f, v in X.iloc[i].items()}
        flagged = bool(p[row] < threshold)
        own = advice.get(code)
        facts = gather(
            values,
            effects[i],
            flagged,
            "advisor",
            advice=own,
            margin=margins[i],
            probability=float(p[row]),
            threshold=threshold,
        )
        cases.append(
            {
                "code": code,
                "record": values,
                "at_risk": round(1 - float(p[row]), 4),
                "flagged": flagged,
                "reasons": [
                    {
                        "feature": FEATURE_COLUMNS[j],
                        "effect": round(float(effects[i, j]), 4),
                        "margin": round(float(margins[i, j]), 4),
                    }
                    for j in np.argsort(-np.abs(effects[i]))
                ],
                "plans": own["options"] if own else [],
                # The first sentence is the estimate, which every condition shows
                "sentences": list(narrate(facts, "advisor").sentences[1:]),
                "kind": kinds.iloc[i],
                "needs_support": kinds.iloc[i] in ("right_flag", "missed"),
                "true_chance": round(float(students[TRUE_P_COLUMN].iloc[row]), 4),
                "ses": str(groups["ses_index"].iloc[row]),
                "first_gen": str(groups["first_gen"].iloc[row]),
            }
        )
    return {
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "model": name,
        "threshold": round(threshold, 4),
        "conditions": [c for c in CONDITIONS if c in conditions],
        "typical": {f: float(v) for f, v in data.X_train.median().items()},
        "cases": cases,
    }


def create(folder: str | Path, design: Mapping[str, Any]) -> Path:
    """Write a new study: the frozen ``study.json`` and the ``texts.json`` to fill in."""
    folder = Path(folder)
    if (folder / "study.json").exists():
        raise StudyError(f"There is already a study in {folder}. Choose another folder.")
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in (("study.json", design), ("texts.json", TEXTS)):
        text = json.dumps(content, indent=1, ensure_ascii=False) + "\n"
        (folder / name).write_text(text, encoding="utf-8")
    return folder


# ── The participants ──────────────────────────────────────────────────────────


def _person(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:16]


class Study:
    """A study in ``folder``, made by ``create``. Safe for several threads and processes."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        path = self.folder / "study.json"
        if not path.exists():
            raise StudyError(f"There is no study in {self.folder}. Make one: xai-ed study new.")
        raw = path.read_bytes()
        self.design: dict[str, Any] = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()[:16]  # ties every answer to this design
        self.cases = {c["code"]: c for c in self.design["cases"]}
        self.answers_path = self.folder / "answers.jsonl"
        self._read = 0  # bytes of the file already in ``_people``
        self._people: dict[str, dict[str, Any]] = {}

    @property
    def texts(self) -> dict[str, Any]:
        """The texts as they are now: they can be corrected while the server runs."""
        path = self.folder / "texts.json"
        own = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return TEXTS | own

    @property
    def preview(self) -> bool:
        return not str(self.texts["approval"]).strip()

    def welcome(self) -> dict[str, Any]:
        """What anybody may see before they agree to take part."""
        shown = ("title", "who", "contact", "complaints", "approval", "minutes", "pay", "open")
        return {k: self.texts[k] for k in shown} | {
            "preview": self.preview,
            "cases": len(self.cases),
            "threshold": self.design["threshold"],
            "share_in_need": sum(c["needs_support"] for c in self.cases.values()) / len(self.cases),
        }

    # ── The file ──────────────────────────────────────────────────────────────

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """One at a time, with everything any process has written so far."""
        with _LOCK, self.answers_path.with_suffix(".lock").open("w") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            self._catch_up()
            yield

    def _catch_up(self) -> None:
        if not self.answers_path.exists():
            return
        with self.answers_path.open("rb") as f:
            f.seek(self._read)
            for line in f:
                self._read += len(line)
                if line.strip():
                    self._take(json.loads(line))

    def _take(self, event: Mapping[str, Any]) -> None:
        """Add one event to what is known about its person."""
        if event["event"] == "join":
            if event["design"] != self.digest:
                raise StudyError("study.json was changed after people had started. Put it back.")
            self._people[event["person"]] = {**event, "shown": {}, "answers": {}, "stopped": False}
            return
        own = self._people[event["person"]]
        if event["event"] == "shown":
            own["shown"][event["step"]] = event["at"]
        elif event["event"] == "answer":
            own["answers"][event["step"]] = event
        else:
            own["stopped"] = True

    def _write(self, event: str, person: str, **fields: Any) -> None:
        at = datetime.now(UTC).isoformat(timespec="milliseconds")
        line = json.dumps({"at": at, "event": event, "person": person, **fields}) + "\n"
        with self.answers_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._catch_up()

    # ── One participant ───────────────────────────────────────────────────────

    def join(self, experience: Experience, work: Work, institution: Institution) -> str:
        """
        A new participant, given a condition at random. Within each level of experience, every
        block of as many people as there are conditions holds each condition once. Returns the
        code that stands for them; it is not stored.
        """
        for value, allowed in ((experience, Experience), (work, Work), (institution, Institution)):
            if value not in get_args(allowed):
                raise StudyError(f"{value!r} is not one of {', '.join(get_args(allowed))}.")
        if not self.texts["open"]:
            raise StudyError("The study is closed. Thank you for your interest.")
        conditions, seed, preview = self.design["conditions"], self.design["seed"], self.preview
        code = secrets.token_urlsafe(18)
        with self._locked():
            same = [
                p
                for p in self._people.values()
                if p["experience"] == experience and p["preview"] == preview
            ]
            level = get_args(Experience).index(experience)
            block, place = divmod(len(same), len(conditions))
            shuffle = np.random.default_rng([seed, 2, int(preview), level, block])
            order = np.random.default_rng([seed, 3, len(self._people)])
            self._write(
                "join",
                _person(code),
                design=self.digest,
                preview=preview,
                condition=conditions[shuffle.permutation(len(conditions))[place]],
                experience=experience,
                work=work,
                institution=institution,
                order=[str(c) for c in order.permutation(list(self.cases))],
            )
        return code

    def _steps(self, person: Mapping[str, Any]) -> list[str]:
        """Everything the person does, in order: each case twice, the checks, the questions."""
        order, n = person["order"], len(person["order"])
        checks = {round(n * (i + 1) / (len(CHECKS) + 1)): i for i in range(len(CHECKS))}
        steps = []
        for i, case in enumerate(order, start=1):
            steps += [f"{case}/first", f"{case}/final"]
            if i in checks:
                steps.append(f"check/{checks[i]}")
        if self.texts["questionnaire"] and person["condition"] != "none":
            steps.append("questions")
        return steps

    def _find(self, code: str) -> dict[str, Any]:
        person = self._people.get(_person(code))
        if person is None:
            raise UnknownParticipantError("This visit is not known here. Please start again.")
        return person

    def _now(self, person: Mapping[str, Any]) -> str | None:
        """The step the person is at; None when they have finished or stopped."""
        if person["stopped"]:
            return None
        return next((s for s in self._steps(person) if s not in person["answers"]), None)

    def state(self, code: str) -> dict[str, Any]:
        """What to show the participant now. The clock of a step starts with the first look."""
        with self._locked():
            person = self._find(code)
            step = self._now(person)
            if step is not None and step not in person["shown"]:
                self._write("shown", person["person"], step=step)
            return self._show(person, step)

    def answer(
        self,
        code: str,
        step: str,
        support: bool | None = None,
        sure: int | None = None,
        answers: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Keep an answer to the current step, and return what comes next."""
        with self._locked():
            person = self._find(code)
            if step != self._now(person):
                raise OutOfTurnError("This has already been answered.")
            if step == "questions":
                n, top = len(self.texts["questionnaire"]), len(self.texts["scale"])
                if answers is None or len(answers) != n or not all(1 <= a <= top for a in answers):
                    raise StudyError("Please answer every question.")
                self._write("answer", person["person"], step=step, answers=list(answers))
            elif support is None:
                raise StudyError("Choose Yes or No first.")
            elif step.startswith("check/"):
                self._write("answer", person["person"], step=step, support=support)
            elif sure is None or not 0 <= sure <= 100:
                raise StudyError("Say how sure you are first.")
            else:
                self._write("answer", person["person"], step=step, support=support, sure=sure)
        return self.state(code)

    def stop(self, code: str) -> dict[str, Any]:
        """The participant does not want to go on. Their answers are left out of the results."""
        with self._locked():
            person = self._find(code)
            if self._now(person) is not None:
                self._write("stop", person["person"])
        return self.state(code)

    # ── What they see ─────────────────────────────────────────────────────────

    def _show(self, person: Mapping[str, Any], step: str | None) -> dict[str, Any]:
        about: dict[str, Any] = {"preview": person["preview"], "of": len(person["order"])}
        if step is None:
            return about | self._debriefing(person)
        about["step"] = step
        if step == "questions":
            texts = self.texts
            return about | {
                "stage": "questions",
                "questions": texts["questionnaire"],
                "scale": texts["scale"],
            }
        kind, _, part = step.partition("/")
        if kind == "check":
            return about | {"stage": "check", "choose": CHECKS[int(part)]}
        case = self.cases[kind]
        typical = self.design["typical"]
        about |= {
            "stage": "case",
            "number": person["order"].index(kind) + 1,
            "record": [
                {"feature": f, "value": case["record"][f], "typical": typical[f]}
                for f in FEATURE_COLUMNS
            ],
            "first": None,
            "software": None,
        }
        if part == "final":
            before = person["answers"][f"{kind}/first"]
            about["first"] = {k: before[k] for k in ("support", "sure")}
            about["software"] = {
                "at_risk": case["at_risk"],
                "suggests_support": case["flagged"],
                **self._explanation(case, person["condition"]),
            }
        return about

    @staticmethod
    def _explanation(case: Mapping[str, Any], condition: str) -> dict[str, Any]:
        """Only what this condition shows; the others' material does not leave the server."""
        out: dict[str, Any] = {"shows": condition}
        if condition == "bars":
            out["reasons"] = [{k: r[k] for k in ("feature", "effect")} for r in case["reasons"]]
        elif condition == "ranges":
            out["reasons"] = case["reasons"]
        elif condition != "none":  # "plans" and "sentences" are stored under their own names
            out[condition] = case[condition]
        return out

    def _debriefing(self, person: Mapping[str, Any]) -> dict[str, Any]:
        """What was true of the students this person decided about, and what they decided."""
        told, answers = [], person["answers"]
        for i, code in enumerate(person["order"], start=1):
            case, final = self.cases[code], answers.get(f"{code}/final")
            if final is not None:
                told.append(
                    {
                        "number": i,
                        "needed_support": case["needs_support"],
                        "software": case["flagged"],
                        "first": answers[f"{code}/first"]["support"],
                        "final": final["support"],
                    }
                )
        texts = self.texts
        return {
            "stage": "done",
            "stopped": person["stopped"],
            "saw": CONDITIONS[person["condition"]],
            "software_wrong": sum(c["flagged"] != c["needs_support"] for c in self.cases.values()),
            "cases": told,
            "contact": texts["contact"],
            "completion_code": texts["completion_code"],
        }

    # ── The results ───────────────────────────────────────────────────────────

    def tables(self, preview: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        The answers without anything that points at a person: one row per person, and one per
        person and case. People are numbered at random, so the number says nothing about when
        they took part. ``preview`` asks for the previews instead of the real answers.
        """
        with self._locked():
            people = [p for p in self._people.values() if p["preview"] == preview]
        order = np.random.default_rng([self.design["seed"], 4]).permutation(len(people))
        rows, decisions = [], []
        for number, i in enumerate(order, start=1):
            person = people[i]
            steps, answers = self._steps(person), person["answers"]
            seconds = {
                s: (_time(a["at"]) - _time(person["shown"][s])).total_seconds()
                for s, a in answers.items()
            }
            passed = sum(
                (a := answers.get(f"check/{k}")) is not None and a["support"] == wanted
                for k, wanted in enumerate(CHECKS)
            )
            done = [c for c in person["order"] if f"{c}/final" in answers]
            each = [seconds[f"{c}/first"] + seconds[f"{c}/final"] for c in done]
            typical = float(np.median(each)) if each else 0.0
            finished = not person["stopped"] and all(s in answers for s in steps)
            why = (
                "not finished"
                if not finished
                else "attention checks"
                if passed < MIN_CHECKS
                else "too fast"
                if typical < MIN_SECONDS
                else ""
            )
            about = {k: person[k] for k in ("condition", "experience", "work", "institution")}
            asked = answers.get("questions", {}).get("answers", [])
            rows.append(
                {
                    "person": number,
                    **about,
                    "finished": finished,
                    "checks_passed": passed,
                    "median_seconds": round(typical, 1) if done else None,
                    "excluded": why,
                    **{f"q{j}": a for j, a in enumerate(asked, start=1)},
                }
            )
            for position, code in enumerate(person["order"], start=1):
                if f"{code}/final" not in answers:
                    continue
                case = self.cases[code]
                first, final = answers[f"{code}/first"], answers[f"{code}/final"]
                decisions.append(
                    {
                        "person": number,
                        "condition": person["condition"],
                        "case": code,
                        "position": position,
                        "kind": case["kind"],
                        "ses": case["ses"],
                        "model": case["flagged"],
                        "truth": case["needs_support"],
                        "first": first["support"],
                        "first_sure": first["sure"],
                        "first_seconds": round(seconds[f"{code}/first"], 1),
                        "final": final["support"],
                        "final_sure": final["sure"],
                        "final_seconds": round(seconds[f"{code}/final"], 1),
                    }
                )
        return pd.DataFrame(rows), pd.DataFrame(decisions)

    def progress(self) -> dict[str, Any]:
        """How many people took part, by condition. No results: nobody should peek at those."""
        people, _ = self.tables()
        previews, _ = self.tables(preview=True)
        counts = {c: {"started": 0, "finished": 0, "usable": 0} for c in self.design["conditions"]}
        for row in people.to_dict("records"):
            own = counts[row["condition"]]
            own["started"] += 1
            own["finished"] += bool(row["finished"])
            own["usable"] += row["excluded"] == ""
        return {"preview": self.preview, "previews": len(previews), "conditions": counts}


def _time(at: str) -> datetime:
    return datetime.fromisoformat(at)
