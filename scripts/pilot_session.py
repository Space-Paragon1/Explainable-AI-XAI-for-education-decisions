"""
pilot_session.py — Set up the sessions of docs/pilot/usability-sessions.md, and add them up.

    python scripts/pilot_session.py new P1      # a session for advisor P1, on an empty log
    python scripts/pilot_session.py summary     # every session so far, and the stop rule

Each session gets a folder in ``outputs/sessions`` with its own decision log and key file, the
models of the current run, a sheet for whoever leads the session (which students to use, and
what is true about them) and ``results.csv`` to fill in. Use codes, never names.
"""

from __future__ import annotations

import argparse
import csv
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_ed.access import KeyRing
from xai_ed.config import TRUE_P_COLUMN
from xai_ed.oversight import CONTEST, OversightLog
from xai_ed.service import XaiService
from xai_ed.settings import Settings

SHARED = ("models", "metrics", "explanations", "splits.json")  # read, never written, by the app
CAPACITY = 5  # task 1 asks for five students
TASKS = {
    "task1": "“You have time for five students today. Who are they, and why?”",
    "task2": "“Tell me about {A} as you would tell a colleague.”",
    "task3": "“What would you suggest to {A}? What would the university do first?”",
    "task4": "“{B}: what does the screen say, and what do you do?”",
    "task5": "“{C} has told you they passed a similar course last year. Record what you decide.”",
    "task6": "“A student objects to being flagged. Deal with it.”",
}
DONE = ("alone", "help", "no")
SUS = [f"sus{i}" for i in range(1, 11)]
MUST = ("task4", "task5")  # the stop rule
ENOUGH, MAX_FAIL = 5, 0.2
OBJECTION = "I was ill for two weeks and handed in a note. My attendance looks worse than it was."


class SessionError(ValueError):
    """A session that cannot be set up or read; the message says why."""


@dataclass(frozen=True)
class Case:
    """A student used in a task: what the model says, and what is true."""

    student_id: str
    estimate: float
    truth: float


def pick(service: XaiService, model: str) -> dict[str, Case]:
    """
    The students of the tasks, all flagged. A: the model is sure and right, and there is a plan
    and support. B: the model cannot tell. C: the model is sure and wrong. D: objects.
    """
    data = service.require_data()
    if TRUE_P_COLUMN not in data.test_df:
        raise SessionError("Sessions need simulated students: only there is the truth known.")
    pipeline = service.model(model).pipeline
    p = pd.Series(pipeline.predict_proba(data.X_test)[:, 1], index=data.X_test.index.astype(str))
    truth = data.test_df[TRUE_P_COLUMN].set_axis(data.test_df.index.astype(str))
    rule = service.conformal(model)
    if rule is None:
        raise SessionError(f"{model} has no conformal sets. Run the evaluate stage first.")
    unsure = pd.Series({s: rule.for_student(v)["refer_to_human"] for s, v in p.items()})
    advice = service.all_advice(model) or {}

    def helped(s: str) -> bool:
        entry = advice.get(s) or {}
        return bool(entry.get("support") and entry.get("options"))

    flagged = p[p < pipeline.threshold_].sort_values(kind="stable").index
    sure = [s for s in flagged if not unsure[s]]
    found = {
        "A": next((s for s in sure if truth[s] < 0.5 and helped(s)), None),
        "B": next((s for s in flagged if unsure[s]), None),
        "C": max((s for s in sure if truth[s] > 0.5), key=lambda s: truth[s], default=None),
    }
    found["D"] = next((s for s in sure if s not in found.values()), None)
    missing = [k for k, s in found.items() if s is None]
    if missing:
        raise SessionError(f"This run has no student for {', '.join(missing)}. Try other data.")
    return {k: Case(s, float(p[s]), float(truth[s])) for k, s in found.items() if s is not None}


def _share(source: Path, target: Path) -> None:
    """A link to a part of the run, or a copy where links are not allowed (Windows)."""
    try:
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    except OSError:
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)


def _sheet(code: str, folder: Path, cases: dict[str, Case], start: str) -> str:
    who = {k: c.student_id for k, c in cases.items()}
    means = {
        "A": "the model is sure, and right",
        "B": "the model cannot tell",
        "C": "the model is sure, and **wrong**",
        "D": "has objected",
    }
    lines = [
        f"# Session {code}",
        "",
        "For the person who leads the session. **Do not show this page to the advisor.**",
        "",
        "| | Student | Chance of mastery, by the model | In truth | |",
        "|---|---|---|---|---|",
        *(
            f"| {k} | {c.student_id} | {c.estimate:.0%} | {c.truth:.0%} | {means[k]} |"
            for k, c in cases.items()
        ),
        "",
        "Start the app in the project folder, then open <http://localhost:8000/app/> and sign in "
        "with the key that was shown when the session was made:",
        "",
        "```bash",
        start,
        "```",
        "",
        "## Tasks",
        "",
        *(f"{i}. {text.format(**who)}" for i, text in enumerate(TASKS.values(), start=1)),
        "",
        f"Afterwards fill in `{folder.name}/results.csv`. For a task, `value` is `alone`, `help` "
        "or `no`; for the ten questions of the usability scale it is 1 to 5.",
        "",
    ]
    return "\n".join(lines)


def new(settings: Settings, code: str) -> tuple[Path, str]:
    """The folder of a new session, and the advisor's key, which is shown only now."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", code):
        raise SessionError("Use a short code such as P1: letters, digits, - and _. Never a name.")
    folder = settings.outputs_dir.resolve() / "sessions" / code
    if folder.exists():
        raise SessionError(f"Session {code} exists already: {folder}")
    cases = pick(XaiService(settings), settings.live_model)
    folder.mkdir(parents=True)
    for name in SHARED:
        source = settings.outputs_dir / name
        if source.exists():
            _share(source, folder / name)
    OversightLog(folder / "oversight" / "log.jsonl").contest(
        cases["D"].student_id, OBJECTION, ["attendance_rate"]
    )
    key = KeyRing(folder / "keys.json").add(code, "advisor")
    start = (
        f"XAI_ED_OUTPUTS_DIR={shlex.quote(str(folder))} "
        f"XAI_ED_API_KEYS_FILE={shlex.quote(str(folder / 'keys.json'))} "
        f"XAI_ED_ADVISOR_CAPACITY={CAPACITY} make api"
    )
    (folder / "session.md").write_text(_sheet(code, folder, cases, start), encoding="utf-8")
    with (folder / "results.csv").open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["item", "value", "minutes", "said"])
        rows.writerows([[item, "", "", ""] for item in (*TASKS, *SUS)])
    # What the summary checks against the log
    (folder / "cases.csv").write_text(
        "case,student_id\n" + "".join(f"{k},{c.student_id}\n" for k, c in cases.items()),
        encoding="utf-8",
    )
    return folder, key


def read(folder: Path) -> dict[str, str]:
    """The filled-in values of one session, by item; what is still empty is left out."""
    with (folder / "results.csv").open(newline="", encoding="utf-8-sig") as f:
        values = {r["item"]: (r["value"] or "").strip().lower() for r in csv.DictReader(f)}
    values = {k: v for k, v in values.items() if v}
    for item, v in values.items():
        allowed = DONE if item in TASKS else ("1", "2", "3", "4", "5")
        if item not in (*TASKS, *SUS) or v not in allowed:
            raise SessionError(f"{folder.name}: {item} is {v!r}; expected {', '.join(allowed)}.")
    return values


def usability(values: dict[str, str]) -> float | None:
    """The System Usability Scale, 0–100: None unless all ten questions were answered."""
    if any(q not in values for q in SUS):
        return None
    marks = [int(values[q]) for q in SUS]
    return 2.5 * sum(m - 1 if i % 2 == 0 else 5 - m for i, m in enumerate(marks))


def logged(folder: Path) -> dict[str, bool]:
    """What the decision log says about the two tasks that leave a trace."""
    cases = pd.read_csv(folder / "cases.csv", index_col="case")["student_id"].astype(str)
    log = OversightLog(folder / "oversight" / "log.jsonl")
    decision = log.latest_decisions().get(cases["C"])
    return {
        "task5": decision is not None and decision["overrides"],
        "task6": all(c["answer"] is not None for c in log.contests() if c["kind"] == CONTEST),
    }


def _range(k: int, n: int) -> str:
    """95% interval of a share (Wilson), honest for a handful of people."""
    z, p = 1.96, k / n
    middle, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    low, high = (middle - half) / (1 + z**2 / n), (middle + half) / (1 + z**2 / n)
    return f"{max(low, 0):.0%} to {min(high, 1):.0%}"


def summary(sessions: Path) -> str:
    """Every session with results: tasks, usability, and whether a pilot may start."""
    folders = sorted(p.parent for p in sessions.glob("*/results.csv"))
    held = {f.name: read(f) for f in folders}
    held = {k: v for k, v in held.items() if v}
    if not held:
        return "No session has results yet."
    out = [f"Sessions with results: {len(held)}", ""]
    out += [
        "| Task | Alone | With help | Not done | Alone, 95% interval |",
        "|---|---|---|---|---|",
    ]
    for i, task in enumerate(TASKS, start=1):
        got = [v[task] for v in held.values() if task in v]
        if got:
            counts = " | ".join(str(got.count(d)) for d in DONE)
            out.append(f"| {i} | {counts} | {_range(got.count('alone'), len(got))} |")
    scores = [s for v in held.values() if (s := usability(v)) is not None]
    if scores:
        out += ["", f"Usability (0–100): {np.mean(scores):.0f} on average, {len(scores)} answered"]
    for name, values in held.items():
        for task, seen in logged(sessions / name).items():
            if task in values and (values[task] != "no") != seen:
                out.append(
                    f"Check {name}, {task}: the sheet says {values[task]}, the log does not."
                )
    whole = [v for v in held.values() if all(t in v for t in MUST)]
    failed = sum(any(v[t] != "alone" for t in MUST) for v in whole)
    out += ["", f"Stop rule: {failed} of {len(whole)} advisors did not do task 4 or 5 alone."]
    if whole and failed / len(whole) > MAX_FAIL:
        out.append("**Do not start a pilot.** Fix the screens, then hold new sessions.")
    elif len(whole) < ENOUGH:
        out.append(f"Too early to decide: hold at least {ENOUGH} sessions.")
    else:
        out.append("The stop rule does not stand in the way of a pilot.")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Usability sessions with advisors.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("new", help="Set up a session").add_argument("code", help="Such as P1")
    sub.add_parser("summary", help="Add up the sessions so far")
    args = parser.parse_args()
    settings = Settings()
    try:
        if args.command == "summary":
            print(summary(settings.outputs_dir / "sessions"))
            return 0
        folder, key = new(settings, args.code)
    except SessionError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Sheet for you:      {folder / 'session.md'}")
    print(f"Results to fill in: {folder / 'results.csv'}")
    print(f"Key for {args.code}, shown only now: {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
