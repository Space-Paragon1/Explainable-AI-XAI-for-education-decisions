"""
events.py — From a learning platform's activity log (xAPI or Caliper) to a class list.

Both kinds of log say who did what and when. ``class_list`` adds them up into the features the
models read, as they stood at the end of a given week; whatever happened later is ignored, so a
model never sees the future.

==========================  =====================================================
Feature                     xAPI statements it is made of
==========================  =====================================================
study_time_min              ``result.duration`` of everything but meetings, per week
practice_completion_rate    different *interactions* ``completed``, of those set
avg_quiz_score              ``result.score.scaled`` of *assessments*, week by week
quiz_attempts               assessments with a score
hint_usage_rate             interactions in which the student ``asked``, of those touched
attendance_rate             different *meetings* ``attended``, of those held
days_since_last_activity    from the last statement to the end of the week
prereq_mastery              the placement test's score, if it is named
stress_index, device_...    not in a log: left empty (a survey records them)
==========================  =====================================================

Caliper 1.2 has events for assignments (practice), assessments (attempts and their time) and
grades (scores), and none for attendance or hints: those two features are left empty as well.

A student without a single statement is not in the log, yet may need help most. Pass the
``roster`` so that they are in the list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS
from .intake import ID_COLUMN, IntakeError

VERBS = "http://adlnet.gov/expapi/verbs/"
KINDS = {
    "http://adlnet.gov/expapi/activities/meeting": "meeting",
    "http://adlnet.gov/expapi/activities/assessment": "quiz",
    "http://adlnet.gov/expapi/activities/interaction": "practice",
    "http://adlnet.gov/expapi/activities/cmi.interaction": "practice",
}
# Caliper: what a finished piece of work is, and which of a person's numbers is the institution's
WORK = {"AssessmentEvent": "quiz", "AssignableEvent": "practice"}
NUMBERS = ("SisSourcedId", "LisSourcedId", "OneRosterSourcedId", "AccountUserName")
NOT_IN_CALIPER = ("attendance_rate", "hint_usage_rate")
DURATION = re.compile(
    r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?"
)


COLUMNS = [ID_COLUMN, "at", "verb", "activity", "kind", "score", "minutes", "attempt"]


@dataclass(frozen=True)
class CoursePlan:
    """What was on offer up to the end of ``weeks``: rates are shares of it."""

    start: date
    weeks: int
    sessions: int
    practice: int
    placement: str | None = None  # the activity ID of the placement test

    def __post_init__(self) -> None:
        if min(self.weeks, self.sessions, self.practice) < 1:
            raise ValueError("weeks, sessions and practice must be at least 1")

    @property
    def end(self) -> datetime:
        return self.begin + timedelta(weeks=self.weeks)

    @property
    def begin(self) -> datetime:
        return datetime(self.start.year, self.start.month, self.start.day, tzinfo=UTC)


def minutes(duration: str) -> float:
    """An ISO 8601 duration in minutes (years and months have no fixed length: refused)."""
    found = DURATION.fullmatch(duration)
    if not found or not any(found.groups()):
        raise ValueError(f"not a duration: {duration!r}")
    d, h, m, s = (float(g or 0) for g in found.groups())
    return d * 1440 + h * 60 + m + s / 60


def _statements(source: str | Path | bytes) -> list[Any]:
    """
    A JSON array, a ``{"statements": [...]}`` answer of a record store, or JSON lines. Caliper
    events come in envelopes (``{"sensor": …, "data": [...]}``), which are opened.
    """
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
        try:
            found = json.loads(text)
        except json.JSONDecodeError:
            found = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise IntakeError("The file is neither JSON nor JSON lines.") from e
    if isinstance(found, dict):
        found = found.get("statements", [found])
    if not isinstance(found, list):
        raise IntakeError("The file holds no list of statements.")
    envelope = [isinstance(s, dict) and "sensor" in s and "data" in s for s in found]
    return [x for s, e in zip(found, envelope, strict=True) for x in (s["data"] if e else [s])]


def read_events(source: str | Path | bytes) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    One row per usable statement, and why the others were left out. Voided statements and
    repeats of one ID are dropped. Students are known by ``actor.account.name``; statements
    that name them by e-mail address are refused, to keep addresses out of the records.
    """
    statements = _statements(source)
    if any(isinstance(s, dict) and "eventTime" in s for s in statements):
        return _read_caliper(statements)
    voided = {
        s["object"].get("id")
        for s in statements
        if isinstance(s, dict)
        and isinstance(s.get("object"), dict)
        and isinstance(s.get("verb"), dict)
        and s["verb"].get("id") == VERBS + "voided"
    }
    rows: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, s in enumerate(statements, start=1):
        try:
            verb = s["verb"]["id"]
            if verb == VERBS + "voided" or (s.get("id") and s["id"] in voided | seen):
                continue
            if "account" not in s["actor"]:
                raise ValueError("no actor.account.name")
            when = datetime.fromisoformat(s["timestamp"])
            if when.tzinfo is None:
                raise ValueError("the timestamp has no time zone")
            result, thing = s.get("result", {}), s["object"]
            score = result.get("score", {}).get("scaled")
            if score is not None and not -1 <= float(score) <= 1:
                raise ValueError("score.scaled is outside -1 to 1")
            rows.append(
                {
                    ID_COLUMN: str(s["actor"]["account"]["name"]),
                    "at": when.astimezone(UTC),
                    "verb": verb.removeprefix(VERBS),
                    "activity": str(thing["id"]),
                    "kind": KINDS.get(thing.get("definition", {}).get("type", ""), "other"),
                    "score": np.nan if score is None else max(float(score), 0.0),
                    "minutes": minutes(result["duration"]) if "duration" in result else 0.0,
                    "attempt": None,
                }
            )
            seen.add(s.get("id", ""))
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            what = f"no {e.args[0]}" if isinstance(e, KeyError) else str(e)
            problems.append({"statement": number, "problem": what})
    return pd.DataFrame(rows, columns=COLUMNS), problems


def _entities(thing: Any) -> Iterator[dict[str, Any]]:
    """Everything described anywhere inside ``thing``."""
    if isinstance(thing, dict):
        yield thing
        thing = list(thing.values())
    if isinstance(thing, list):
        for part in thing:
            yield from _entities(part)


def _iri(thing: Any) -> str:
    """Caliper describes a thing once and may then name it by its address alone."""
    return str(thing["id"] if isinstance(thing, dict) else thing)


def _read_caliper(events: list[Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    ``read_events`` for Caliper 1.2. Students are known by the institution's number among their
    ``otherIdentifiers``, else by the last part of their address. A grade is a row of its own
    from the moment it was given: before that, nobody could have used it.
    """
    known: dict[str, dict[str, Any]] = {}
    numbers: dict[str, tuple[int, str]] = {}  # the best kind of number each person has
    for thing in _entities(events):
        if isinstance(thing.get("id"), str):
            known[thing["id"]] = known.get(thing["id"], {}) | thing
        for other in thing.get("otherIdentifiers") or []:
            if isinstance(other, dict) and other.get("identifierType") in NUMBERS:
                found = NUMBERS.index(other["identifierType"]), str(other.get("identifier", ""))
                numbers[_iri(thing)] = min(found, numbers.get(_iri(thing), found))

    def about(thing: Any) -> dict[str, Any]:
        return known.get(_iri(thing), {}) | (thing if isinstance(thing, dict) else {})

    def student(person: Any) -> str:
        address = _iri(person)
        number = numbers[address][1] if address in numbers else address.rpartition("/")[2]
        if not number or "@" in number:
            raise ValueError("a person without a number")
        return number

    rows: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, e in enumerate(events, start=1):
        try:
            if "eventTime" not in e or e.get("id") in seen:
                continue  # a thing described on its own, or a repeat
            when = datetime.fromisoformat(e["eventTime"])
            if when.tzinfo is None:
                raise ValueError("the eventTime has no time zone")
            row = {
                "at": when.astimezone(UTC),
                "verb": str(e["action"]).lower(),
                "activity": _iri(e["object"]),
                "kind": "other",
                "score": np.nan,
                "minutes": 0.0,
                "attempt": None,
            }
            if e["type"] == "GradeEvent":
                attempt, score = about(e["object"]), about(e["generated"])
                share = float(score["scoreGiven"]) / float(score["maxScore"])
                if not 0 <= share <= 1:
                    raise ValueError("scoreGiven is outside 0 to maxScore")
                task = attempt["assignable"]
                row |= {ID_COLUMN: student(attempt["assignee"]), "attempt": _iri(e["object"])}
                row |= {"activity": _iri(task), "score": share}
                row["kind"] = "quiz" if about(task).get("type") == "Assessment" else "other"
            else:
                if about(e["actor"]).get("type", "Person") != "Person":
                    continue  # what the software did by itself, such as ending a session
                row[ID_COLUMN] = student(e["actor"])
                if e["type"] in WORK and e["action"] in ("Submitted", "Completed"):
                    quiz = about(e["object"]).get("type") == "Assessment"
                    row |= {"verb": "completed", "kind": "quiz" if quiz else WORK[e["type"]]}
                    row["minutes"] = _spent(about(e["generated"])) if e.get("generated") else 0.0
            rows.append(row)
            seen.add(e.get("id", ""))
        except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError) as x:
            what = f"no {x.args[0]}" if isinstance(x, KeyError) else str(x)
            problems.append({"statement": number, "problem": what})
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.attrs["not_recorded"] = NOT_IN_CALIPER
    return table, problems


def _spent(attempt: Mapping[str, Any]) -> float:
    """The minutes an attempt took, 0 when it does not say."""
    if attempt.get("duration"):
        return minutes(attempt["duration"])
    if attempt.get("startedAtTime") and attempt.get("endedAtTime"):
        begun, ended = (
            datetime.fromisoformat(attempt[k]) for k in ("startedAtTime", "endedAtTime")
        )
        return max((ended - begun).total_seconds() / 60, 0.0)
    return 0.0


def class_list(
    events: pd.DataFrame, plan: CoursePlan, roster: list[str] | None = None
) -> pd.DataFrame:
    """The features of every student at the end of ``plan.weeks``, indexed by ID."""
    in_time = events[events["at"] < plan.end]
    placed = in_time[in_time["activity"] == plan.placement]
    e = in_time[(in_time["at"] >= plan.begin) & (in_time["activity"] != plan.placement)]
    who = pd.Index(roster if roster is not None else sorted(set(in_time[ID_COLUMN])))
    ids = pd.Index(dict.fromkeys(map(str, who)), name=ID_COLUMN)

    def share(rows: pd.DataFrame, of: float | pd.Series) -> pd.Series:
        return (_different(rows).reindex(ids, fill_value=0) / of).clip(upper=1.0)

    practice, meetings = e[e["kind"] == "practice"], e[e["kind"] == "meeting"]
    quizzes = e[(e["kind"] == "quiz") & e["score"].notna()].sort_values("at", kind="stable")
    # An attempt that was graded again counts once, with the grade it had by then
    quizzes = quizzes[quizzes["attempt"].isna() | ~quizzes["attempt"].duplicated(keep="last")]
    weekly = quizzes.assign(week=(quizzes["at"] - plan.begin).dt.days // 7)
    scores = weekly.groupby([ID_COLUMN, "week"])["score"].mean().groupby(level=0).mean()
    touched = _different(practice).reindex(ids, fill_value=0)
    last = e[e["verb"] != "graded"].groupby(ID_COLUMN)["at"].max().reindex(ids)
    idle = (pd.Timestamp(plan.end) - last).dt.total_seconds() / 86400
    out = pd.DataFrame(index=ids)
    out["study_time_min"] = (
        e[e["kind"] != "meeting"].groupby(ID_COLUMN)["minutes"].sum().reindex(ids, fill_value=0)
        / plan.weeks
    )
    out["practice_completion_rate"] = share(
        practice[practice["verb"] == "completed"], plan.practice
    )
    out["avg_quiz_score"] = 100 * scores.reindex(ids)
    out["quiz_attempts"] = quizzes.groupby(ID_COLUMN).size().reindex(ids, fill_value=0)
    out["hint_usage_rate"] = share(practice[practice["verb"] == "asked"], touched.clip(lower=1))
    out["attendance_rate"] = share(meetings[meetings["verb"] == "attended"], plan.sessions)
    out["days_since_last_activity"] = idle.fillna(7.0 * plan.weeks)
    out["prereq_mastery"] = placed.groupby(ID_COLUMN)["score"].max().reindex(ids)
    for feature in FEATURE_COLUMNS:
        if feature not in out or feature in events.attrs.get("not_recorded", ()):
            out[feature] = np.nan  # a survey records it, not a log
    return out[FEATURE_COLUMNS]


def _different(rows: pd.DataFrame) -> pd.Series:
    return rows.groupby(ID_COLUMN)["activity"].nunique()
