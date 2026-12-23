"""
events.py — From a learning platform's activity log (xAPI) to a class list.

xAPI statements say who did what and when. ``class_list`` adds them up into the features the
models read, as they stood at the end of a given week; whatever happened later is ignored, so a
model never sees the future.

==========================  =====================================================
Feature                     Statements it is made of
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

A student without a single statement is not in the log, yet may need help most. Pass the
``roster`` so that they are in the list.
"""

from __future__ import annotations

import json
import re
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
DURATION = re.compile(
    r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?"
)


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
    """A JSON array, a ``{"statements": [...]}`` answer of a record store, or JSON lines."""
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
    return found


def read_events(source: str | Path | bytes) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    One row per usable statement, and why the others were left out. Voided statements and
    repeats of one ID are dropped. Students are known by ``actor.account.name``; statements
    that name them by e-mail address are refused, to keep addresses out of the records.
    """
    statements = _statements(source)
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
                }
            )
            seen.add(s.get("id", ""))
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            what = f"no {e.args[0]}" if isinstance(e, KeyError) else str(e)
            problems.append({"statement": number, "problem": what})
    columns = [ID_COLUMN, "at", "verb", "activity", "kind", "score", "minutes"]
    return pd.DataFrame(rows, columns=columns), problems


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
    quizzes = e[(e["kind"] == "quiz") & e["score"].notna()]
    weekly = quizzes.assign(week=(quizzes["at"] - plan.begin).dt.days // 7)
    scores = weekly.groupby([ID_COLUMN, "week"])["score"].mean().groupby(level=0).mean()
    touched = _different(practice).reindex(ids, fill_value=0)
    last = e.groupby(ID_COLUMN)["at"].max().reindex(ids)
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
        if feature not in out:
            out[feature] = np.nan  # a survey records it, not a log
    return out[FEATURE_COLUMNS]


def _different(rows: pd.DataFrame) -> pd.Series:
    return rows.groupby(ID_COLUMN)["activity"].nunique()
