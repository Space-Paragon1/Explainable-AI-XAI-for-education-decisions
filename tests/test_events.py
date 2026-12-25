"""test_events.py — Activity logs become the features the models read, and never the future."""

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from xai_ed.config import FEATURE_COLUMNS
from xai_ed.events import KINDS, VERBS, CoursePlan, class_list, minutes, read_events
from xai_ed.intake import IntakeError, read_students

PLAN = CoursePlan(date(2026, 9, 7), weeks=2, sessions=4, practice=5, placement="urn:placement")
TYPES = {kind: iri for iri, kind in KINDS.items()}


def say(student, verb, activity, kind="other", day=0.5, **result):
    at = datetime(2026, 9, 7, tzinfo=UTC) + timedelta(days=day)
    definition = {"definition": {"type": TYPES[kind]}} if kind in TYPES else {}
    return {
        "id": f"{student}-{verb}-{activity}-{day}",
        "actor": {"account": {"homePage": "https://lms.test", "name": student}},
        "verb": {"id": VERBS + verb},
        "object": {"id": activity, **definition},
        "timestamp": at.isoformat(),
        **({"result": result} if result else {}),
    }


def features(statements, roster=None, plan=PLAN):
    events, problems = read_events("\n".join(map(json.dumps, statements)).encode())
    assert not problems
    return class_list(events, plan, roster)


def test_a_log_adds_up_to_the_features():
    table = features(
        [
            say("a", "scored", "urn:placement", "quiz", day=-3, score={"scaled": 0.6}),
            say("a", "attended", "m1", "meeting", duration="PT1H"),
            say("a", "attended", "m1", "meeting", day=0.6),  # the same class twice
            say("a", "attended", "m2", "meeting", day=3),
            say("a", "completed", "p1", "practice", day=1, duration="PT30M"),
            say("a", "asked", "p2", "practice", day=2),
            say("a", "completed", "p2", "practice", day=2.1, duration="PT1H30M"),
            say("a", "scored", "q1", "quiz", day=3, score={"scaled": 0.5}),
            say("a", "scored", "q1", "quiz", day=3.5, score={"scaled": 0.7}),
            say("a", "scored", "q2", "quiz", day=9, score={"scaled": 1.0}, duration="PT20M"),
            say("a", "viewed", "page", day=10),
        ]
    ).loc["a"]
    assert table["study_time_min"] == pytest.approx((30 + 90 + 20) / 2)
    assert table["practice_completion_rate"] == pytest.approx(2 / 5)
    assert table["avg_quiz_score"] == pytest.approx((60 + 100) / 2)  # week by week
    assert table["quiz_attempts"] == 3
    assert table["hint_usage_rate"] == pytest.approx(1 / 2)
    assert table["attendance_rate"] == pytest.approx(2 / 4)
    assert table["days_since_last_activity"] == pytest.approx(4)
    assert table["prereq_mastery"] == pytest.approx(0.6)
    assert np.isnan(table["stress_index"]) and np.isnan(table["device_reliability"])


def test_the_future_is_not_used():
    known = [say("a", "completed", "p1", "practice", day=1)]
    later = [
        say("a", "completed", "p2", "practice", day=14.01, duration="PT5H"),
        say("a", "scored", "urn:placement", "quiz", day=20, score={"scaled": 1.0}),
    ]
    assert features(known).equals(features(known + later))


def test_students_who_did_nothing_are_listed_with_a_roster():
    log = [say("a", "completed", "p1", "practice")]
    assert list(features(log).index) == ["a"]
    quiet = features(log, roster=["b", "a"]).loc["b"]
    assert quiet["days_since_last_activity"] == 14 and quiet["attendance_rate"] == 0


def test_voided_repeated_and_unusable_statements():
    good = say("a", "completed", "p1", "practice")
    gone = say("a", "completed", "p2", "practice")
    void = say("a", "voided", gone["id"])
    mail = good | {"id": "m", "actor": {"mbox": "mailto:someone@example.org"}}
    clock = good | {"id": "t", "timestamp": "2026-09-08T10:00:00"}
    score = say("a", "scored", "q", "quiz", score={"scaled": 80})
    text = json.dumps({"statements": [good, good, gone, void, mail, clock, score, 7]})
    events, problems = read_events(text.encode())
    assert list(events["activity"]) == ["p1"]
    assert [p["statement"] for p in problems] == [5, 6, 7, 8]
    assert "account" in problems[0]["problem"] and "time zone" in problems[1]["problem"]
    assert "example.org" not in str(problems)


def test_files_that_are_no_log():
    with pytest.raises(IntakeError):
        read_events(b"not json")
    with pytest.raises(IntakeError):
        read_events(b"3")
    for bad in ("P1Y", "PT", "an hour"):
        with pytest.raises(ValueError):
            minutes(bad)
    assert minutes("P1DT1H1M30S") == pytest.approx(1440 + 61.5)
    with pytest.raises(ValueError):
        CoursePlan(date(2026, 9, 7), 0, 1, 1)


def test_the_command_writes_a_class_list_the_models_accept(tmp_path, capsys):
    from xai_ed.cli import main

    log, roster, out = tmp_path / "log.json", tmp_path / "ids.txt", tmp_path / "class.csv"
    log.write_text(json.dumps([say("a", "completed", "p1", "practice", duration="PT30M")]))
    roster.write_text("a\nb\n")
    base = ["events", str(log), str(out), "--start", "2026-09-07", "--weeks", "2"]
    base += ["--sessions", "4", "--practice", "5"]
    assert main([*base, "--roster", str(roster)]) == 0
    read = read_students(out)
    assert not read.problems and list(read.students.index) == ["a", "b"]
    assert list(read.students.columns) == FEATURE_COLUMNS
    assert main(base) == 0
    assert "did nothing at all" in capsys.readouterr().out


# ── Caliper ───────────────────────────────────────────────────────────────────

LMS = "https://lms.test"
ADA = {
    "id": f"{LMS}/users/7",
    "type": "Person",
    "otherIdentifiers": [
        {"type": "SystemIdentifier", "identifierType": "EmailAddress", "identifier": "a@b.test"},
        {"type": "SystemIdentifier", "identifierType": "AccountUserName", "identifier": "ada"},
        {"type": "SystemIdentifier", "identifierType": "SisSourcedId", "identifier": "S7"},
    ],
}
QUIZ = {"id": f"{LMS}/quiz/1", "type": "Assessment"}
TASK = {"id": f"{LMS}/task/1", "type": "AssignableDigitalResource"}


def event(kind, action, thing, day, actor=ADA, **more):
    at = datetime(2026, 9, 7, tzinfo=UTC) + timedelta(days=day)
    when = at.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    more = {"id": f"urn:uuid:{kind}-{action}-{day}"} | more
    return {
        "type": kind,
        "actor": actor,
        "action": action,
        "object": thing,
        "eventTime": when,
    } | more


def attempt(n, thing=None, **more):
    return {"id": f"{LMS}/attempt/{n}", "type": "Attempt", "assignee": ADA["id"]} | (
        {"assignable": (thing or QUIZ)["id"]} | more
    )


def grade(n, given, day, top=10):
    score = {"id": f"{LMS}/score/{n}-{day}", "type": "Score", "scoreGiven": given, "maxScore": top}
    teacher = {"id": f"{LMS}/users/1", "type": "Person"}
    return event("GradeEvent", "Graded", attempt(n), day, actor=teacher, generated=score)


def envelope(*events):
    return {"sensor": LMS, "sendTime": "2026-09-30T00:00:00.000Z", "data": list(events)}


def test_a_caliper_log_adds_up_too():
    log = [
        envelope(
            ADA,  # a thing described on its own is not an event
            event("AssignableEvent", "Submitted", TASK, 1, generated=attempt(9, duration="PT30M")),
            event("AssessmentEvent", "Started", QUIZ, 2),
            event(
                "AssessmentEvent", "Submitted", QUIZ, 2.1, generated=attempt(1, duration="PT20M")
            ),
        ),
        # Later things may be named by their address alone
        envelope(
            grade(1, 4, 3),
            grade(1, 6, 4),  # the same attempt, corrected
            grade(2, 10, 9),
            event("NavigationEvent", "NavigatedTo", f"{LMS}/page", 10, actor=ADA["id"]),
            grade(3, 0, 11),  # a teacher's grading is no sign of the student
            grade(1, 10, 20),  # after the two weeks: nobody knew this yet
        ),
    ]
    row = features(log).loc["S7"]
    assert row["practice_completion_rate"] == pytest.approx(1 / 5)
    assert row["study_time_min"] == pytest.approx((30 + 20) / 2)
    assert row["quiz_attempts"] == 3
    assert row["avg_quiz_score"] == pytest.approx((60 + 50) / 2)  # the weeks' averages
    assert row["days_since_last_activity"] == pytest.approx(4)
    # Caliper has no events for these: nothing is known, which is not the same as none
    assert np.isnan(row["attendance_rate"]) and np.isnan(row["hint_usage_rate"])


def test_the_time_an_attempt_took_can_come_from_its_start_and_end():
    times = {"startedAtTime": "2026-09-08T10:00:00.000Z", "endedAtTime": "2026-09-08T10:45:00.000Z"}
    done = event("AssignableEvent", "Completed", TASK, 1, generated=attempt(1, TASK, **times))
    assert features([envelope(done, done)]).loc["S7", "study_time_min"] == pytest.approx(45 / 2)


def test_unusable_caliper_events_are_named_and_software_is_nobody():
    mail = {"id": "mailto:ada@lms.test", "type": "Person"}
    app = {"id": f"{LMS}/app", "type": "SoftwareApplication"}
    text = json.dumps(
        envelope(
            event("ViewEvent", "Viewed", TASK, 1, actor={"id": f"{LMS}/users/8", "type": "Person"}),
            event("ViewEvent", "Viewed", TASK, 1.1, actor=mail),
            event("SessionEvent", "TimedOut", {"id": "s", "type": "Session"}, 1.2, actor=app),
            grade(1, 11, 2),
            event("ViewEvent", "Viewed", TASK, 1.3) | {"eventTime": "2026-09-08T10:00:00"},
            {k: v for k, v in event("ViewEvent", "Viewed", TASK, 1.4).items() if k != "action"},
        )
    )
    events, problems = read_events(text.encode())
    assert list(events["student_id"]) == ["8"]  # without a number of the institution's own
    assert [p["statement"] for p in problems] == [2, 4, 5, 6]
    assert "without a number" in problems[0]["problem"]
