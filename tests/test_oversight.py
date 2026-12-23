"""
test_oversight.py — Decisions, contests and answers, in a log that shows tampering.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from xai_ed.oversight import OversightError, OversightLog


@pytest.fixture
def log(tmp_path):
    return OversightLog(tmp_path / "oversight" / "log.jsonl")


def test_overruling_needs_a_reason_and_agreeing_does_not(log):
    assert not log.decide("S1", "ebm", flagged=True, support=True, by="ada")["overrides"]
    with pytest.raises(OversightError, match="needs a reason"):
        log.decide("S1", "ebm", flagged=True, support=False, by="ada")
    with pytest.raises(OversightError, match="note"):
        log.decide("S1", "ebm", True, False, by="ada", reason="other")
    with pytest.raises(OversightError, match="Unknown reason"):
        log.decide("S1", "ebm", True, True, by="ada", reason="a whim")
    entry = log.decide("S1", "ebm", True, False, by="ada", reason="already_supported")
    assert entry["overrides"] and log.latest_decisions()["S1"]["id"] == entry["id"]
    assert len(log.entries()) == 2  # what was refused is not in the log


def test_a_contest_is_answered_once_with_an_explanation(log):
    with pytest.raises(OversightError, match="what is wrong"):
        log.contest("S1", "  ")
    contest = log.contest("S1", "I was ill that week", ["attendance_rate"])
    assert log.contests("S1")[0]["answer"] is None and log.contests("S2") == []
    with pytest.raises(OversightError, match="explain"):
        log.answer(contest["id"], "decision_kept", by="ada")
    with pytest.raises(OversightError, match="Unknown outcome"):
        log.answer(contest["id"], "ignored", by="ada", note="no")
    log.answer(contest["id"], "record_corrected", by="ada", note="Two absences were excused.")
    assert log.contests()[0]["answer"]["outcome"] == "record_corrected"
    with pytest.raises(OversightError, match="already"):
        log.answer(contest["id"], "decision_kept", by="bob", note="again")
    with pytest.raises(OversightError, match="no contest"):
        log.answer("nothing", "decision_kept", by="bob", note="again")


@pytest.mark.parametrize("change", ["edit", "delete", "swap"])
def test_tampering_breaks_the_chain(log, change):
    for i in range(4):
        log.decide(f"S{i}", "ebm", True, True, by="ada")
    assert log.verify() is None
    lines = log.path.read_text().splitlines()
    if change == "edit":
        entry = json.loads(lines[1])
        lines[1] = json.dumps({**entry, "support": False})
    elif change == "delete":
        del lines[1]
    else:
        lines[1], lines[2] = lines[2], lines[1]
    log.path.write_text("\n".join(lines) + "\n")
    assert log.verify() == 2
    assert log.summary()["first_broken_line"] == 2


def test_many_writers_keep_one_chain(log):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: log.contest(f"S{i}", "please look"), range(40)))
    assert len(log.entries()) == 40 and log.verify() is None


def test_the_summary_says_who_is_overruled_and_why(log):
    log.decide("S1", "ebm", True, True, by="ada")
    log.decide("S2", "ebm", True, False, by="ada", reason="record_wrong")
    log.decide("S3", "ebm", False, True, by="ada", reason="knows_more", note="new job")
    log.contest("S4", "not me")
    s = log.summary()
    assert s["models"]["ebm"] == {
        "decisions": 3,
        "overruled": 2,
        "support_added": 1,
        "support_withheld": 1,
        "reasons": {"record_wrong": 1, "knows_more": 1},
    }
    assert s["contests"] == s["open_contests"] == 1
    assert log.table().iloc[0]["student_id"] == "S4"
    with pytest.raises(OversightError, match="under"):
        log.contest("S5", "x" * 5000)
