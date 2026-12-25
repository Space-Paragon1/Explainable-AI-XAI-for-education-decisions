"""test_people.py — The tools for work with people: usability sessions and checked translations."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import language_sheet  # noqa: E402
import pilot_session as pilot  # noqa: E402

from xai_ed.access import KeyRing  # noqa: E402
from xai_ed.config import STRUCTURAL_FEATURES  # noqa: E402
from xai_ed.narrative import NAMES, PLURAL, YOUR  # noqa: E402
from xai_ed.oversight import OversightLog  # noqa: E402
from xai_ed.settings import Settings  # noqa: E402


@pytest.fixture(scope="module")
def run(pipeline_run, tmp_path_factory):
    """A copy of the small run, so that sessions leave the shared one alone."""
    outputs = tmp_path_factory.mktemp("sessions-run")
    for name in pilot.SHARED:
        source = pipeline_run.paths.outputs_dir / name
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, outputs / name)
    return Settings(data_dir=pipeline_run.paths.data_dir, outputs_dir=outputs, live_model="logreg")


@pytest.fixture(scope="module")
def session(run):
    return pilot.new(run, "P1")


def _fill(folder, **values):
    everything = dict.fromkeys(pilot.TASKS, "alone") | dict.fromkeys(pilot.SUS, "3") | values
    with (folder / "results.csv").open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["item", "value", "minutes", "said"])
        rows.writerows([[k, v, "", ""] for k, v in everything.items()])


def test_a_session_has_the_students_its_tasks_need(run):
    from xai_ed.service import XaiService

    service = XaiService(run)
    cases = pilot.pick(service, "logreg")
    assert len({c.student_id for c in cases.values()}) == 4
    threshold = service.model("logreg").pipeline.threshold_
    assert all(c.estimate < threshold for c in cases.values())  # all flagged
    rule = service.conformal("logreg")
    unsure = {k: rule.for_student(c.estimate)["refer_to_human"] for k, c in cases.items()}
    assert unsure == {"A": False, "B": True, "C": False, "D": False}
    assert cases["A"].truth < 0.5 < cases["C"].truth


def test_a_session_starts_empty_with_one_key_and_one_objection(run, session):
    folder, key = session
    caller = KeyRing(folder / "keys.json").caller(key)
    assert (caller.name, caller.role) == ("P1", "advisor")
    entries = OversightLog(folder / "oversight" / "log.jsonl").entries()
    assert [e["kind"] for e in entries] == ["contest"]
    sheet = (folder / "session.md").read_text(encoding="utf-8")
    assert key not in sheet and str(folder) in sheet and "{" not in sheet
    assert not (run.outputs_dir / "oversight").exists()  # the real log is left alone
    with pytest.raises(pilot.SessionError, match="exists already"):
        pilot.new(run, "P1")
    with pytest.raises(pilot.SessionError, match="Never a name"):
        pilot.new(run, "Ana Silva")


@pytest.mark.parametrize(
    "folder", ["sessions", "language", "study", "oversight", "audit", "monitoring"]
)
def test_notes_about_people_are_never_committed(folder):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a Git checkout")
    path = f"outputs/{folder}/P1/results.csv"
    done = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert done.returncode == 0, f"{path} could be committed by mistake"


def test_the_app_runs_on_a_session_folder(run, session, monkeypatch):
    from xai_ed.casework import Casework
    from xai_ed.screens import queue
    from xai_ed.service import XaiService

    folder, _ = session
    cfg = run.model_copy(update={"outputs_dir": folder, "advisor_capacity": pilot.CAPACITY})
    desk = Casework(XaiService(cfg))
    today = [s for s in queue(desk, "logreg") if s["today"]]
    assert len(today) == pilot.CAPACITY
    assert len(desk.log.contests()) == 1


def test_usability_scale():
    best = {q: "5" if i % 2 == 0 else "1" for i, q in enumerate(pilot.SUS)}
    worst = {q: "1" if i % 2 == 0 else "5" for i, q in enumerate(pilot.SUS)}
    assert pilot.usability(best) == 100 and pilot.usability(worst) == 0
    assert pilot.usability(dict.fromkeys(pilot.SUS, "3")) == 50
    assert pilot.usability({"sus1": "3"}) is None


def _sessions(folder, tmp_path, **by_code):
    for code, values in by_code.items():
        target = tmp_path / code
        shutil.copytree(folder, target, symlinks=True)
        _fill(target, **values)
    return pilot.summary(tmp_path)


def test_summary_applies_the_stop_rule(session, tmp_path):
    folder, _ = session
    fine = {f"P{i}": {} for i in range(1, 5)}
    assert "Too early" in _sessions(folder, tmp_path / "four", **fine)
    # One of five may fail; needing help counts as failing
    five = _sessions(folder, tmp_path / "five", **fine, P5={"task5": "help"})
    assert "1 of 5 advisors" in five and "does not stand in the way" in five
    assert "| 5 | 4 | 1 | 0 |" in five and "50 on average" in five
    more = _sessions(folder, tmp_path / "more", P1={"task4": "no"}, P2={"task5": "no"}, P3={})
    assert "Do not start a pilot" in more


def test_summary_compares_the_notes_with_the_log(session, tmp_path):
    folder, _ = session
    text = _sessions(folder, tmp_path / "a", P1={"task5": "alone", "task6": "no"})
    assert "Check P1, task5" in text and "task6" not in text
    log = OversightLog(tmp_path / "a" / "P1" / "oversight" / "log.jsonl")
    case = next(r for r in csv.DictReader((folder / "cases.csv").open()) if r["case"] == "C")
    log.decide(case["student_id"], "logreg", True, False, "P1", "knows_more")
    assert "Check P1" not in pilot.summary(tmp_path / "a")


def test_a_typing_mistake_in_the_results_is_named(session, tmp_path):
    folder, _ = session
    with pytest.raises(pilot.SessionError, match="P1: task2 is 'yes'"):
        _sessions(folder, tmp_path, P1={"task2": "yes"})
    assert pilot.summary(tmp_path / "nothing") == "No session has results yet."


# ── The language sheet ────────────────────────────────────────────────────────


@pytest.mark.parametrize("language", ["en", "es", "fr"])
def test_the_sheet_has_every_sentence_a_student_can_read(language):
    texts = language_sheet.sentences(language)
    assert texts.keys() == language_sheet.sentences("en").keys()
    said = " ".join(texts.values()).lower()
    for feature, name in NAMES[language].items():
        assert (name in said) == (feature not in STRUCTURAL_FEATURES), name
    assert not any("{" in t for t in texts.values())
    # "votre résultats" would be wrong: several things need the plural of "your"
    one, several = YOUR[language]
    for feature in PLURAL:
        assert f"{several} {NAMES[language][feature]}" in said
        assert one == several or f"{one} {NAMES[language][feature]}" not in said


def test_the_sheet_opens_in_a_spreadsheet(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("Node is not installed")
    for path in language_sheet.write(tmp_path):
        assert path.read_bytes().startswith(b"\xef\xbb\xbf")
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 60 and len({r["id"] for r in rows}) == len(rows)
        assert all(r["english"] and r["translation"] and not r["ok"] for r in rows)
