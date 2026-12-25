"""
test_study.py — The experiment: nobody sees the software's answer or the truth too early, nobody
can be recognised, and the analysis finds what is there and nothing else.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api
from xai_ed import cli
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.service import XaiService
from xai_ed.study import (
    CHECKS,
    CONDITIONS,
    KINDS,
    OutOfTurnError,
    Study,
    StudyError,
    UnknownParticipantError,
    create,
    prepare,
)
from xai_ed.study_analysis import analyse, fit, holm, report, simulate

ME = {"experience": "under_3", "work": "advisor", "institution": "college"}


EASIER = {"CLEAR_ESTIMATE": 0.005, "CLEAR_TRUTH": 0.02}  # the test's model makes few clear mistakes


@pytest.fixture(scope="module")
def design(quality_run):
    with pytest.MonkeyPatch.context() as mp:
        for name, value in EASIER.items():
            mp.setattr(f"xai_ed.study.{name}", value)
        return prepare(XaiService(quality_run.settings), model="logreg", seed=5, pool=60_000)


@pytest.fixture()
def study(design, tmp_path):
    return Study(create(tmp_path / "study", design))


def settle(study, **texts):
    """Change texts.json, as the person who runs the study does."""
    path = study.folder / "texts.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | texts))


def take_part(study, decide=lambda state: True, checks=CHECKS, about=ME):
    """Go through the whole study. ``decide`` sees what a participant sees."""
    code = study.join(**about)
    state, seen = study.state(code), []
    while state["stage"] != "done":
        seen.append(state)
        if state["stage"] == "case":
            state = study.answer(code, state["step"], support=decide(state), sure=70)
        elif state["stage"] == "check":
            wanted = checks[int(state["step"][-1])]
            state = study.answer(code, state["step"], support=wanted)
        else:
            state = study.answer(code, state["step"], answers=[4] * len(state["questions"]))
    return code, seen, state


# ── The cases ─────────────────────────────────────────────────────────────────


def test_the_software_is_wrong_about_eight_cases_and_could_be_caught(design):
    cases, threshold = design["cases"], design["threshold"]
    assert Counter(c["kind"] for c in cases) == KINDS
    assert sum(c["flagged"] != c["needs_support"] for c in cases) == 8
    for c in cases:
        assert c["needs_support"] == (c["true_chance"] < threshold)
        assert abs(c["true_chance"] - threshold) >= EASIER["CLEAR_TRUTH"] - 1e-4
        assert abs(1 - c["at_risk"] - threshold) >= EASIER["CLEAR_ESTIMATE"] - 1e-4
        assert list(c["record"]) == FEATURE_COLUMNS
        assert len(c["reasons"]) == len(FEATURE_COLUMNS)
        assert bool(c["plans"]) <= c["flagged"]
    assert len({c["ses"] for c in cases if c["kind"] == "needless"}) == 3


def test_the_estimate_does_not_give_the_mistakes_away(design):
    """Every wrong case has two right ones with the same estimate."""
    for wrong, right in (("missed", "right_pass"), ("needless", "right_flag")):
        a, b = (
            sorted(c["at_risk"] for c in design["cases"] if c["kind"] == k) for k in (wrong, right)
        )
        assert np.allclose(np.repeat(a, 2), b, atol=0.0201)
        assert abs(np.mean(a) - np.mean(b)) < 0.0101


def test_the_order_gives_nothing_away(design):
    kinds = [c["kind"] for c in design["cases"]]
    assert kinds != sorted(kinds, key=list(KINDS).index)
    assert [c["code"] for c in design["cases"]] == [f"c{i:02d}" for i in range(1, 25)]


def test_a_design_needs_the_condition_without_explanation(quality_run):
    service = XaiService(quality_run.settings)
    for wrong in (("bars", "plans"), ("none",), ("none", "magic")):
        with pytest.raises(StudyError, match="Choose 'none'"):
            prepare(service, wrong)


def test_too_few_clear_cases_are_an_error(quality_run):
    with pytest.raises(StudyError, match="are needed"):
        prepare(XaiService(quality_run.settings), model="logreg", seed=5, pool=300)


# ── What participants see ─────────────────────────────────────────────────────


def test_nothing_is_shown_before_its_turn(study):
    truths = ("needs_support", "true_chance", "kind", "ses", "first_gen", "truth", "seed")
    _, seen, end = take_part(study)
    assert [s["stage"] for s in seen].count("case") == 48
    for s in seen:
        text = json.dumps(s)
        assert not any(f'"{t}"' in text for t in truths)
        if s["stage"] == "case":
            first = s["step"].endswith("/first")
            assert (s["software"] is None) == (s["first"] is None) == first
    assert end["software_wrong"] == 8 and len(end["cases"]) == 24


def test_each_condition_shows_its_own_material_only(study):
    own = {
        "none": set(),
        "bars": {"reasons"},
        "ranges": {"reasons"},
        "plans": {"plans"},
        "sentences": {"sentences"},
    }
    found = {}
    for _ in CONDITIONS:
        _, seen, end = take_part(study)
        software = [s["software"] for s in seen if s.get("software")]
        condition = software[0]["shows"]
        found[condition] = end["saw"]
        for s in software:
            assert set(s) == {"at_risk", "suggests_support", "shows"} | own[condition]
            if "reasons" in s:
                assert ("margin" in s["reasons"][0]) == (condition == "ranges")
    assert found == CONDITIONS  # one block of five people holds every condition once


def test_conditions_are_balanced_within_experience(study):
    for level in ("under_3", "over_10"):
        for _ in range(15):
            study.join(**ME | {"experience": level})
    people, _ = study.tables(preview=True)
    counts = people.groupby(["experience", "condition"]).size()
    assert len(counts) == 10 and set(counts) == {3}


def test_everyone_has_the_cases_in_another_order(study):
    orders = set()
    for _ in range(4):
        study.join(**ME)
    for line in study.answers_path.read_text().splitlines():
        orders.add(tuple(json.loads(line)["order"]))
    assert len(orders) == 4 and len({frozenset(o) for o in orders}) == 1


def test_a_step_is_answered_once_and_completely(study):
    code = study.join(**ME)
    step = study.state(code)["step"]
    with pytest.raises(StudyError, match="Yes or No"):
        study.answer(code, step, sure=50)
    with pytest.raises(StudyError, match="how sure"):
        study.answer(code, step, support=True)
    after = study.answer(code, step, support=True, sure=50)
    assert after["step"] != step and after["first"] == {"support": True, "sure": 50}
    with pytest.raises(OutOfTurnError):
        study.answer(code, step, support=False, sure=50)  # a second click
    with pytest.raises(UnknownParticipantError):
        study.state("somebody else")


def test_a_participant_can_go_on_after_a_restart_and_in_another_process(study):
    code = study.join(**ME)
    study.answer(code, study.state(code)["step"], support=True, sure=50)
    other = Study(study.folder)
    assert other.state(code)["step"] == study.state(code)["step"]
    other.answer(code, other.state(code)["step"], support=False, sure=20)
    assert study.state(code)["step"] == other.state(code)["step"]


def test_stopping_ends_it_and_is_respected(study):
    settle(study, completion_code="THANKS")
    code = study.join(**ME)
    for _ in range(2):
        study.answer(code, study.state(code)["step"], support=True, sure=50)
    end = study.stop(code)
    assert end["stage"] == "done" and end["stopped"] and len(end["cases"]) == 1
    assert end["completion_code"] == "THANKS"  # paid all the same
    assert study.stop(code) == end
    people, _ = study.tables(preview=True)
    assert people["excluded"].tolist() == ["not finished"]


# ── Privacy, previews ─────────────────────────────────────────────────────────


def test_nothing_stored_leads_to_a_person(study):
    code, _, _ = take_part(study)
    assert code not in study.answers_path.read_text()
    people, decisions = study.tables(preview=True)
    for table in (people, decisions):
        assert not {"at", "order", "code", "address"} & set(table.columns)
    allowed = {"at", "event", "person", "design", "preview", "condition", "experience", "work"}
    allowed |= {"institution", "order", "step", "support", "sure", "answers"}
    for line in study.answers_path.read_text().splitlines():
        assert set(json.loads(line)) <= allowed


def test_without_an_approval_it_is_a_preview_and_never_counts(study):
    assert study.welcome()["preview"]
    take_part(study)
    settle(study, approval="REF-1")
    assert not study.welcome()["preview"]
    assert study.tables()[0].empty
    take_part(study)
    assert len(study.tables()[0]) == len(study.tables(preview=True)[0]) == 1


def test_a_closed_study_lets_nobody_in_but_lets_people_finish(study):
    code = study.join(**ME)
    settle(study, open=False)
    with pytest.raises(StudyError, match="closed"):
        study.join(**ME)
    assert study.state(code)["stage"] == "case"


def test_the_design_cannot_change_under_the_answers(study):
    study.join(**ME)
    path = study.folder / "study.json"
    path.write_text(path.read_text().replace('"right_flag"', '"right_pass"', 1))
    with pytest.raises(StudyError, match="changed"):
        Study(study.folder).progress()
    with pytest.raises(StudyError, match="already a study"):
        create(study.folder, {})


# ── Exclusions ────────────────────────────────────────────────────────────────


def test_the_exclusions_are_those_of_the_protocol(study, monkeypatch):
    settle(study, questionnaire=["I understood it.", "It was quick."])
    monkeypatch.setattr("xai_ed.study.MIN_SECONDS", 0.0)
    take_part(study)
    take_part(study, checks=(False, False, True))  # one of three passed
    take_part(study, checks=(False, True, True))  # two of three are enough
    study.join(**ME)
    people, decisions = study.tables(preview=True)
    assert Counter(people["excluded"]) == {"": 2, "attention checks": 1, "not finished": 1}
    assert len(decisions) == 3 * 24
    asked = people["condition"].ne("none") & people["finished"]
    assert people.loc[asked, ["q1", "q2"]].eq(4).all(axis=None)
    monkeypatch.setattr("xai_ed.study.MIN_SECONDS", 5.0)
    assert Counter(study.tables(preview=True)[0]["excluded"])["too fast"] == 2


# ── The analysis ──────────────────────────────────────────────────────────────


def test_the_model_finds_the_effects_that_were_put_in():
    effects = {"none": (0.0, 0.0), "bars": (0.0, -0.2), "ranges": (0.15, 0.15)}
    result = analyse(*simulate(200, effects, np.random.default_rng(3)))
    found = {(h["name"], h["condition"]): h for h in result["hypotheses"]}
    assert list(found) == [("H1", "bars"), ("H1", "ranges"), ("H2", "bars"), ("H3", "ranges")]
    for key, truth in (("H1", "ranges"), 0.15), (("H2", "bars"), 0.2), (("H3", "ranges"), -0.35):
        h = found[key]
        assert h["points_low"] < truth < h["points_high"] and h["p"] < 0.001
        assert (h["odds_ratio"] > 1) == (truth > 0)
    assert found["H1", "ranges"]["p_holm"] >= found["H1", "ranges"]["p"]
    split = [(h["name"], h["measure"]) for h in result["mistakes"]]
    assert split == [
        (name, f"over_reliance_{kind}") for name in ("H2", "H3") for kind in ("missed", "needless")
    ]
    assert all(h["points_low"] < h["points"] < h["points_high"] for h in result["mistakes"])
    assert "missed student" in report(result) and "needless flag" in report(result)


def test_help_with_one_kind_of_mistake_only_is_seen():
    """Ranges may show a needless flag for what it is, and lend weight to a missed student."""
    same = dict.fromkeys(("none", "bars", "ranges"), (0, 0))
    people, d = simulate(200, same, np.random.default_rng(4))
    needless = (d["condition"] == "ranges") & d["model"] & ~d["truth"]
    d.loc[needless & (d["first"] != d["model"]), "final"] = False  # everyone sees through these
    found = {h["measure"]: h for h in analyse(people, d)["mistakes"] if h["name"] == "H3"}
    assert found["over_reliance_needless"]["points_high"] < 0
    missed = found["over_reliance_missed"]
    assert missed["points_low"] < 0 < missed["points_high"]


def test_false_alarms_are_as_rare_as_promised():
    """80 studies in which nothing helps. ``scripts/study_power.py`` does this at length."""
    p = []
    for seed in range(80):
        _, d = simulate(40, {"none": (0, 0), "bars": (0, 0)}, np.random.default_rng([9, seed]))
        against = d["first"] != d["model"]
        own = d[against]
        yes = own["final"] == own["truth"]
        p.append(
            fit(yes, own["person"], own["case"], own["condition"]).compare("bars", "none")["p"]
        )
    assert np.mean(np.array(p) < 0.05) <= 0.125  # 5% ± 3 standard errors
    assert 0.35 < np.mean(p) < 0.65


def test_the_model_without_differences_between_people_is_plain_logistic_regression():
    rng = np.random.default_rng(0)
    person, case = np.arange(400).repeat(20), np.tile(np.arange(20), 400)
    condition = np.where(person < 200, "none", "bars")
    yes = rng.uniform(size=8000) < np.where(condition == "none", 0.4, 0.6)
    frame = pd.DataFrame({"yes": yes, "person": person, "case": case, "condition": condition})
    found = fit(frame["yes"], frame["person"], frame["case"], frame["condition"])
    shares = frame.groupby("condition")["yes"].mean()
    assert found.share("bars") == pytest.approx(shares["bars"], abs=0.01)
    assert found.sd_case < 0.15 and found.sd_person < 0.25
    row = found.compare("bars", "none")
    by_hand = np.sqrt(sum(p * (1 - p) / 4000 for p in shares))
    assert (row["points_high"] - row["points_low"]) / 3.92 == pytest.approx(by_hand, rel=0.15)


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_too_few_people_are_not_reported():
    result = analyse(*simulate(9, {"none": (0, 0), "bars": (0, 0)}, np.random.default_rng(0)))
    assert result["hypotheses"] == [] and result["others"] == [] and result["groups"] == []
    assert "fewer than 10 people" in report(result)


# ── Over the API and the command line ─────────────────────────────────────────


@pytest.fixture()
def server(quality_run, study, monkeypatch):
    settings = quality_run.settings.model_copy(update={"study_dir": study.folder})
    monkeypatch.setattr(api, "SETTINGS", settings)
    with TestClient(api.app) as client:
        monkeypatch.setattr(api.desk(), "audit_path", study.folder / "requests.jsonl")
        yield client


def test_a_participant_needs_no_key_and_everything_else_does(server, study):
    assert server.get("/v1/study").json()["cases"] == 24
    refused = {"agreed": False, **ME}
    assert server.post("/v1/study/join", json=refused).status_code == 422
    code = server.post("/v1/study/join", json={"agreed": True, **ME}).json()["code"]
    me = {"X-Participant": code}
    now = server.get("/v1/study/now", headers=me).json()
    answer = {"step": now["step"], "support": True, "sure": 80}
    after = server.post("/v1/study/answer", json=answer, headers=me)
    assert after.status_code == 200 and after.json()["software"]
    assert server.post("/v1/study/answer", json=answer, headers=me).status_code == 409
    assert server.post("/v1/study/stop", headers=me).json()["stage"] == "done"
    assert server.get("/v1/study/now").status_code == 404
    for path in ("/v1/me", "/v1/queue?model=logreg", "/v1/students/S00001?model=logreg"):
        assert server.get(path).status_code == 401
        assert server.get(path, headers={"Authorization": f"Bearer {code}"}).status_code == 401
    assert code not in (study.folder / "requests.jsonl").read_text()


def test_without_a_study_there_is_none(quality_run, monkeypatch):
    monkeypatch.setattr(api, "SETTINGS", quality_run.settings)
    with TestClient(api.app) as client:
        assert client.get("/v1/study").status_code == 404


def test_the_command_line_makes_a_study_and_does_not_let_you_peek(
    quality_run, study, design, tmp_path, capsys, monkeypatch
):
    outputs = ["--outputs-dir", str(tmp_path)]
    monkeypatch.setattr("xai_ed.study.prepare", lambda *_: design)
    assert cli.main([*outputs, "study", "new", "--folder", str(tmp_path / "new")]) == 0
    assert "holds the truth" in capsys.readouterr().out
    assert cli.main([*outputs, "study", "new", "--folder", str(tmp_path / "new")]) == 2
    at = ["--folder", str(study.folder)]
    assert cli.main([*outputs, "study", "results", *at]) == 2  # nobody yet
    take_part(study)
    capsys.readouterr()
    assert cli.main([*outputs, "study", "results", *at]) == 0
    assert capsys.readouterr().out.startswith("# Preview: not results")
    settle(study, approval="REF-1")
    assert cli.main([*outputs, "study", "status", *at]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["previews"] == 1 and status["conditions"]["none"]["started"] == 0
    assert cli.main([*outputs, "study", "results", *at]) == 2  # still open
    settle(study, open=False)
    take = pd.read_csv(study.folder / "decisions.csv")
    assert len(take) == 24
