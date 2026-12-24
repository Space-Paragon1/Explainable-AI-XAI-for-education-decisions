"""
test_casework.py — The caseload, class lists, monitoring, privacy and the pages to hand over.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from xai_ed.caseload import build_caseload, who_is_reached
from xai_ed.casework import Casework, UnknownStudentError
from xai_ed.config import DEMOGRAPHIC_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.intake import IntakeError, read_students, safe_csv
from xai_ed.monitoring import check_batch, history, psi, record
from xai_ed.pdf import class_pdf
from xai_ed.privacy import (
    PrivateLogisticRegression,
    k_anonymous,
    membership,
    price_of_privacy,
    smallest_group,
)
from xai_ed.service import XaiService

# ── Whom to see first ─────────────────────────────────────────────────────────


def _plan(effort, holds=True, support=(), after=None):
    options = [{"changes": {}, "effort": effort, "plausible": True}] if effort else []
    return {"options": options, "holds": holds, "support": list(support), "after_support": after}


P = pd.Series({"a": 0.1, "b": 0.4, "c": 0.5, "d": 0.6, "e": 0.95})
ADVICE = {
    "a": _plan(None),
    "b": _plan(60.0),
    "c": _plan(90.0, support=["tutoring"], after={"enough": True, "option": None}),
    "d": _plan(20.0, holds=False),
}
SURE = pd.Series(False, index=P.index)


def test_need_puts_the_least_likely_first_and_reach_the_least_effort():
    need = build_caseload(P, 0.8, ADVICE, SURE, capacity=2)
    assert need["student_id"].tolist() == ["a", "b", "c", "d"]
    assert need["today"].tolist() == [True, True, False, False]
    reach = build_caseload(P, 0.8, ADVICE, SURE, order="reach")
    assert reach["student_id"].tolist() == ["c", "d", "b", "a"]
    assert reach["effort"].tolist() == [0, 20, 60, np.inf] and reach["today"].all()
    assert reach["next_step"].tolist()[0] == "Support alone is enough"
    with pytest.raises(ValueError, match="Unknown order"):
        build_caseload(P, 0.8, ADVICE, SURE, order="luck")


def test_decided_students_leave_and_contests_come_first():
    queue = build_caseload(
        P, 0.8, ADVICE, SURE, decisions={"a": {}, "d": {}, "e": {}}, contested={"d", "e"}
    )
    assert queue["student_id"].tolist() == ["d", "e", "b", "c"]
    assert queue["contested"].tolist() == [True, True, False, False]
    assert build_caseload(P, 0.05, ADVICE, SURE).empty


def test_what_a_limit_does_to_each_group():
    queue = build_caseload(P, 0.8, ADVICE, SURE, capacity=2)
    reached = who_is_reached(queue, pd.Series({"a": "x", "b": "x", "c": "y", "d": "y"}))
    assert reached.set_index("group")["seen_today"].to_dict() == {"x": 1.0, "y": 0.0}


# ── Class lists ───────────────────────────────────────────────────────────────


def _csv(**changes):
    X = generate_student_dataset(n=6, seed=1)[["student_id", *FEATURE_COLUMNS]].astype(object)
    for column, (row, value) in changes.items():
        X.loc[row, column] = value
    return X


def test_a_good_file_is_read_whole():
    table = _csv(avg_quiz_score=(2, "")).assign(email="someone")
    intake = read_students(("\ufeff" + table.to_csv(index=False)).encode())
    assert len(intake.students) == intake.n_rows == 6 and intake.problems == []
    assert intake.ignored_columns == ["email"]
    assert np.isnan(intake.students["avg_quiz_score"].iloc[2])


@pytest.mark.parametrize(
    "column,value,problem",
    [
        ("attendance_rate", "1.4", "outside 0 to 1"),
        ("attendance_rate", "", "may not be empty"),
        ("study_time_min", "lots", "not a number"),
        ("study_time_min", "inf", "outside"),
        ("student_id", "", "no student ID"),
        ("student_id", "=cmd()", "formula"),
    ],
)
def test_a_bad_row_is_left_out_and_named(column, value, problem):
    intake = read_students(_csv(**{column: (3, value)}).to_csv(index=False).encode())
    assert len(intake.students) == 5
    assert [(p["line"], p["column"]) for p in intake.problems] == [(5, column)]
    assert problem in intake.problems[0]["problem"]


def test_the_same_id_twice_leaves_both_out():
    table = _csv()
    table.loc[1, "student_id"] = table.loc[0, "student_id"]
    intake = read_students(table.to_csv(index=False).encode())
    assert len(intake.students) == 4 and len(intake.problems) == 2


@pytest.mark.parametrize(
    "raw,message",
    [
        (b"", "not a UTF-8 CSV"),
        (b"\xff\xfe\x00", "not a UTF-8 CSV"),
        (b"student_id,study_time_min\nS1,3\n", "Missing columns: practice_completion_rate"),
    ],
)
def test_an_unusable_file_is_refused(raw, message):
    with pytest.raises(IntakeError, match=message):
        read_students(raw)


def test_no_cell_can_run_in_a_spreadsheet():
    text = safe_csv(pd.DataFrame({"note": ["=HYPERLINK()", "fine", "-1+1"], "n": [-1, 2, 3]}))
    assert "'=HYPERLINK" in text and "'-1+1" in text and "\n0," in text and ",-1\n" in text


# ── Monitoring ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def desk(quality_run):
    return Casework(XaiService(quality_run.settings))


def _class(n, seed, **kw):
    df = generate_student_dataset(n=n, seed=seed, **kw)
    return df[FEATURE_COLUMNS].astype(float), df[TARGET_COLUMN]


def test_psi_by_hand():
    old, new = np.repeat([0.0, 1.0], 500), np.r_[np.zeros(250), np.ones(750)]
    p, q = np.array([0.5, 0.5]), np.array([250.5, 750.5]) / 1001
    assert psi(old, new, 2)[0] == pytest.approx(((p - q) * np.log(p / q)).sum(), rel=1e-3)
    assert np.isnan(psi(old, np.full(5, np.nan))[0])


def test_chance_sets_off_no_alarm(desk):
    data = desk.service.require_data()
    model = desk.service.model("logreg").pipeline
    verdicts = [
        check_batch(model, data.X_train, _class(200, 50 + s)[0])["verdict"] for s in range(20)
    ]
    assert verdicts.count("ok") >= 17


def test_a_changed_class_is_noticed_and_kept(desk):
    X, y = _class(400, 60)
    changed = X.assign(device_reliability=0.95, avg_quiz_score=np.nan)
    result = desk.check("logreg", changed, "devices for all", y)
    assert result["verdict"] in ("watch", "retrain")
    about = {f["about"] for f in result["findings"]}
    assert {"device_reliability", "avg_quiz_score"} <= about
    assert desk.checks("logreg")[-1]["label"] == "devices for all" and desk.checks("ebm") == []


def test_a_model_that_is_wrong_is_retrained(desk):
    data, model = desk.service.require_data(), desk.service.model("logreg").pipeline
    X, y = _class(600, 61)
    groups = pd.DataFrame({"half": np.repeat(["a", "b"], 300)})
    result = check_batch(
        model, data.X_train, X, None, 1 - y, groups, {"roc_auc": 0.8, "at_risk_recall": 0.75}
    )
    assert result["verdict"] == "retrain"
    assert {"calibration", "roc_auc"} <= {f["about"] for f in result["findings"]}
    assert set(result["groups"]) == {"a", "b"}
    flagged = model.predict_proba(X)[:, 1] < model.threshold_
    assert result["outcomes"]["needless"] == pytest.approx(flagged[y.to_numpy() == 0].mean())
    with pytest.raises(ValueError, match="no students"):
        check_batch(model, data.X_train, X.iloc[:0])


def test_history_is_append_only(tmp_path):
    path = tmp_path / "m" / "history.jsonl"
    assert history(path) == []
    for i in range(2):
        record({"n": i}, path, f"class {i}", "ebm")
    assert [h["label"] for h in history(path)] == ["class 0", "class 1"]


# ── One student, one class ────────────────────────────────────────────────────


def test_the_desk_follows_a_student_from_queue_to_decision(desk):
    queue = desk.caseload("logreg", capacity=3)
    assert queue["today"].sum() == 3 and queue["at_risk"].is_monotonic_decreasing
    assert np.isfinite(queue["effort"]).mean() > 0.7  # the advice stage has run
    sid = queue["student_id"][0]
    desk.log.decide(sid, "logreg", True, True, by="ada")
    assert sid not in set(desk.caseload("logreg")["student_id"])
    contest = desk.log.contest(sid, "I have caught up")
    assert desk.caseload("logreg")["student_id"][0] == sid
    desk.log.answer(contest["id"], "decision_kept", "ada", "Let us talk.")
    assert sid not in set(desk.caseload("logreg")["student_id"])
    with pytest.raises(UnknownStudentError):
        desk.student("nobody")


@pytest.mark.parametrize("model", ["logreg", "rf", "ebm"])
def test_every_student_gets_a_faithful_text(desk, model):
    from xai_ed.narrative import problems, template

    if model not in desk.service.model_names:
        pytest.skip(f"{model} is not in this run")
    for sid in desk.service.require_data().X_test.index[:25]:
        for audience in ("student", "advisor"):
            facts = desk.facts(model, sid, audience)
            assert problems(template(facts, audience), facts, audience) == []


def test_pages_are_pdfs_without_the_wrong_things(desk):
    sid = desk.caseload("logreg")["student_id"][0]
    for audience in ("student", "advisor"):
        assert desk.student_page("logreg", sid, audience, "es").startswith(b"%PDF")
    assert desk.class_page("logreg").startswith(b"%PDF")
    page = class_pdf("Class", np.array([0.2, 0.9]), 0.5, findings=[{"text": "less attendance"}])
    assert page.startswith(b"%PDF")


# ── Privacy ───────────────────────────────────────────────────────────────────


def test_noise_follows_the_guarantee():
    X, y = _class(800, 70)
    exact = PrivateLogisticRegression(None, 0.01).fit(X, y)
    rng = np.random.default_rng(0)
    private = PrivateLogisticRegression(2.0, 0.01).fit(X, y)
    np.testing.assert_allclose(private.exact_, exact.weights_, atol=1e-6)
    sizes = [np.linalg.norm(private._noise(rng, len(exact.weights_))) for _ in range(4000)]
    assert np.mean(sizes) == pytest.approx(len(exact.weights_) * 2 / (800 * 0.01) / 2.0, rel=0.05)
    assert roc_auc_score(y, exact.predict_proba(X)[:, 1]) > 0.7
    assert set(exact.predict(X)) <= {0, 1}


def test_one_student_moves_the_weights_less_than_the_noise_hides():
    X, y = _class(200, 71)
    whole = PrivateLogisticRegression(None, 0.05).fit(X, y)
    for i in range(0, 200, 20):
        swapped, labels = X.copy(), y.copy()
        swapped.iloc[i], labels.iloc[i] = X.iloc[(i + 7) % 200], 1 - y.iloc[i]
        other = PrivateLogisticRegression(None, 0.05).fit(swapped, labels)
        moved = np.linalg.norm(whole.weights_ - other.weights_)
        assert moved <= whole.sensitivity_ + 1e-6


def test_less_privacy_costs_less_accuracy():
    (X, y), (X_new, y_new) = _class(1500, 72), _class(1500, 73)
    price = price_of_privacy(X, y, X_new, y_new, draws=60, seed=0)
    medians = [r["median"] for r in price["by_epsilon"].values()]
    assert medians[0] < medians[-1] <= price["without"] + 0.02
    assert medians[-1] == pytest.approx(price["without"], abs=0.03)


def test_a_model_that_memorises_gives_its_students_away():
    rng = np.random.default_rng(1)
    y, y_new = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    memorised = membership(np.where(y == 1, 0.95, 0.05), y, np.full(500, 0.5), y_new, 0.95)
    assert memorised["roc_auc"] == 1.0
    fair = membership(rng.random(500), y, rng.random(500), y_new, 0.95)
    assert fair["interval"][0] < 0.5 < fair["interval"][1]


def test_nobody_stands_out_in_an_export():
    df = generate_student_dataset(n=300, seed=74)
    assert smallest_group(df[DEMOGRAPHIC_COLUMNS]) == 1
    table, note = k_anonymous(df, 10)
    assert note["smallest_group"] >= 10 and len(table) + note["left_out"] == 300
    assert "student_id" not in table
    tiny, note = k_anonymous(df.head(12), 5)
    assert note["left_out"] == 12 - len(tiny) and (tiny.empty or note["smallest_group"] >= 5)
    assert smallest_group(tiny.iloc[:0]) == 0


# ── Commands ──────────────────────────────────────────────────────────────────


def test_commands(quality_run, tmp_path, monkeypatch, capsys):
    from xai_ed.cli import main

    monkeypatch.setenv("XAI_ED_DATA_DIR", str(quality_run.settings.data_dir))
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(quality_run.settings.outputs_dir))
    out = tmp_path / "table.csv"
    assert main(["export", str(out), "--k", "5"]) == 0
    assert "student_id" not in pd.read_csv(out) and "share any" in capsys.readouterr().out
    generate_student_dataset(n=120, seed=80).to_csv(tmp_path / "new.csv", index=False)
    assert main(["monitor", str(tmp_path / "new.csv"), "--model", "logreg"]) == 0
    assert "120 students, logreg" in capsys.readouterr().out
    assert main(["oversight", "--export", str(tmp_path / "log.csv")]) == 0
    assert '"first_broken_line": null' in capsys.readouterr().out
    assert main(["key", "add", "ada"]) == 2  # no key file is set
    monkeypatch.setenv("XAI_ED_API_KEYS_FILE", str(tmp_path / "keys.json"))
    assert main(["key", "add", "ada", "--role", "equity"]) == 0
    assert "xai_" in capsys.readouterr().out
    assert main(["key", "list"]) == 0 and "ada: equity" in capsys.readouterr().out
    assert main(["key", "revoke", "ada"]) == 0 and main(["key", "revoke"]) == 2
