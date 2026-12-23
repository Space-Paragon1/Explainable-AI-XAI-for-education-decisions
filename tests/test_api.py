"""
test_api.py — Contract tests for every documented REST endpoint.

The API is pointed at a fresh pipeline run (see ``pipeline_run`` in conftest.py).
"""

import json

import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

import app as api
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.data_loader import load_split
from xai_ed.service import XaiService
from xai_ed.translator import risk_tier

STUDENT = {
    "study_time_min": 250,
    "practice_completion_rate": 0.72,
    "avg_quiz_score": 75,
    "quiz_attempts": 5,
    "hint_usage_rate": 0.3,
    "attendance_rate": 0.88,
    "days_since_last_activity": 2,
    "stress_index": 0.4,
    "prereq_mastery": 0.65,
    "device_reliability": 0.9,
}
STRUGGLING = {
    **STUDENT,
    "study_time_min": 60,
    "avg_quiz_score": 45,
    "attendance_rate": 0.5,
    "practice_completion_rate": 0.2,
    "prereq_mastery": 0.3,
    "days_since_last_activity": 12,
}

# Every call documented in the README and the API index
DOCUMENTED_CALLS = [
    ("GET", "/", None),
    ("GET", "/models/metrics", None),
    ("GET", "/leaderboard", None),
    ("POST", "/predict", {"model": "rf", "features": STUDENT}),
    ("POST", "/predict", {"model": "logreg", "features": STRUGGLING}),
    ("POST", "/explain/shap", {"model": "rf", "features": STUDENT}),
    ("POST", "/explain/shap", {"model": "logreg", "features": STRUGGLING}),
    ("POST", "/explain/shap", {"model": "rf", "features": STUDENT, "student_index": 3}),
    ("POST", "/explain/counterfactual", {"model": "rf", "features": STRUGGLING}),
    ("POST", "/explain/lime", {"model": "rf", "features": STUDENT, "num_samples": 100}),
    ("POST", "/explain/rule", {"model": "rf", "features": STUDENT}),
    ("POST", "/explain/similar", {"features": STRUGGLING}),
    ("POST", "/explain/interactions", {"model": "rf", "features": STUDENT}),
    ("GET", "/explanation-confidence", None),
    ("GET", "/explanation-methods", None),
    ("POST", "/fairness", {"model": "rf", "group_col": "gender"}),
    ("POST", "/fairness", {"model": "rf", "group_col": "first_gen"}),
    ("POST", "/fairness", {"model": "logreg", "group_col": "ses_index"}),
    ("POST", "/models/compare", {"model_a": "rf", "model_b": "logreg"}),
]


@pytest.fixture(scope="module")
def client(pipeline_run):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "SETTINGS", pipeline_run.settings)
        with TestClient(api.app) as c:
            yield c


@pytest.mark.parametrize("method,path,body", DOCUMENTED_CALLS)
def test_documented_calls_succeed(client, method, path, body):
    """Phase 0 exit criterion: every documented API call returns 2xx."""
    response = client.request(method, path, json=body)
    assert 200 <= response.status_code < 300, response.text


def test_root_lists_trained_models(client, pipeline_run):
    body = client.get("/").json()
    assert body["available_models"] == pipeline_run.models
    assert body["feature_columns"] == FEATURE_COLUMNS


@pytest.mark.parametrize("features", [STUDENT, STRUGGLING])
def test_prediction_fields_are_consistent(client, features):
    body = client.post("/predict", json={"model": "rf", "features": features}).json()
    p, t = body["mastery_probability"], body["decision_threshold"]
    assert body["flagged_at_risk"] == (p < t)
    assert body["prediction"] == ("at-risk" if p < t else "on-track")
    assert body["risk_tier"] == risk_tier(p, t)
    assert body["at_risk_probability"] == pytest.approx(1 - p, abs=1e-4)
    c = body["conformal"]
    assert c["level"] == pytest.approx(0.9)
    assert c["refer_to_human"] == (len(c["prediction_set"]) != 1)
    lo, hi = c["refer_band"]
    assert c["refer_to_human"] == (lo <= p <= hi)


def test_predictions_cover_both_outcomes(client):
    good = client.post("/predict", json={"model": "logreg", "features": STUDENT}).json()
    weak = client.post("/predict", json={"model": "logreg", "features": STRUGGLING}).json()
    assert weak["mastery_probability"] < good["mastery_probability"]
    assert weak["flagged_at_risk"]


@pytest.mark.parametrize("model", ["logreg", "rf"])
def test_shap_response_adds_up_to_the_probability(client, model):
    body = client.post("/explain/shap", json={"model": model, "features": STUDENT}).json()
    assert set(body["shap_values"]) == set(FEATURE_COLUMNS)
    assert body["output_space"] == "calibrated log-odds of mastery"
    total = body["base_value"] + sum(body["shap_values"].values())
    assert expit(total) == pytest.approx(body["mastery_probability"], abs=1e-4)
    assert len(body["top_features"]) == 5
    assert body["student_explanation"]


def test_legacy_student_index_is_ignored(client):
    plain = client.post("/explain/shap", json={"model": "rf", "features": STUDENT}).json()
    legacy = client.post(
        "/explain/shap", json={"model": "rf", "features": STUDENT, "student_index": 7}
    ).json()
    assert legacy == plain


def test_counterfactual_never_edits_stress(client):
    body = client.post(
        "/explain/counterfactual", json={"model": "rf", "features": STRUGGLING}
    ).json()
    assert body["status"] in {"flipped", "not_flipped", "already_on_track"}
    assert "stress_index" not in body["edits"]
    assert "device_reliability" not in body["edits"]


def test_metrics_report_at_risk_fields(client, pipeline_run):
    body = client.get("/models/metrics").json()
    metrics = body["metrics"]
    assert set(metrics) == set(pipeline_run.models)
    for m in metrics.values():
        for key in ("at_risk_recall", "at_risk_precision", "at_risk_pr_auc", "ece", "threshold"):
            assert key in m
    # Saved intervals bracket the live point estimates (same models, same students)
    assert set(body["confidence_intervals"]) == set(pipeline_run.models)
    for name, intervals in body["confidence_intervals"].items():
        lo, hi = intervals["roc_auc"]
        assert lo <= metrics[name]["roc_auc"] <= hi
    assert body["evaluation"]["decision_policy"] == "recall"
    # The pipeline fixture's data is simulated, so the truth is there to compare against
    assert 0.5 < body["truth"]["metrics"]["roc_auc"] <= 1.0
    assert set(body["vs_truth"]) == set(pipeline_run.models)
    for v in body["vs_truth"].values():
        assert 0.0 <= v["metrics"]["mean_abs_error"] <= v["metrics"]["rmse"]
    # The fixture trains a scorecard next to two other models
    assert body["glass_boxes"]["scorecard"]["kind"] == "PointsScorecard"
    assert body["glass_boxes"]["scorecard"]["points"]
    assert body["glass_vs_black"]["black_box"] == "rf"
    assert set(body["conformal"]) == set(pipeline_run.models)
    assert set(body["timeline"]["models"]) == set(pipeline_run.models)
    assert body["timeline"]["weeks"] == [1, 2, 3, 4, 5, 6]
    for c in body["conformal"].values():
        assert 0.0 <= c["metrics"]["refer_rate"] <= 1.0


def test_compare_runs_delong_and_matched_mcnemar(client, pipeline_run):
    saved = pipeline_run.results["mcnemar_tests"][0]  # the first pair, as the pipeline ran it
    pair = {"model_a": saved["model_a"], "model_b": saved["model_b"]}
    body = client.post("/models/compare", json=pair).json()
    auc, mc = body["auc"], body["mcnemar"]
    metrics = client.get("/models/metrics").json()["metrics"]
    assert auc["auc_a"] == pytest.approx(metrics[pair["model_a"]]["roc_auc"])
    assert auc["auc_b"] == pytest.approx(metrics[pair["model_b"]]["roc_auc"])
    assert 0.0 <= auc["p_value"] <= 1.0
    # By default both models flag the training at-risk rate, as in metrics.json
    assert mc["flag_rate"] == pytest.approx(saved["flag_rate"])
    assert (mc["n01"], mc["n10"]) == (saved["n01"], saved["n10"])

    custom = client.post("/models/compare", json={**pair, "flag_rate": 0.1}).json()["mcnemar"]
    assert custom["flag_rate"] == 0.1
    assert custom["n_flagged"] == round(0.1 * pipeline_run.results["split"]["n_test"])
    response = client.post("/models/compare", json={**pair, "flag_rate": 1.5})
    assert response.status_code == 422


def test_unknown_model_is_404(client):
    response = client.post("/predict", json={"model": "nope", "features": STUDENT})
    assert response.status_code == 404


GAPPY = {
    **STRUGGLING,
    "avg_quiz_score": None,
    "stress_index": None,
    "device_reliability": None,
    "prereq_mastery": None,
}


@pytest.mark.parametrize("model", ["logreg", "rf", "scorecard"])
def test_records_not_completed_are_accepted_and_reported(client, model):
    response = client.post("/predict", json={"model": model, "features": GAPPY})
    assert response.status_code == 200
    body = response.json()
    assert body["missing_features"] == [
        "avg_quiz_score",
        "stress_index",
        "prereq_mastery",
        "device_reliability",
    ]
    assert body["features"]["stress_index"] is None
    # the test run has survey and placement gaps, so those features carry a flag; a quiz
    # average missing for the whole window is too rare in 600 students to have one
    note = body.get("missing_note", "")
    assert "stress_index" not in note
    complete = client.post("/predict", json={"model": model, "features": STUDENT}).json()
    assert complete["missing_features"] == [] and "missing_note" not in complete


def test_shap_and_counterfactual_explain_gaps(client):
    body = client.post("/explain/shap", json={"model": "logreg", "features": GAPPY}).json()
    p = body["mastery_probability"]
    total = body["base_value"] + sum(body["shap_values"].values())
    assert expit(total) == pytest.approx(p, abs=1e-3)
    assert "nan" not in body["student_explanation"].lower()
    cf = client.post("/explain/counterfactual", json={"model": "logreg", "features": GAPPY})
    assert cf.status_code == 200
    assert not set(cf.json()["edits"]) & {"stress_index", "prereq_mastery", "avg_quiz_score"}


def test_lime_refuses_gaps_and_fields_cannot_be_left_out(client):
    response = client.post("/explain/lime", json={"model": "rf", "features": GAPPY})
    assert response.status_code == 422
    assert "every value recorded" in response.json()["detail"]
    left_out = {k: v for k, v in STUDENT.items() if k != "stress_index"}
    response = client.post("/predict", json={"model": "rf", "features": left_out})
    assert response.status_code == 422
    # only records that can go missing may be null
    response = client.post(
        "/predict", json={"model": "rf", "features": {**STUDENT, "attendance_rate": None}}
    )
    assert response.status_code == 422


def test_metrics_include_nested_cross_validation(client, pipeline_run):
    nested = client.get("/models/metrics").json()["nested_cv"]
    assert set(nested["models"]) == set(pipeline_run.settings.nested_models)
    assert {"gain", "promised_gain", "search_on_all"} <= set(nested["models"]["logreg"])


def test_leaderboard_covers_every_dataset(client):
    body = client.get("/leaderboard").json()
    assert {b["dataset"] for b in body["boards"]} == {"synthetic", "oulad", "uci_student"}
    assert body["datasets"]["oulad"]["status"] == "evaluated"
    assert body["datasets"]["oulad"]["licence"] == "CC BY 4.0"
    assert body["datasets"]["oulad"]["same_students"]["n"] > 0


def test_fairness_comes_with_intervals(client):
    body = client.post("/fairness", json={"model": "rf", "group_col": "gender"}).json()
    lo, hi = body["confidence_intervals"]["disparate_impact_ratio"]
    assert 0 <= lo <= body["disparate_impact_ratio"] <= hi <= 1
    assert set(body["group_intervals"]) == set(body["groups"])


def test_fairness_is_measured_on_the_audit_students(client, pipeline_run):
    body = client.post("/fairness", json={"model": "rf", "group_col": "gender"}).json()
    audit = load_split(pipeline_run.settings.splits_path).audit_ids
    assert body["evaluated_on"] == {"set": "audit", "n": len(audit)}
    assert sum(g["n"] for g in body["group_metrics"].values()) == len(audit)


def test_metrics_include_the_missing_data_comparison(client):
    body = client.get("/models/metrics").json()
    assert set(body["missing_data"]["strategies"]) == {"complete", "indicators", "impute", "drop"}


def test_out_of_range_features_are_422(client):
    response = client.post(
        "/predict", json={"model": "rf", "features": {**STUDENT, "attendance_rate": 1.7}}
    )
    assert response.status_code == 422


def test_explanation_checks_are_served(client, pipeline_run, quality_run):
    body = client.get("/explanation-checks").json()
    stored = pipeline_run.settings.metrics_dir / "explanation_checks.json"
    assert body == json.loads(stored.read_text())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "svc", lambda: XaiService(quality_run.settings))
        missing = client.get("/explanation-checks")
    assert missing.status_code == 404 and "xai-ed checks" in missing.json()["detail"]


def _recorded(row):
    """A test student's features as a request body (null where not recorded)."""
    values = {k: None if v != v else float(v) for k, v in row.items()}
    return {**values, "quiz_attempts": int(values["quiz_attempts"])}


def test_a_test_students_explanation_says_how_sure_it_is(client, pipeline_run):
    X = XaiService(pipeline_run.settings).require_data().X_test
    sid, features = X.index[3], _recorded(X.iloc[3])
    call = {"model": "rf", "features": features, "student_id": sid}
    body = client.post("/explain/shap", json=call).json()
    found = body["confidence"]
    assert found["n_refits"] == pipeline_run.settings.confidence_refits
    assert set(found["margins"]) == set(FEATURE_COLUMNS) == set(found["firm"])
    for f, value in body["shap_values"].items():
        assert found["firm"][f] == (abs(value) > found["margins"][f])
    # Not without the id, and not for values the refits never saw
    assert (
        client.post("/explain/shap", json={**call, "student_id": None}).json()["confidence"] is None
    )
    edited = {**call, "features": {**features, "attendance_rate": 0.123}}
    assert client.post("/explain/shap", json=edited).json()["confidence"] is None


def test_groups_and_interactions_add_up_to_the_explanation(client):
    call = {"model": "rf", "features": STUDENT}
    shap = client.post("/explain/shap", json=call).json()
    assert sum(shap["groups"].values()) == pytest.approx(
        sum(shap["shap_values"].values()), abs=1e-4
    )
    pairs = client.post("/explain/interactions", json=call).json()["pairs"]
    sizes = [abs(p["effect"]) for p in pairs]
    assert pairs and sizes == sorted(sizes, reverse=True)
    flat = client.post("/explain/interactions", json={**call, "model": "logreg"}).json()
    assert flat["pairs"] == []


def test_a_rule_is_about_the_decision_made(client):
    for features in (STUDENT, STRUGGLING):
        call = {"model": "logreg", "features": features}
        rule = client.post("/explain/rule", json=call).json()
        assert (
            rule["flagged_at_risk"] == client.post("/predict", json=call).json()["flagged_at_risk"]
        )
        assert 1 <= len(rule["conditions"]) <= 3 and rule["n_fitting"] >= 30
        assert rule["precision_lower"] <= rule["precision"]


def test_similar_students_are_groups(client):
    body = client.post("/explain/similar", json={"features": STRUGGLING}).json()
    assert min(body["n_succeeded"], body["n_others"]) >= 20
    assert len(body["habits"]) == 6


def test_new_results_are_served_or_say_how_to_get_them(client, pipeline_run, quality_run):
    for path, name in (("confidence", "confidence"), ("methods", "methods")):
        body = client.get(f"/explanation-{path}").json()
        stored = pipeline_run.settings.metrics_dir / f"explanation_{name}.json"
        assert body == json.loads(stored.read_text())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "svc", lambda: XaiService(quality_run.settings))
        missing = client.get("/explanation-confidence")
    assert missing.status_code == 404 and "xai-ed confidence" in missing.json()["detail"]


def test_explanation_quality_is_served_when_the_truth_is_known(client, quality_run):
    # pipeline_run's records have gaps, so the stage was skipped there
    missing = client.get("/explanation-quality")
    assert missing.status_code == 404 and "xai-ed quality" in missing.json()["detail"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "svc", lambda: XaiService(quality_run.settings))
        body = client.get("/explanation-quality").json()
    stored = quality_run.settings.metrics_dir / "explanation_quality.json"
    assert body == json.loads(stored.read_text())
    assert set(body["models"]) == set(quality_run.models)
