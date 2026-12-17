"""
test_api.py — Contract tests for every documented REST endpoint.

The API is pointed at a fresh pipeline run (see ``pipeline_run`` in conftest.py).
"""

import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

import app as api
from xai_ed.config import FEATURE_COLUMNS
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
    ("POST", "/predict", {"model": "rf", "features": STUDENT}),
    ("POST", "/predict", {"model": "logreg", "features": STRUGGLING}),
    ("POST", "/explain/shap", {"model": "rf", "features": STUDENT}),
    ("POST", "/explain/shap", {"model": "logreg", "features": STRUGGLING}),
    ("POST", "/explain/shap", {"model": "rf", "features": STUDENT, "student_index": 3}),
    ("POST", "/explain/counterfactual", {"model": "rf", "features": STRUGGLING}),
    ("POST", "/explain/lime", {"model": "rf", "features": STUDENT, "num_samples": 100}),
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
    metrics = client.get("/models/metrics").json()["metrics"]
    assert set(metrics) == set(pipeline_run.models)
    for m in metrics.values():
        for key in ("at_risk_recall", "at_risk_precision", "at_risk_pr_auc", "ece", "threshold"):
            assert key in m


def test_unknown_model_is_404(client):
    response = client.post("/predict", json={"model": "nope", "features": STUDENT})
    assert response.status_code == 404


def test_out_of_range_features_are_422(client):
    response = client.post(
        "/predict", json={"model": "rf", "features": {**STUDENT, "attendance_rate": 1.7}}
    )
    assert response.status_code == 422
