"""
test_calibration.py — Platt scaling, the at-risk decision threshold and the decision rule.
"""

import numpy as np
import pytest
from scipy.special import expit

from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.data_loader import make_split
from xai_ed.decision import DEFAULT_THRESHOLD, decision_threshold, predict_on_track
from xai_ed.evaluate import evaluate_binary
from xai_ed.train_model import base_score, build_calibrated_model, choose_threshold, fit_platt


@pytest.fixture(scope="module")
def train_data():
    df = generate_student_dataset(n=1200, seed=11)
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)


@pytest.fixture(scope="module", params=["logreg", "rf"])
def fitted(request, train_data):
    X, y = train_data
    return build_calibrated_model(request.param).fit(X, y)


def test_fit_platt_recovers_known_parameters():
    rng = np.random.default_rng(0)
    s = rng.normal(size=20_000)
    y = (rng.random(20_000) < expit(1.7 * s - 0.4)).astype(int)
    a, b = fit_platt(s, y)
    assert a == pytest.approx(1.7, abs=0.08)
    assert b == pytest.approx(-0.4, abs=0.06)


@pytest.mark.parametrize("target", [0.5, 0.8, 0.95])
def test_choose_threshold_is_the_smallest_meeting_target(target):
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.75).astype(int)
    p = np.clip(0.4 * y + 0.6 * rng.random(2000), 0, 1)
    t = choose_threshold(y, p, target)
    at_risk = p[y == 0]
    assert (at_risk < t).mean() >= target
    # Any lower threshold misses the target
    assert (at_risk < np.nextafter(t, 0.0) - 1e-12).mean() < target


def test_calibrated_model_matches_base_rate_out_of_fold(fitted, train_data):
    _, y = train_data
    assert fitted.oof_summary_["mean_p_mastery"] == pytest.approx(y.mean(), abs=0.01)


def test_threshold_meets_target_recall_out_of_fold(fitted):
    summary = fitted.oof_summary_
    assert summary["at_risk_recall"] >= summary["target_at_risk_recall"]
    assert 0 < fitted.threshold_ < 1


def test_no_class_weights(fitted):
    clf = fitted.base_.named_steps["clf"]
    assert clf.get_params().get("class_weight") is None


def test_random_forest_fits_in_parallel_but_predicts_in_tree_order(fitted, train_data):
    # Threads finishing in a different order would otherwise change the sums in the
    # last bits and reorder near-tied students between runs.
    if fitted.base.named_steps["clf"].__class__.__name__ != "RandomForestClassifier":
        pytest.skip("only forests sum their trees across threads")
    assert fitted.base.named_steps["clf"].n_jobs == -1  # the unfitted template
    assert fitted.base_.named_steps["clf"].n_jobs == 1  # the fitted model
    X, _ = train_data
    first = fitted.predict_proba(X)
    for _ in range(3):
        np.testing.assert_array_equal(fitted.predict_proba(X), first)


def test_probabilities_and_decisions_are_consistent(fitted, train_data):
    X, _ = train_data
    proba = fitted.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba > 0) & (proba < 1)).all()
    p = proba[:, 1]
    np.testing.assert_array_equal(fitted.predict(X), (p >= fitted.threshold_).astype(int))
    np.testing.assert_array_equal(predict_on_track(fitted, X), fitted.predict(X))
    assert decision_threshold(fitted) == fitted.threshold_


def test_calibrated_log_odds_are_affine_in_base_score(fitted, train_data):
    X, _ = train_data
    np.testing.assert_allclose(
        fitted.decision_function(X),
        fitted.platt_a_ * base_score(fitted.base_, X) + fitted.platt_b_,
    )


def test_plain_pipelines_fall_back_to_half(trained_logreg):
    assert decision_threshold(trained_logreg) == DEFAULT_THRESHOLD


def test_held_out_probabilities_are_calibrated():
    """Phase 0 exit criterion: probabilities pass a calibration check on unseen students."""
    df = generate_student_dataset(n=3000, seed=42).set_index("student_id", drop=False)
    split = make_split(df)
    train, test = df.loc[split.train_ids], df.loc[split.test_ids]
    model = build_calibrated_model("logreg").fit(
        train[FEATURE_COLUMNS], train[TARGET_COLUMN].astype(int)
    )
    m = evaluate_binary(model, test[FEATURE_COLUMNS], test[TARGET_COLUMN].astype(int))
    assert m["ece"] < 0.06
    assert m["mean_predicted_mastery"] == pytest.approx(m["mastery_rate_test"], abs=0.03)
    assert m["at_risk_recall"] >= 0.70
