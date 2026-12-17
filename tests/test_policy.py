"""Decision policies and decision-focused metrics (xai_ed.policy)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.policy import (
    at_capacity,
    capacity_metrics,
    capacity_threshold,
    cost_threshold,
    expected_cost,
    implied_cost_ratio,
    net_benefit,
    net_benefit_flag_all,
    policy_threshold,
    recall_threshold,
)
from xai_ed.settings import Settings
from xai_ed.train_model import build_calibrated_model


@st.composite
def cohorts(draw):
    n = draw(st.integers(5, 80))
    y = np.asarray(draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)))
    p = np.round(np.asarray(draw(st.lists(st.floats(0, 1), min_size=n, max_size=n))), 2)
    return y, p


@settings(max_examples=200, deadline=None)
@given(cohorts(), st.floats(0.1, 20), st.floats(0.1, 20))
def test_cost_threshold_is_the_cheapest_possible(cohort, c_missed, c_outreach):
    y, p = cohort
    t = cost_threshold(y, p, c_missed, c_outreach)
    chosen = expected_cost(y, p, t, c_missed, c_outreach)
    # Every distinct rule "flag p < c" for c just above each score, or flag nobody
    candidates = [0.0] + [np.nextafter(v, np.inf) for v in np.unique(p)]
    best = min(expected_cost(y, p, c, c_missed, c_outreach) for c in candidates)
    assert chosen == pytest.approx(best)


def test_cost_threshold_extremes():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 1])
    p = np.array([0.1, 0.3, 0.4, 0.6, 0.7, 0.75, 0.8, 0.9])
    # Missing a student is ruinous: flag every at-risk student
    t = cost_threshold(y, p, cost_missed=1000, cost_outreach=1)
    assert np.all(p[y == 0] < t)
    # Unneeded outreach is ruinous: flag no on-track student. The two lowest scores
    # are both at risk, and reaching them costs nothing extra, so they are flagged.
    t = cost_threshold(y, p, cost_missed=1, cost_outreach=1000)
    assert not np.any((p < t) & (y == 1))
    assert np.sum(p < t) == 2


def test_capacity_threshold_flags_the_requested_share():
    p = np.linspace(0.01, 0.99, 200)
    for capacity in (0.05, 0.2, 0.5, 1.0):
        assert np.sum(p < capacity_threshold(p, capacity)) == int(np.ceil(capacity * 200))


def test_recall_threshold_meets_its_target():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.75).astype(int)
    p = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 500), 0, 1)
    for target in (0.5, 0.8, 0.95):
        t = recall_threshold(y, p, target)
        assert np.mean(p[y == 0] < t) >= target


def test_policy_threshold_dispatches_and_rejects_unknown_policies():
    y = np.array([0, 1, 0, 1, 1, 1])
    p = np.array([0.2, 0.9, 0.4, 0.7, 0.8, 0.6])
    assert policy_threshold("recall", y, p, target_at_risk_recall=1.0) == recall_threshold(
        y, p, 1.0
    )
    assert policy_threshold("capacity", y, p, capacity=0.5) == capacity_threshold(p, 0.5)
    with pytest.raises(ValueError):
        policy_threshold("magic", y, p)  # type: ignore[arg-type]


@pytest.mark.parametrize("ratio", [1.0, 4.0, 9.0])
def test_implied_cost_ratio_inverts_the_bayes_threshold(ratio):
    # With calibrated probabilities, the cost-optimal threshold is ratio / (1 + ratio)
    assert implied_cost_ratio(ratio / (1 + ratio)) == pytest.approx(ratio)
    assert implied_cost_ratio(1.0) == float("inf")


def test_expected_cost_counts_misses_and_unneeded_outreach():
    y = np.array([0, 0, 1, 1])  # two at risk, two on track
    p = np.array([0.2, 0.7, 0.3, 0.9])
    # threshold 0.5 flags students 0 and 2: student 1 is missed, student 2 is unneeded
    assert expected_cost(y, p, 0.5, cost_missed=5, cost_outreach=1) == pytest.approx((5 + 1) / 4)


def test_at_capacity_flags_exactly_the_top_share():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    r = at_capacity(y, p, 0.3)  # the 3 lowest P(mastery): students 0, 1, 2
    assert r == {"n_flagged": 3, "precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3)}
    assert at_capacity(y, p, 0.01)["n_flagged"] == 1  # never zero students
    keys = set(capacity_metrics(y, p, [0.05, 0.1]))
    assert keys == {"precision_at_5", "recall_at_5", "precision_at_10", "recall_at_10"}


def test_net_benefit_matches_its_definition():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.3, 0.8, 0.9])  # risk = 0.9, 0.4, 0.7, 0.2, 0.1
    nb = net_benefit(y, p, [0.5])
    # flags risk >= 0.5: students 0 (at risk) and 2 (on track) → 1/5 − 1/5 × 1
    assert nb[0] == pytest.approx(1 / 5 - 1 / 5 * 0.5 / 0.5)
    # Flagging everyone equals a model that puts everyone at maximum risk
    pts = np.array([0.1, 0.3, 0.6])
    np.testing.assert_allclose(net_benefit(y, np.zeros(5), pts), net_benefit_flag_all(y, pts))


# ── Policies inside the calibrated model ──────────────────────────────────────


@pytest.fixture(scope="module")
def train_data():
    df = generate_student_dataset(n=900, seed=5)
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)


@pytest.mark.parametrize("policy", ["recall", "cost", "capacity"])
def test_calibrated_model_applies_its_policy(policy, train_data):
    X, y = train_data
    cfg = Settings(decision_policy=policy, cost_missed_at_risk=3.0, outreach_capacity=0.3)
    model = build_calibrated_model("logreg", settings=cfg).fit(X, y)
    oof_y, oof_p = model.oof_y_, model.oof_p_mastery_
    expected = {
        "recall": recall_threshold(oof_y, oof_p, cfg.target_at_risk_recall),
        "cost": cost_threshold(oof_y, oof_p, 3.0, 1.0),
        "capacity": capacity_threshold(oof_p, 0.3),
    }
    assert model.threshold_ == expected[policy]
    assert model.oof_summary_["policy"] == policy
    # Any other policy's threshold is available without refitting
    for other, t in expected.items():
        assert model.policy_threshold(other) == t


def test_settings_validate_policy_fields():
    with pytest.raises(ValidationError):
        Settings(decision_policy="random")
    with pytest.raises(ValidationError):
        Settings(capacity_report=[0.1, 1.5])
    assert Settings(capacity_report=[0.2, 0.05, 0.2]).capacity_report == [0.05, 0.2]
