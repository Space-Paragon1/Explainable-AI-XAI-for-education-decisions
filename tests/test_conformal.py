"""Conformal prediction sets: the quantile, the coverage guarantee, the band, the reports."""

from __future__ import annotations

import numpy as np
import pytest

from xai_ed.conformal import (
    AT_RISK,
    ON_TRACK,
    ConformalRule,
    conformal_quantile,
    conformal_rule,
    coverage_curve,
    fit_conformal,
    set_metrics,
)
from xai_ed.settings import Settings
from xai_ed.translator import summarize_for_instructor


def _students(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probabilities and outcomes drawn from them, ~25% at risk."""
    p = 1.0 / (1.0 + np.exp(-(1.3 + 1.2 * rng.standard_normal(n))))
    return p, (rng.random(n) < p).astype(int)


class _Model:
    """Just what ``conformal_rule`` reads from a CalibratedModel."""

    def __init__(self, p: np.ndarray, y: np.ndarray) -> None:
        self.oof_p_mastery_, self.oof_y_ = p, y


# ── The quantile ──────────────────────────────────────────────────────────────


def test_quantile_is_the_finite_sample_order_statistic():
    scores = np.arange(1, 20, dtype=float)  # 19 scores
    # ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(scores[::-1], 0.1) == 18.0
    # ceil(20 * 0.5) = 10th smallest
    assert conformal_quantile(scores, 0.5) == 10.0


def test_quantile_is_infinite_when_the_level_cannot_be_reached():
    assert conformal_quantile([0.2, 0.4, 0.6], 0.1) == float("inf")  # needs 4 scores


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_alpha_must_be_a_proper_fraction(alpha):
    with pytest.raises(ValueError, match="alpha"):
        fit_conformal([0.2, 0.8], [0, 1], alpha)


# ── The guarantee ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_each_outcome_is_covered_at_the_level(alpha):
    """
    Split conformal on exchangeable data: averaged over calibration draws, each outcome's
    coverage is at least 1 - alpha and at most 1 - alpha + 1 / (n_class + 1).
    """
    rng = np.random.default_rng(0)
    cov = {AT_RISK: [], ON_TRACK: []}
    n_at_risk = []
    for _ in range(300):
        p_cal, y_cal = _students(400, rng)
        p_test, y_test = _students(2000, rng)
        rule = fit_conformal(p_cal, y_cal, alpha)
        m = set_metrics(y_test, p_test, rule)
        cov[AT_RISK].append(m["coverage_at_risk"])
        cov[ON_TRACK].append(m["coverage_on_track"])
        n_at_risk.append(rule.n_at_risk)
    level = 1 - alpha
    slack = 1 / (min(n_at_risk) + 1)
    for outcome, values in cov.items():
        mean = float(np.mean(values))
        assert level - 0.005 <= mean <= level + slack + 0.005, (outcome, mean)


def test_a_model_that_cannot_rank_refers_almost_everyone():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.6, 0.9, 3000)
    y = (rng.random(3000) < 0.75).astype(int)  # outcome unrelated to p
    rule = fit_conformal(p[:1500], y[:1500], 0.1)
    assert set_metrics(y[1500:], p[1500:], rule)["refer_rate"] > 0.75


def test_a_perfect_model_refers_no_one():
    p = np.r_[np.full(200, 0.1), np.full(600, 0.9)]
    y = np.r_[np.zeros(200, int), np.ones(600, int)]
    rule = fit_conformal(p, y, 0.1)
    m = set_metrics(y, p, rule)
    assert rule.band is None
    assert m["refer_rate"] == 0 and m["coverage"] == 1 and m["decided_accuracy"] == 1


# ── The band ──────────────────────────────────────────────────────────────────


def test_sets_follow_the_band():
    rng = np.random.default_rng(2)
    p_cal, y_cal = _students(1000, rng)
    rule = fit_conformal(p_cal, y_cal, 0.1)
    band = rule.band
    assert band is not None
    lo, hi = band
    grid = np.linspace(0.001, 0.999, 999)
    refer = rule.refer(grid)
    np.testing.assert_array_equal(refer, (grid >= lo) & (grid <= hi))
    assert rule.prediction_set(lo - 0.01) == [AT_RISK]
    assert rule.prediction_set((lo + hi) / 2) == [AT_RISK, ON_TRACK]
    assert rule.prediction_set(hi + 0.01) == [ON_TRACK]


def test_empty_sets_between_the_quantiles_are_referred():
    rule = ConformalRule(alpha=0.4, q_at_risk=0.4, q_on_track=0.3, n_at_risk=50, n_on_track=50)
    assert rule.band is None  # at-risk kept below 0.4, on-track from 0.7
    assert rule.prediction_set(0.55) == []
    assert bool(rule.refer(np.array([0.55]))[0])
    m = set_metrics(np.array([0, 1, 1]), np.array([0.3, 0.55, 0.8]), rule)
    assert m["empty_rate"] == pytest.approx(1 / 3)
    assert m["refer_rate"] == pytest.approx(1 / 3)
    assert m["decided_accuracy"] == 1.0


def test_a_higher_level_refers_more_students():
    rng = np.random.default_rng(3)
    p, y = _students(2000, rng)
    curve = coverage_curve(_Model(p[:1000], y[:1000]), y[1000:], p[1000:], [0.3, 0.2, 0.1, 0.05])
    rates = [row["refer_rate"] for row in curve]
    assert rates == sorted(rates)
    assert [row["alpha"] for row in curve] == [0.3, 0.2, 0.1, 0.05]


def test_set_metrics_by_hand():
    rule = ConformalRule(alpha=0.1, q_at_risk=0.7, q_on_track=0.5, n_at_risk=9, n_on_track=9)
    # at-risk kept when p <= 0.7, on-track when p >= 0.5: band [0.5, 0.7]
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.2, 0.9, 0.6, 0.8, 0.3])
    m = set_metrics(y, p, rule)
    # covered: yes, no (0.9 > 0.7), yes (band), yes, no (0.3 < 0.5)
    assert m["coverage"] == pytest.approx(3 / 5)
    assert m["coverage_at_risk"] == pytest.approx(1 / 2)
    assert m["coverage_on_track"] == pytest.approx(2 / 3)
    assert m["refer_rate"] == pytest.approx(1 / 5)
    assert m["decided_accuracy"] == pytest.approx(2 / 4)
    assert m["mean_set_size"] == pytest.approx(6 / 5)


# ── From a model, to JSON ─────────────────────────────────────────────────────


def test_rule_comes_from_out_of_fold_predictions():
    rng = np.random.default_rng(4)
    p, y = _students(500, rng)
    assert conformal_rule(_Model(p, y), 0.1) == fit_conformal(p, y, 0.1)
    with pytest.raises(ValueError, match="out-of-fold"):
        conformal_rule(object(), 0.1)


def test_json_and_student_views():
    rule = fit_conformal([0.1, 0.2, 0.7, 0.8, 0.9], [0, 0, 1, 1, 1], 0.1)  # too few to reach 90%
    d = rule.to_dict()
    assert d["q_at_risk"] is None and d["q_on_track"] is None  # infinite: always kept
    assert d["level"] == pytest.approx(0.9) and d["band"] == [0.0, 1.0]
    student = rule.for_student(0.5)
    assert student == {
        "level": 0.9,
        "prediction_set": [AT_RISK, ON_TRACK],
        "refer_to_human": True,
        "refer_band": [0.0, 1.0],
    }


# ── Settings and the instructor report ────────────────────────────────────────


def test_settings(monkeypatch):
    monkeypatch.setenv("XAI_ED_CONFORMAL_ALPHA", "0.2")
    monkeypatch.setenv("XAI_ED_CONFORMAL_ALPHAS_REPORT", "[0.2, 0.1, 0.2]")
    s = Settings()
    assert s.conformal_alpha == 0.2 and s.conformal_alphas_report == [0.1, 0.2]
    with pytest.raises(ValueError):
        Settings(conformal_alphas_report=[0.1, 1.0])
    with pytest.raises(ValueError):
        Settings(conformal_alpha=0)


def _report(conformal):
    names = ["avg_quiz_score", "prereq_mastery"]
    return summarize_for_instructor(
        names,
        {"avg_quiz_score": 68.0, "prereq_mastery": 0.5},
        [-0.4, 0.1],
        0.72,
        model_name="ebm",
        threshold=0.85,
        conformal=conformal,
    )


def test_instructor_report_refers_when_the_model_cannot_tell():
    refer = {
        "level": 0.9,
        "prediction_set": [AT_RISK, ON_TRACK],
        "refer_to_human": True,
        "refer_band": [0.63, 0.91],
    }
    text = _report(refer)
    assert "Conformal set: {at-risk, on-track} at 90% (cannot tell, refer to a human)" in text
    assert "Recommended action: Refer to an advisor" in text

    decided = {**refer, "prediction_set": [AT_RISK], "refer_to_human": False}
    text = _report(decided)
    assert "Conformal set: {at-risk} at 90% (the model can decide)" in text
    assert "Recommended action: Check in this week" in text  # the tier's own action

    assert "Conformal set" not in _report(None)
