"""Metric primitives, bootstrap intervals, DeLong, McNemar and Holm (xai_ed.evaluate / .inference)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xai_ed.evaluate import (
    binary_metrics,
    brier_decomposition,
    expected_calibration_error,
)
from xai_ed.inference import (
    bootstrap_intervals,
    delong_covariance,
    delong_interval,
    delong_test,
    flag_top,
    holm,
    mcnemar_at_flag_rate,
    mcnemar_exact,
)


@st.composite
def labelled_scores(draw, min_size=8, max_size=120):
    """Labels with both classes present and probabilities with plenty of ties."""
    n = draw(st.integers(min_size, max_size))
    y = draw(st.lists(st.integers(0, 1), min_size=n, max_size=n))
    if len(set(y)) < 2:
        y[0], y[1] = 0, 1
    decimals = draw(st.sampled_from([1, 2, 6]))  # 1 decimal: heavy ties
    p = draw(
        st.lists(st.floats(0, 1, allow_nan=False), min_size=n, max_size=n).map(
            lambda v: np.round(v, decimals)
        )
    )
    return np.asarray(y), np.asarray(p, dtype=float)


def _reference_ece(y, p, n_bins=10):
    """The loop-based ECE the project used before (kept as the reference)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return ece


# ── Metric primitives against scikit-learn ────────────────────────────────────


@settings(max_examples=150, deadline=None)
@given(labelled_scores(), st.floats(0.05, 0.95))
def test_binary_metrics_match_sklearn(data, threshold):
    y, p = data
    m = binary_metrics(y, p, threshold)
    pred = (p >= threshold).astype(int)
    at_risk, flagged = 1 - y, 1 - pred
    expected = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "mcc": matthews_corrcoef(y, pred),
        "at_risk_recall": recall_score(at_risk, flagged, zero_division=0),
        "at_risk_precision": precision_score(at_risk, flagged, zero_division=0),
        "at_risk_f1": f1_score(at_risk, flagged, zero_division=0),
        "at_risk_pr_auc": average_precision_score(at_risk, 1 - p),
        "flag_rate": flagged.mean(),
        "ece": _reference_ece(y.astype(float), p),
    }
    for key, value in expected.items():
        assert m[key] == pytest.approx(value, abs=1e-12), key


def test_undefined_ranking_metrics_are_nan():
    m = binary_metrics(np.ones(5, dtype=int), np.linspace(0.1, 0.9, 5), 0.5)
    assert np.isnan(m["roc_auc"])
    assert np.isnan(m["at_risk_pr_auc"])


def test_ece_of_a_perfectly_calibrated_bin_is_zero():
    y = np.array([1, 1, 1, 0] * 25)
    assert expected_calibration_error(y, np.full(100, 0.75)) == pytest.approx(0.0)


def test_brier_decomposition_is_exact_when_bins_are_constant():
    rng = np.random.default_rng(3)
    p = rng.choice([0.05, 0.25, 0.45, 0.65, 0.85], size=500)  # one value per bin
    y = (rng.random(500) < p).astype(int)
    d = brier_decomposition(y, p)
    brier = np.mean((p - y) ** 2)
    assert d["brier_reliability"] - d["brier_resolution"] + d["brier_uncertainty"] == pytest.approx(
        brier
    )
    assert d["brier_uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))


# ── Bootstrap ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def noisy_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.7).astype(int)
    p = np.clip(0.55 + 0.25 * (y - 0.5) + rng.normal(0, 0.2, 400), 0.01, 0.99)
    return y, p


def test_bootstrap_intervals_are_reproducible_and_bracket_the_estimate(noisy_scores):
    y, p = noisy_scores

    def fn(yy, pp):
        return binary_metrics(yy, pp, 0.6)

    first = bootstrap_intervals(y, p, fn, n_boot=300, seed=7)
    assert first == bootstrap_intervals(y, p, fn, n_boot=300, seed=7)
    assert first != bootstrap_intervals(y, p, fn, n_boot=300, seed=8)
    point = fn(y, p)
    for key in ("roc_auc", "at_risk_recall", "at_risk_precision", "brier_score", "ece"):
        lo, hi = first[key]
        assert lo <= point[key] <= hi, key
        assert hi - lo > 0, key


def test_bootstrap_intervals_narrow_with_more_students(noisy_scores):
    y, p = noisy_scores

    def auc_only(yy, pp):
        return {"roc_auc": binary_metrics(yy, pp, 0.5)["roc_auc"]}

    small = bootstrap_intervals(y[:100], p[:100], auc_only, n_boot=400, seed=1)["roc_auc"]
    large = bootstrap_intervals(y, p, auc_only, n_boot=400, seed=1)["roc_auc"]
    assert large[1] - large[0] < small[1] - small[0]


# ── DeLong ────────────────────────────────────────────────────────────────────


def _delong_brute_force(y, scores):
    """DeLong's covariance straight from the definition, O(m·n) per model."""
    y = np.asarray(y).astype(bool)
    v10, v01, aucs = [], [], []
    for s in scores:
        s = np.asarray(s, dtype=float)
        pos, neg = s[y], s[~y]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        aucs.append(psi.mean())
        v10.append(psi.mean(axis=1))
        v01.append(psi.mean(axis=0))
    m, n = y.sum(), (~y).sum()
    cov = np.atleast_2d(np.cov(np.vstack(v10))) / m + np.atleast_2d(np.cov(np.vstack(v01))) / n
    return np.asarray(aucs), cov


@settings(max_examples=60, deadline=None)
@given(labelled_scores(min_size=10, max_size=80), st.integers(0, 2**32 - 1))
def test_delong_matches_its_definition(data, seed):
    y, p = data
    if min(y.sum(), (1 - y).sum()) < 2:
        y = y.copy()
        y[:2], y[2:4] = 0, 1
    other = np.round(np.random.default_rng(seed).random(len(y)), 2)
    aucs, cov = delong_covariance(y, [p, other])
    ref_aucs, ref_cov = _delong_brute_force(y, [p, other])
    np.testing.assert_allclose(aucs, ref_aucs, atol=1e-12)
    np.testing.assert_allclose(cov, ref_cov, atol=1e-12)
    assert aucs[0] == pytest.approx(roc_auc_score(y, p))


def test_delong_identical_scores_are_not_different(noisy_scores):
    y, p = noisy_scores
    r = delong_test(y, p, p)
    assert r["difference"] == 0.0
    assert r["p_value"] == 1.0


def test_delong_detects_a_clearly_better_model(noisy_scores):
    y, p = noisy_scores
    weak = np.clip(p + np.random.default_rng(1).normal(0, 0.4, len(p)), 0, 1)
    r = delong_test(y, p, weak)
    assert r["difference"] > 0
    assert r["p_value"] < 0.01
    assert r["difference_lower"] > 0  # the interval excludes no difference


def test_delong_interval_contains_the_auc(noisy_scores):
    y, p = noisy_scores
    lo, hi = delong_interval(y, p)
    assert lo < roc_auc_score(y, p) < hi


def test_delong_needs_both_classes():
    with pytest.raises(ValueError):
        delong_covariance([1, 1, 1, 0], [np.array([0.1, 0.2, 0.3, 0.4])])


# ── McNemar and Holm ──────────────────────────────────────────────────────────


def test_mcnemar_exact_counts_and_p_value():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    b = np.array([1, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=bool)
    r = mcnemar_exact(a, b)
    assert (r["n01"], r["n10"]) == (3, 1)
    assert r["p_value"] == pytest.approx(binomtest(1, 4, 0.5).pvalue)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_flag_top_flags_exactly_n_highest():
    risk = np.array([0.2, 0.9, 0.5, 0.9, 0.1])
    assert flag_top(risk, 2).tolist() == [False, True, False, True, False]
    assert flag_top(risk, 0).sum() == 0
    assert flag_top(risk, 10).sum() == 5


def test_mcnemar_at_flag_rate_flags_the_same_number_for_both(noisy_scores):
    y, p = noisy_scores
    r = mcnemar_at_flag_rate(y, p, 1 - p, flag_rate=0.25)
    assert r["n_flagged"] == round(0.25 * len(y))
    # B ranks students backwards, so A is right where B is wrong far more often
    assert r["n10"] > r["n01"]
    assert r["p_value"] < 1e-6


def test_holm_matches_a_hand_worked_example():
    # sorted: .005×4 = .02, .01×3 = .03, .03×2 = .06, .04×1 = .04 → raised to .06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []
