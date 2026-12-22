"""
inference.py — How sure we are about each number, and whether two models differ.

- ``bootstrap_intervals``: percentile bootstrap confidence intervals for every
  test metric (resampling test students with replacement).
- ``delong_test``: DeLong's test for the difference between two ROC-AUCs measured
  on the same students, using Sun & Xu's (2014) fast algorithm.
- ``mcnemar_at_flag_rate``: exact McNemar test with both models flagging the same
  number of students, so the test compares the models rather than their thresholds.
- ``corrected_resampled_test``: mean, interval and t-test for scores from the folds of a
  (repeated) cross-validation, whose training sets overlap.
- ``holm``: Holm–Bonferroni adjustment for a family of tests.

References: DeLong, DeLong & Clarke-Pearson (1988), Biometrics 44(3);
Sun & Xu (2014), IEEE Signal Processing Letters 21(11); Nadeau & Bengio (2003),
Machine Learning 52(3); Holm (1979), Scandinavian Journal of Statistics 6(2).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm, rankdata
from scipy.stats import t as student_t

MetricFn = Callable[[np.ndarray, np.ndarray], Mapping[str, float]]


# ── Bootstrap ─────────────────────────────────────────────────────────────────


def bootstrap_intervals(
    y_true: Any,
    proba: Any,
    metric_fn: MetricFn,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """
    Percentile bootstrap interval for every metric ``metric_fn(y, proba)`` returns.

    Students are resampled with replacement ``n_boot`` times with a seeded RNG, so
    the intervals are reproducible. A metric undefined on a resample (NaN) is left
    out of that metric's quantiles.
    """
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    keys = list(metric_fn(y, p))
    draws = np.empty((n_boot, len(keys)))
    for b in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        m = metric_fn(y[idx], p[idx])
        draws[b] = [m[k] for k in keys]
    tail = (1.0 - level) / 2.0
    lower = np.nanquantile(draws, tail, axis=0)
    upper = np.nanquantile(draws, 1.0 - tail, axis=0)
    return {k: (float(lo), float(hi)) for k, lo, hi in zip(keys, lower, upper, strict=True)}


# ── DeLong ────────────────────────────────────────────────────────────────────


def delong_covariance(y_true: Any, scores: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    ROC-AUCs of several score vectors on the same students, and their covariance
    matrix under DeLong's method.

    Returns ``(aucs, cov)`` with ``aucs`` of shape (k,) and ``cov`` of shape (k, k).
    """
    y = np.asarray(y_true).astype(bool)
    s = np.vstack([np.asarray(v, dtype=float) for v in scores])
    pos, neg = s[:, y], s[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("DeLong's method needs at least two students in each class")
    tx = np.vstack([rankdata(row) for row in pos])
    ty = np.vstack([rankdata(row) for row in neg])
    tz = np.vstack([rankdata(row) for row in np.hstack([pos, neg])])
    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    v_pos = (tz[:, :m] - tx) / n  # each positive's share of negatives it outranks
    v_neg = 1.0 - (tz[:, m:] - ty) / m  # each negative's share of positives above it
    cov = np.atleast_2d(np.cov(v_pos)) / m + np.atleast_2d(np.cov(v_neg)) / n
    return aucs, cov


def delong_interval(y_true: Any, score: Any, level: float = 0.95) -> tuple[float, float]:
    """Normal-approximation confidence interval for one ROC-AUC (DeLong variance)."""
    aucs, cov = delong_covariance(y_true, [score])
    half = norm.ppf(0.5 + level / 2.0) * np.sqrt(cov[0, 0])
    return float(max(0.0, aucs[0] - half)), float(min(1.0, aucs[0] + half))


def delong_test(y_true: Any, score_a: Any, score_b: Any, level: float = 0.95) -> dict[str, float]:
    """
    Two-sided DeLong test of AUC(a) = AUC(b) for scores on the same students.

    Returns both AUCs, their difference with a confidence interval, the z statistic
    and the p-value. Identical rankings give a p-value of 1.
    """
    aucs, cov = delong_covariance(y_true, [score_a, score_b])
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        z, p_value, half = 0.0, 1.0, 0.0
    else:
        z = diff / np.sqrt(var)
        p_value = float(2.0 * norm.sf(abs(z)))
        half = float(norm.ppf(0.5 + level / 2.0) * np.sqrt(var))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "difference": diff,
        "difference_lower": diff - half,
        "difference_upper": diff + half,
        "z": float(z),
        "p_value": p_value,
    }


# ── McNemar at a matched operating point ──────────────────────────────────────


def flag_top(risk: Any, n_flag: int) -> np.ndarray:
    """Boolean mask flagging the ``n_flag`` highest-risk students (ties: earlier first)."""
    r = np.asarray(risk, dtype=float)
    flags = np.zeros(len(r), dtype=bool)
    flags[np.argsort(-r, kind="mergesort")[: max(0, min(n_flag, len(r)))]] = True
    return flags


def mcnemar_exact(correct_a: Any, correct_b: Any) -> dict[str, float]:
    """
    Exact (binomial) McNemar test on two models' per-student correctness.

    ``n01``: students A gets wrong and B gets right; ``n10``: the reverse. Under the
    null hypothesis each discordant student is equally likely to fall either way.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    p_value = 1.0 if n01 + n10 == 0 else float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return {"n01": n01, "n10": n10, "p_value": p_value}


def mcnemar_at_flag_rate(
    y_true: Any, p_mastery_a: Any, p_mastery_b: Any, flag_rate: float
) -> dict[str, float]:
    """
    McNemar test with each model flagging the same ``flag_rate`` share of students,
    highest risk first. ``y_true`` is mastery (1 = on track); a flag is correct when
    the student is truly at risk, and no flag is correct when they are on track.
    """
    y = np.asarray(y_true).astype(int)
    n_flag = round(flag_rate * len(y))
    at_risk = y == 0
    flags_a = flag_top(1.0 - np.asarray(p_mastery_a, dtype=float), n_flag)
    flags_b = flag_top(1.0 - np.asarray(p_mastery_b, dtype=float), n_flag)
    return {
        "flag_rate": float(flag_rate),
        "n_flagged": int(n_flag),
        **mcnemar_exact(flags_a == at_risk, flags_b == at_risk),
    }


# ── Cross-validation folds ────────────────────────────────────────────────────


def corrected_resampled_test(
    values: Sequence[float], test_train_ratio: float, level: float = 0.95
) -> dict[str, float]:
    """
    Mean of fold scores (or paired differences) with an interval and a two-sided t-test
    against zero.

    The folds of a cross-validation share most of their training students, so their scores
    are not independent and the usual standard error is far too small. Nadeau & Bengio's
    correction replaces 1/J by 1/J + n_test/n_train (``test_train_ratio``: 1/(k − 1) for
    k folds, repeated or not). Values that are all equal give a p-value of 1 at zero.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        raise ValueError("the corrected test needs at least two folds")
    mean = float(v.mean())
    se = float(np.sqrt((1.0 / n + test_train_ratio) * v.var(ddof=1)))
    if se <= 1e-15:
        return {
            "mean": mean,
            "lower": mean,
            "upper": mean,
            "p_value": 1.0 if abs(mean) <= 1e-15 else 0.0,
        }
    half = float(student_t.ppf(0.5 + level / 2.0, n - 1)) * se
    return {
        "mean": mean,
        "lower": mean - half,
        "upper": mean + half,
        "p_value": float(2.0 * student_t.sf(abs(mean) / se, n - 1)),
    }


# ── Multiple comparisons ──────────────────────────────────────────────────────


def holm(p_values: Sequence[float]) -> list[float]:
    """
    Holm–Bonferroni adjusted p-values: the i-th smallest p-value is multiplied by
    (m − i + 1), then made non-decreasing and capped at 1. Controls the chance of any
    false positive across the family at the nominal level.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="mergesort")):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()
