"""
policy.py — Who gets outreach: the operating point, chosen by a stated policy.

A model gives each student a calibrated P(mastery). A *policy* turns that into a
threshold: a student is flagged for support when P(mastery) < threshold. Every
policy is fitted on out-of-fold **training** predictions, never on the test set.

- ``recall``:   the lowest threshold that catches a target share of at-risk
                students (the default: 80%).
- ``cost``:     the threshold that minimises total cost, given what a missed
                at-risk student costs relative to an unneeded outreach.
- ``capacity``: flag the share of students advisors can actually reach,
                highest risk first.

It also has the decision-focused views of a model: precision and recall when
advisors can only see the top k% of a cohort, expected cost per student, the cost
ratio a threshold implies, and decision curves (net benefit; Vickers & Elkin,
Medical Decision Making 26(6), 2006).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

Policy = Literal["recall", "cost", "capacity"]
POLICIES: tuple[Policy, ...] = ("recall", "cost", "capacity")


def _cut_after(sorted_p: np.ndarray, k: int) -> float:
    """Threshold that flags exactly the ``k`` lowest values (given no tie at the cut)."""
    if k <= 0:
        return float(sorted_p[0]) if len(sorted_p) else 0.0
    return float(np.nextafter(sorted_p[k - 1], np.inf))


# ── Thresholds ────────────────────────────────────────────────────────────────


def recall_threshold(y_true: Any, p_mastery: Any, target_at_risk_recall: float) -> float:
    """
    Smallest threshold t such that flagging ``p_mastery < t`` catches at least
    ``target_at_risk_recall`` of the truly at-risk students (y == 0).
    """
    y = np.asarray(y_true)
    p = np.asarray(p_mastery, dtype=float)
    at_risk_scores = np.sort(p[y == 0])
    if len(at_risk_scores) == 0:
        return 0.5
    k = int(np.ceil(target_at_risk_recall * len(at_risk_scores)))
    k = min(max(k, 1), len(at_risk_scores))
    return float(np.nextafter(at_risk_scores[k - 1], 1.0))


def cost_threshold(y_true: Any, p_mastery: Any, cost_missed: float, cost_outreach: float) -> float:
    """
    Threshold minimising ``cost_missed × (at-risk students not flagged) +
    cost_outreach × (on-track students flagged)`` on the given predictions.
    Among equally cheap thresholds, the one that flags fewest students wins.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_mastery, dtype=float)
    order = np.argsort(p, kind="mergesort")
    p_sorted, at_risk = p[order], y[order] == 0
    # Flagging the i lowest-P(mastery) students, for i = 0..n
    flagged_at_risk = np.r_[0, np.cumsum(at_risk)]
    flagged_on_track = np.r_[0, np.cumsum(~at_risk)]
    cost = cost_missed * (flagged_at_risk[-1] - flagged_at_risk) + cost_outreach * flagged_on_track
    # A cut can only fall between two different scores
    possible = np.r_[True, np.diff(p_sorted) > 0, True]
    best = int(np.flatnonzero(possible)[np.argmin(cost[possible])])
    return _cut_after(p_sorted, best)


def capacity_threshold(p_mastery: Any, capacity: float) -> float:
    """Threshold flagging (about) the ``capacity`` share of students with the lowest P(mastery)."""
    p_sorted = np.sort(np.asarray(p_mastery, dtype=float))
    k = min(len(p_sorted), int(np.ceil(capacity * len(p_sorted))))
    return _cut_after(p_sorted, k)


def policy_threshold(
    policy: Policy,
    y_true: Any,
    p_mastery: Any,
    *,
    target_at_risk_recall: float = 0.8,
    cost_missed: float = 5.0,
    cost_outreach: float = 1.0,
    capacity: float = 0.2,
) -> float:
    """The threshold ``policy`` chooses on these (out-of-fold training) predictions."""
    if policy == "recall":
        return recall_threshold(y_true, p_mastery, target_at_risk_recall)
    if policy == "cost":
        return cost_threshold(y_true, p_mastery, cost_missed, cost_outreach)
    if policy == "capacity":
        return capacity_threshold(p_mastery, capacity)
    raise ValueError(f"Unknown decision policy {policy!r}; choose from {POLICIES}")


# ── What a threshold means ────────────────────────────────────────────────────


def implied_cost_ratio(threshold: float) -> float:
    """
    The missed-student : unneeded-outreach cost ratio at which ``threshold`` is the
    best rule for calibrated probabilities. Flagging pays off when
    P(at risk) × cost_missed > P(on track) × cost_outreach, i.e. when
    P(mastery) < cost_missed / (cost_missed + cost_outreach); solving for the ratio
    gives threshold / (1 − threshold).
    """
    return float(threshold / (1.0 - threshold)) if threshold < 1.0 else float("inf")


def expected_cost(
    y_true: Any, p_mastery: Any, threshold: float, cost_missed: float, cost_outreach: float
) -> float:
    """Average cost per student of flagging ``p_mastery < threshold``."""
    y = np.asarray(y_true).astype(int)
    flagged = np.asarray(p_mastery, dtype=float) < threshold
    missed = np.sum(~flagged & (y == 0))
    unneeded = np.sum(flagged & (y == 1))
    return float((cost_missed * missed + cost_outreach * unneeded) / len(y))


def at_capacity(y_true: Any, p_mastery: Any, fraction: float) -> dict[str, float]:
    """
    Precision and recall when advisors can reach only the ``fraction`` of the cohort
    with the highest risk (exactly round(fraction × n) students, at least one).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_mastery, dtype=float)
    n_flag = max(1, round(fraction * len(y)))
    order = np.argsort(p, kind="mergesort")[:n_flag]
    hits = int(np.sum(y[order] == 0))
    n_at_risk = int(np.sum(y == 0))
    return {
        "n_flagged": n_flag,
        "precision": hits / n_flag,
        "recall": hits / n_at_risk if n_at_risk else 0.0,
    }


def capacity_key(fraction: float) -> str:
    """Metric-name suffix for a capacity: 0.1 → ``"10"`` (as in ``precision_at_10``)."""
    return f"{round(fraction * 100):g}"


def capacity_metrics(y_true: Any, p_mastery: Any, fractions: Any) -> dict[str, float]:
    """``precision_at_<k>`` and ``recall_at_<k>`` for each capacity fraction."""
    out: dict[str, float] = {}
    for f in fractions:
        r = at_capacity(y_true, p_mastery, f)
        out[f"precision_at_{capacity_key(f)}"] = r["precision"]
        out[f"recall_at_{capacity_key(f)}"] = r["recall"]
    return out


# ── Decision curves ───────────────────────────────────────────────────────────


DECISION_CURVE_THRESHOLDS = np.round(np.arange(0.02, 0.81, 0.02), 2)


def net_benefit(y_true: Any, p_mastery: Any, risk_thresholds: Any) -> np.ndarray:
    """
    Net benefit of flagging students whose P(at risk) ≥ pt, for each pt:
    TP/n − FP/n × pt / (1 − pt). Choosing pt states how many unneeded outreaches
    one correctly flagged at-risk student is worth: (1 − pt) / pt.
    """
    y = np.asarray(y_true).astype(int)
    risk = 1.0 - np.asarray(p_mastery, dtype=float)
    pts = np.asarray(risk_thresholds, dtype=float)
    flagged = risk[None, :] >= pts[:, None]
    tp = np.sum(flagged & (y == 0), axis=1)
    fp = np.sum(flagged & (y == 1), axis=1)
    n = len(y)
    return tp / n - fp / n * pts / (1.0 - pts)


def net_benefit_flag_all(y_true: Any, risk_thresholds: Any) -> np.ndarray:
    """Net benefit of reaching out to every student."""
    prevalence = float(np.mean(np.asarray(y_true).astype(int) == 0))
    pts = np.asarray(risk_thresholds, dtype=float)
    return prevalence - (1.0 - prevalence) * pts / (1.0 - pts)
