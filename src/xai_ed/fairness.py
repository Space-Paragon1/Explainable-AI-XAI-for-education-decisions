"""
fairness.py — Group-level fairness analysis for XAI-ED.

Computes standard algorithmic fairness metrics across demographic subgroups:
  - Equal Opportunity (True Positive Rate parity)
  - Demographic Parity (Positive Prediction Rate parity)
  - Predictive Parity (Precision parity)
  - Disparate Impact Ratio (80% rule)

Supports both categorical and continuous group columns.
Continuous columns (e.g. ses_index) are auto-binned into terciles
(Low / Medium / High) before analysis.

Usage:
    from xai_ed.fairness import compute_fairness_metrics
    results = compute_fairness_metrics(model, X_test, y_test, demo_df, group_col="gender")
    results = compute_fairness_metrics(model, X_test, y_test, demo_df, group_col="ses_index")

``group_fairness`` does the same from predictions already made. With ``n_boot`` > 0 every
number comes with a percentile bootstrap interval: students are resampled within their
group, so each group keeps its size. A gap between the best and the worst group can never
be negative, so its interval leans upward and does not reach zero even when the groups are
treated alike (with several nearly equal groups it can lie above the estimate); read it
against the tolerance, not against zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .decision import mastery_proba, predict_on_track
from .settings import FairnessTolerances

# Columns that should be treated as continuous and binned into terciles
CONTINUOUS_DEMOGRAPHIC_COLS = {"ses_index"}


def _bin_continuous(series: pd.Series) -> pd.Series:
    """Bin a 0-1 continuous column into Low / Medium / High terciles."""
    try:
        return pd.qcut(series, q=3, labels=["Low", "Medium", "High"])
    except ValueError:
        # Fallback for ties / degenerate distributions
        return pd.cut(series, bins=3, labels=["Low", "Medium", "High"])


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute per-group binary classification metrics for a single group subset."""
    n = len(y_true)
    if n == 0:
        return {}

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    tpr = tp / max(tp + fn, 1)  # Equal Opportunity / Recall
    fpr = fp / max(fp + tn, 1)  # False Positive Rate
    precision = tp / max(tp + fp, 1)  # Predictive Parity
    positive_rate = (tp + fp) / n  # Demographic Parity
    accuracy = (tp + tn) / n

    return {
        "n": n,
        "accuracy": round(accuracy, 4),
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "precision": round(precision, 4),
        "positive_rate": round(positive_rate, 4),
    }


def _rates(counts: np.ndarray) -> dict[str, np.ndarray]:
    """The rates of ``_group_metrics`` from an array of (tp, fp, fn, tn) counts."""
    tp, fp, fn, tn = np.moveaxis(counts.astype(float), -1, 0)
    return {
        "accuracy": (tp + tn) / counts.sum(axis=-1),
        "tpr": tp / np.maximum(tp + fn, 1),
        "fpr": fp / np.maximum(fp + tn, 1),
        "precision": tp / np.maximum(tp + fp, 1),
        "positive_rate": (tp + fp) / counts.sum(axis=-1),
    }


def _bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    names: list[str],
    n_boot: int,
    level: float,
    seed: int,
) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]]]:
    """
    Percentile intervals for the gaps, and for every rate of every group. Resampling a
    group's students with replacement only changes how many fall in each cell of its
    confusion matrix, so the resamples are drawn as multinomial counts.
    """
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(names), 4))
    for j, g in enumerate(names):
        t, p = y_true[groups == g], y_pred[groups == g]
        cells = np.array([np.sum((p == a) & (t == b)) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))])
        draws[:, j] = rng.multinomial(len(t), cells / len(t), size=n_boot)
    rates = _rates(draws)
    tail = 100 * (1 - level) / 2

    def interval(values: np.ndarray) -> list[float]:
        return [round(float(v), 4) for v in np.percentile(values, [tail, 100 - tail])]

    positive, tpr = rates["positive_rate"], rates["tpr"]
    top = positive.max(axis=1)
    ratio = np.divide(positive.min(axis=1), top, out=np.ones(n_boot), where=top > 0)
    gaps = {
        "disparate_impact_ratio": interval(ratio),
        "equal_opportunity_gap": interval(np.ptp(tpr, axis=1)),
        "demographic_parity_gap": interval(np.ptp(positive, axis=1)),
    }
    per_group = {g: {k: interval(v[:, j]) for k, v in rates.items()} for j, g in enumerate(names)}
    return gaps, per_group


def compute_fairness_metrics(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    demographic_df: pd.DataFrame,
    group_col: str,
    tolerances: FairnessTolerances | None = None,
    n_boot: int = 0,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """
    Compute group-level fairness metrics for one demographic axis.

    Parameters
    ----------
    model           : fitted sklearn Pipeline
    X_test          : feature matrix (same index as demographic_df)
    y_test          : true labels (same index as demographic_df)
    demographic_df  : DataFrame with demographic columns, aligned with X_test
    tolerances      : pass/fail thresholds (default: ``FairnessTolerances()``,
                      configurable through ``Settings.fairness``)
    group_col       : column in demographic_df to group by.
                      If group_col is in CONTINUOUS_DEMOGRAPHIC_COLS it is
                      auto-binned into Low / Medium / High terciles.
    n_boot, level, seed : bootstrap resamples (0: no intervals), confidence level, seed

    Returns
    -------
    dict with:
        group_col, groups, group_metrics,
        disparate_impact_ratio, equal_opportunity_gap, demographic_parity_gap,
        fairness_flags, is_binned
        and with n_boot > 0: confidence_intervals, group_intervals
    """
    proba = mastery_proba(model, X_test)
    y_pred = predict_on_track(model, X_test, proba=proba)  # the model's own threshold
    return group_fairness(
        np.array(y_test),
        y_pred,
        demographic_df[group_col],
        group_col,
        continuous=group_col in CONTINUOUS_DEMOGRAPHIC_COLS,
        tolerances=tolerances,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )


def group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups_by: pd.Series,
    group_col: str,
    *,
    continuous: bool = False,
    tolerances: FairnessTolerances | None = None,
    n_boot: int = 0,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """
    ``compute_fairness_metrics`` from predictions already made: ``y_pred`` is 1 for on
    track and 0 for flagged, and ``groups_by`` gives each student's group, or a number to
    cut into thirds when ``continuous``.
    """
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tol = tolerances if tolerances is not None else FairnessTolerances()

    # ── Handle continuous columns ────────────────────────────────────────────
    groups = (_bin_continuous(groups_by) if continuous else groups_by).to_numpy().astype(str)

    unique_groups = sorted(np.unique(groups))

    group_results: dict[str, dict] = {}
    for g in unique_groups:
        mask = groups == g
        gm = _group_metrics(y_true[mask], y_pred[mask])
        group_results[str(g)] = gm

    # ── Aggregate summary statistics ─────────────────────────────────────────
    tpr_values = [v["tpr"] for v in group_results.values() if "tpr" in v]
    positive_rates = [v["positive_rate"] for v in group_results.values() if "positive_rate" in v]

    equal_opportunity_gap = float(max(tpr_values) - min(tpr_values)) if tpr_values else 0.0
    demographic_parity_gap = (
        float(max(positive_rates) - min(positive_rates)) if positive_rates else 0.0
    )

    if positive_rates and max(positive_rates) > 0:
        disparate_impact_ratio = float(min(positive_rates) / max(positive_rates))
    else:
        disparate_impact_ratio = 1.0

    out = {
        "group_col": group_col,
        "is_binned": continuous,
        "groups": list(map(str, unique_groups)),
        "group_metrics": group_results,
        "disparate_impact_ratio": round(disparate_impact_ratio, 4),
        "equal_opportunity_gap": round(equal_opportunity_gap, 4),
        "demographic_parity_gap": round(demographic_parity_gap, 4),
        "tolerances": tol.model_dump(),
        "fairness_flags": {
            "disparate_impact_ok": disparate_impact_ratio >= tol.disparate_impact_min,
            "equal_opportunity_ok": equal_opportunity_gap <= tol.equal_opportunity_max_gap,
            "demographic_parity_ok": demographic_parity_gap <= tol.demographic_parity_max_gap,
        },
    }
    if n_boot > 0:
        out["ci_level"] = level
        out["confidence_intervals"], out["group_intervals"] = _bootstrap(
            y_true, y_pred, groups, list(map(str, unique_groups)), n_boot, level, seed
        )
    return out


# Each gap, the flag that says whether its estimate passes, and the setting with its limit
RULES = {
    "disparate_impact_ratio": ("disparate_impact_ok", "disparate_impact_min"),
    "equal_opportunity_gap": ("equal_opportunity_ok", "equal_opportunity_max_gap"),
    "demographic_parity_gap": ("demographic_parity_ok", "demographic_parity_max_gap"),
}


def undecided(result: dict) -> list[str]:
    """
    The pass rules a result can neither pass nor fail with confidence: those whose
    interval holds the tolerance itself, or lies on the other side of it from the
    estimate (chance widens a gap, so an interval can sit above it). Empty without intervals.
    """
    ci, tol = result.get("confidence_intervals"), result.get("tolerances")
    if not ci or not tol:
        return []
    return [
        gap
        for gap, (_, limit) in RULES.items()
        if min(ci[gap][0], result[gap]) <= tol[limit] <= max(ci[gap][1], result[gap])
    ]


def verdict(result: dict) -> str:
    """
    All three rules together: "fail" when one is clearly broken, "pass" when all are clearly
    kept, otherwise "undecided". Without intervals the estimates decide.
    """
    open_rules = undecided(result)
    if any(not result["fairness_flags"][RULES[g][0]] for g in RULES if g not in open_rules):
        return "fail"
    return "undecided" if open_rules else "pass"
