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


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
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


def compute_fairness_metrics(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    demographic_df: pd.DataFrame,
    group_col: str,
    tolerances: FairnessTolerances | None = None,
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

    Returns
    -------
    dict with:
        group_col, groups, group_metrics,
        disparate_impact_ratio, equal_opportunity_gap, demographic_parity_gap,
        fairness_flags, is_binned
    """
    proba = mastery_proba(model, X_test)
    y_pred = predict_on_track(model, X_test, proba=proba)  # the model's own threshold
    y_true = np.array(y_test)

    tol = tolerances if tolerances is not None else FairnessTolerances()

    # ── Handle continuous columns ────────────────────────────────────────────
    is_binned = group_col in CONTINUOUS_DEMOGRAPHIC_COLS
    if is_binned:
        groups_series = _bin_continuous(demographic_df[group_col])
        groups = groups_series.values.astype(str)
    else:
        groups = demographic_df[group_col].values.astype(str)

    unique_groups = sorted(np.unique(groups))

    group_results: dict[str, dict] = {}
    for g in unique_groups:
        mask = groups == g
        gm = _group_metrics(y_true[mask], y_pred[mask], proba[mask])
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

    return {
        "group_col": group_col,
        "is_binned": is_binned,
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
