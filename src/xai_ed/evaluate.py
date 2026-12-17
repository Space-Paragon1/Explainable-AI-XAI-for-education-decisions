"""
evaluate.py — Evaluation metrics.

The target is ``mastery`` (1 = on track), but an early-warning system exists to
find students who need support, so the metrics that matter most are reported for
the **at-risk** class explicitly (``at_risk_*``): of the students who truly needed
help, how many were flagged (recall), and how many flags were right (precision).

Hard predictions use the model's own decision threshold (see ``xai_ed/decision.py``),
not a fixed 0.5.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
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
from sklearn.model_selection import StratifiedKFold

from .decision import decision_threshold, mastery_proba, predict_on_track


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """
    Expected calibration error with equal-width bins: the sample-weighted mean gap
    between predicted probability and observed frequency.
    """
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, bins[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(proba[mask].mean() - y_true[mask].mean())
    return float(ece)


def _metrics_from_predictions(y_true, proba, pred, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    at_risk_true = 1 - y_true
    at_risk_pred = 1 - pred
    return {
        # Mastery (on-track) class, kept for continuity with earlier reports
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier_score": float(brier_score_loss(y_true, proba)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "mastery_rate_test": float(np.mean(y_true)),
        # At-risk class: the students the system exists to find
        "at_risk_recall": float(recall_score(at_risk_true, at_risk_pred, zero_division=0)),
        "at_risk_precision": float(precision_score(at_risk_true, at_risk_pred, zero_division=0)),
        "at_risk_f1": float(f1_score(at_risk_true, at_risk_pred, zero_division=0)),
        "at_risk_pr_auc": float(average_precision_score(at_risk_true, 1.0 - proba)),
        "at_risk_rate_test": float(np.mean(at_risk_true)),
        "flag_rate": float(np.mean(at_risk_pred)),
        # Calibration and the decision rule
        "ece": expected_calibration_error(y_true, proba),
        "mean_predicted_mastery": float(np.mean(proba)),
        "threshold": float(threshold),
    }


def evaluate_binary(model, X_test, y_test) -> dict:
    """Full suite of binary classification metrics, using the model's own threshold."""
    proba = mastery_proba(model, X_test)
    pred = predict_on_track(model, X_test, proba=proba)
    return _metrics_from_predictions(y_test, proba, pred, decision_threshold(model))


CV_METRICS = [
    "accuracy",
    "f1",
    "roc_auc",
    "mcc",
    "brier_score",
    "at_risk_recall",
    "at_risk_precision",
    "at_risk_pr_auc",
    "ece",
]


def cross_validate_model(
    model_factory: Callable,
    X,
    y,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """
    Stratified k-fold cross-validation returning mean ± std for key metrics.

    ``model_factory`` is a zero-argument callable returning a fresh unfitted model.
    Calibrated models choose their threshold inside each training fold, so the
    validation fold never influences it.

    Returns a dict mapping metric name -> {mean, std, folds}.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics: dict[str, list[float]] = {m: [] for m in CV_METRICS}

    X_df = X if hasattr(X, "iloc") else None
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)

    for train_idx, val_idx in skf.split(X_arr, y_arr):
        if X_df is not None:
            X_tr, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
        else:
            X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
        y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

        model = model_factory()
        model.fit(X_tr, y_tr)

        proba = mastery_proba(model, X_val)
        pred = predict_on_track(model, X_val, proba=proba)
        m = _metrics_from_predictions(y_val, proba, pred, decision_threshold(model))
        for key in CV_METRICS:
            fold_metrics[key].append(m[key])

    return {
        metric: {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "folds": vals,
        }
        for metric, vals in fold_metrics.items()
    }


def compare_models_mcnemar(
    model_a,
    model_b,
    X_test,
    y_test,
) -> dict:
    """
    McNemar's test on the two models' hard predictions (each at its own threshold).

    Uses the continuity-corrected chi-squared approximation. It compares error
    *patterns* at the chosen operating points; it does not compare ranking quality
    (AUC), so two models with the same AUC can still differ here.

    Returns
    -------
    dict with: n01, n10, statistic, p_value, significant (alpha=0.05)
    """
    from scipy.stats import chi2

    pred_a = predict_on_track(model_a, X_test)
    pred_b = predict_on_track(model_b, X_test)
    y_arr = np.array(y_test)

    # n01: A wrong, B correct  |  n10: A correct, B wrong
    n01 = int(np.sum((pred_a != y_arr) & (pred_b == y_arr)))
    n10 = int(np.sum((pred_a == y_arr) & (pred_b != y_arr)))

    # Continuity-corrected statistic
    denom = n01 + n10
    if denom == 0:
        return {"n01": 0, "n10": 0, "statistic": 0.0, "p_value": 1.0, "significant": False}

    stat = (abs(n01 - n10) - 1) ** 2 / denom
    p_value = float(1 - chi2.cdf(stat, df=1))

    return {
        "n01": n01,
        "n10": n10,
        "statistic": round(float(stat), 4),
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
    }


def get_calibration_data(model, X_test, y_test, n_bins: int = 10) -> dict:
    """
    Compute calibration curve data for a reliability diagram.

    Returns fraction_of_positives and mean_predicted_value as lists
    (JSON-serialisable).
    """
    proba = mastery_proba(model, X_test)
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_test, proba, n_bins=n_bins, strategy="uniform"
    )
    return {
        "fraction_of_positives": fraction_of_positives.tolist(),
        "mean_predicted_value": mean_predicted_value.tolist(),
    }


def round_floats(obj: Any, sig: int = 10) -> Any:
    """
    Round every float in a nested structure to ``sig`` significant digits.

    Multithreaded numeric code (BLAS, OpenMP) can change the last bit of a result
    between runs. Rounding far below any reported precision keeps that noise out of
    the saved files. It cannot fix a real ordering difference, which is why Random
    Forests predict in tree order (``train_model.predict_in_tree_order``).
    """
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}") if np.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: round_floats(v, sig) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [round_floats(v, sig) for v in obj]
    if isinstance(obj, np.floating):
        return round_floats(float(obj), sig)
    return obj


def save_metrics(metrics: dict, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(round_floats(metrics), f, indent=2)
        f.write("\n")
