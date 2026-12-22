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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.model_selection import RepeatedStratifiedKFold

from .decision import decision_threshold, mastery_proba, predict_on_track
from .inference import corrected_resampled_test, delong_test, mcnemar_at_flag_rate
from .policy import capacity_metrics, expected_cost

# ── Metric primitives ─────────────────────────────────────────────────────────
# Plain NumPy, so the bootstrap can recompute every metric thousands of times in
# well under a second. tests/test_inference.py checks each against scikit-learn.

ECE_BINS = 10


def roc_auc(y_true, score) -> float:
    """ROC-AUC (Mann–Whitney U with average ranks for ties); NaN if one class is absent."""
    y = np.asarray(y_true).astype(bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(score, dtype=float))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, score) -> float:
    """
    Average precision, as ``sklearn.metrics.average_precision_score``: the sum over
    distinct score thresholds of (recall gained) × precision; NaN without positives.
    """
    y = np.asarray(y_true).astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    last_of_tie = np.r_[np.diff(s_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[last_of_tie]
    fps = np.cumsum(~y_sorted)[last_of_tie]
    precision = tps / (tps + fps)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _bins(proba: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal-width bin index per prediction, and the count in each bin."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1], right=True), 0, n_bins - 1)
    return idx, np.bincount(idx, minlength=n_bins)


def expected_calibration_error(y_true, proba, n_bins: int = ECE_BINS) -> float:
    """
    Expected calibration error with equal-width bins: the sample-weighted mean gap
    between predicted probability and observed frequency.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    idx, _ = _bins(p, n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    return float(np.abs(sum_p - sum_y).sum() / len(p))


def brier_decomposition(y_true, proba, n_bins: int = ECE_BINS) -> dict[str, float]:
    """
    Murphy's decomposition of the Brier score over equal-width bins:
    Brier ≈ reliability − resolution + uncertainty.

    *Reliability* (lower is better) is miscalibration; *resolution* (higher is
    better) is how far the bins' outcome rates spread from the base rate, i.e. how
    much the model separates students; *uncertainty* is the base rate's own
    variance, the Brier score of always predicting it. The identity is exact only
    when predictions are constant within each bin.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    n = len(p)
    idx, counts = _bins(p, n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    used = counts > 0
    base_rate = y.mean()
    reliability = np.sum((sum_p[used] - sum_y[used]) ** 2 / counts[used]) / n
    resolution = np.sum(counts[used] * (sum_y[used] / counts[used] - base_rate) ** 2) / n
    return {
        "brier_reliability": float(reliability),
        "brier_resolution": float(resolution),
        "brier_uncertainty": float(base_rate * (1.0 - base_rate)),
    }


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def binary_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """
    Every test metric for calibrated P(mastery) ``proba`` and decision ``threshold``
    (flag at risk when ``proba < threshold``).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    on_track_pred = p >= threshold
    on_track = y == 1
    tp = int(np.sum(on_track_pred & on_track))
    fp = int(np.sum(on_track_pred & ~on_track))  # an at-risk student left unflagged
    fn = int(np.sum(~on_track_pred & on_track))  # an on-track student flagged
    tn = int(np.sum(~on_track_pred & ~on_track))  # an at-risk student flagged
    n = len(y)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        # Mastery (on-track) class, kept for continuity with earlier reports
        "accuracy": _ratio(tp + tn, n),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": roc_auc(y, p),
        "brier_score": float(np.mean((p - y) ** 2)),
        "mcc": float((tp * tn - fp * fn) / mcc_den) if mcc_den else 0.0,
        "mastery_rate_test": _ratio(int(on_track.sum()), n),
        # At-risk class: the students the system exists to find
        "at_risk_recall": _ratio(tn, tn + fp),
        "at_risk_precision": _ratio(tn, tn + fn),
        "at_risk_f1": _ratio(2 * tn, 2 * tn + fp + fn),
        "at_risk_pr_auc": average_precision(1 - y, 1.0 - p),
        "at_risk_rate_test": _ratio(int((~on_track).sum()), n),
        "flag_rate": _ratio(tn + fn, n),
        # Calibration and the decision rule
        "ece": expected_calibration_error(y, p),
        "mean_predicted_mastery": float(p.mean()),
        "threshold": float(threshold),
    }


def _metrics_from_predictions(y_true, proba, pred, threshold: float) -> dict:
    """Kept for callers that already hold hard predictions; ``pred`` must match ``threshold``."""
    return binary_metrics(y_true, proba, threshold)


def evaluate_binary(model, X_test, y_test) -> dict:
    """Full suite of binary classification metrics, using the model's own threshold."""
    proba = mastery_proba(model, X_test)
    return {
        **binary_metrics(y_test, proba, decision_threshold(model)),
        **brier_decomposition(y_test, proba),
    }


def holdout_metrics(
    y_true,
    proba,
    threshold: float,
    *,
    cost_missed: float,
    cost_outreach: float,
    capacities: Sequence[float],
) -> dict[str, float]:
    """
    Everything reported for one model on the test set: the binary metrics, the
    Brier decomposition, precision/recall at each advisor capacity, and the expected
    cost per student. One function, so point estimates and bootstrap intervals are
    computed the same way.
    """
    return {
        **binary_metrics(y_true, proba, threshold),
        **brier_decomposition(y_true, proba),
        **capacity_metrics(y_true, proba, capacities),
        "expected_cost": expected_cost(y_true, proba, threshold, cost_missed, cost_outreach),
    }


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
    n_repeats: int = 1,
    level: float = 0.95,
    workers: int = 1,
) -> dict:
    """
    Stratified k-fold cross-validation, repeated ``n_repeats`` times with new folds, for
    key metrics.

    ``model_factory`` is a zero-argument callable returning a fresh unfitted model.
    Calibrated models choose their threshold inside each training fold, so the
    validation fold never influences it. ``workers`` folds run at once, in processes.

    Returns a dict mapping metric name -> {mean, std, ci, folds}; ``ci`` allows for the
    folds sharing training students (``inference.corrected_resampled_test``).
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    X_df = X if hasattr(X, "iloc") else None
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)

    def one_fold(train_idx, val_idx) -> dict[str, float]:
        if X_df is not None:
            X_tr, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
        else:
            X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
        model = model_factory()
        model.fit(X_tr, y_arr[train_idx])
        proba = mastery_proba(model, X_val)
        pred = predict_on_track(model, X_val, proba=proba)
        m = _metrics_from_predictions(y_arr[val_idx], proba, pred, decision_threshold(model))
        return {key: float(m[key]) for key in CV_METRICS}

    folds = Parallel(n_jobs=workers)(delayed(one_fold)(tr, va) for tr, va in cv.split(X_arr, y_arr))
    out = {}
    for metric in CV_METRICS:
        vals = [f[metric] for f in folds]
        t = corrected_resampled_test(vals, 1.0 / (n_splits - 1), level)
        out[metric] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "ci": [t["lower"], t["upper"]],
            "folds": vals,
        }
    return out


def compare_models_mcnemar(
    model_a,
    model_b,
    X_test,
    y_test,
    flag_rate: float | None = None,
    alpha: float = 0.05,
) -> dict:
    """
    Exact McNemar test with both models flagging the same share of students.

    Each model flags its ``flag_rate`` highest-risk students (default: the share of
    truly at-risk students in ``y_test``). Matching the operating point means the
    test compares the models' rankings, not their thresholds: at their own
    thresholds a model that flags more students would differ for that reason alone.

    Returns n01 (A wrong, B right), n10 (A right, B wrong), flag_rate, n_flagged,
    p_value and significant (p < alpha, uncorrected for multiple comparisons).
    """
    y = np.asarray(y_test).astype(int)
    rate = float(np.mean(y == 0)) if flag_rate is None else float(flag_rate)
    result = mcnemar_at_flag_rate(
        y, mastery_proba(model_a, X_test), mastery_proba(model_b, X_test), rate
    )
    return {**result, "significant": result["p_value"] < alpha}


def compare_models(
    model_a, model_b, X_test, y_test, flag_rate: float | None = None, level: float = 0.95
) -> dict:
    """
    Two models on the same students: DeLong's test for the difference in ROC-AUC
    (ranking quality over all thresholds) and the matched-flag-rate McNemar test
    (who gets flagged at one operating point).
    """
    y = np.asarray(y_test).astype(int)
    return {
        "auc": delong_test(
            y, mastery_proba(model_a, X_test), mastery_proba(model_b, X_test), level=level
        ),
        "mcnemar": compare_models_mcnemar(model_a, model_b, X_test, y, flag_rate, 1.0 - level),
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
