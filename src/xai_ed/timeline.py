"""
timeline.py — How early can we predict?

An early-warning system is only as useful as it is early. For each week of the
measurement window the models are refitted on what had been recorded by the end of that
week (``xai_ed.weekly``): the same students, the same split, the same decision policy,
the threshold chosen again on that week's out-of-fold training predictions. Each is
scored on the test students:

* ROC-AUC with a bootstrap interval, at-risk PR-AUC, and at the week's own threshold the
  at-risk recall and the share of students flagged;
* the difference from the same model at the end of the window (week 6), by DeLong's test
  on the same students, Holm-adjusted across each model's earlier weeks.

The true P(mastery) knows the whole window, so its ROC-AUC is the ceiling for every week.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from .config import (
    FEATURE_COLUMNS,
    ID_COLUMN,
    MODEL_LABELS,
    TARGET_COLUMN,
    TRUE_P_COLUMN,
    ModelName,
)
from .decision import decision_threshold, mastery_proba
from .evaluate import binary_metrics, roc_auc
from .inference import bootstrap_intervals, delong_test, holm
from .settings import Settings
from .weekly import WINDOW_WEEKS, features_at_week

logger = logging.getLogger(__name__)

WEEK_METRICS = ("roc_auc", "at_risk_pr_auc", "at_risk_recall", "flag_rate")


def load_weekly(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={ID_COLUMN: str})


def weekly_matches(df: pd.DataFrame, weekly: pd.DataFrame, week: int) -> bool:
    """True when ``weekly`` adds up to the features of ``df`` at ``week`` (gaps included)."""
    if not set(df[ID_COLUMN]) <= set(weekly[ID_COLUMN]):
        return False
    rebuilt = features_at_week(df, weekly, week)[FEATURE_COLUMNS]
    return bool(
        np.allclose(rebuilt.to_numpy(float), df[FEATURE_COLUMNS].to_numpy(float), equal_nan=True)
    )


def run_timeline(
    cfg: Settings,
    df: pd.DataFrame,
    weekly: pd.DataFrame,
    train_ids: list[str],
    test_ids: list[str],
    trained: dict[str, Any],
) -> dict[str, Any]:
    """
    Fit and score every model of ``cfg.timeline_models`` (default: those in ``trained``)
    at every week. A model already trained at ``cfg.prediction_week`` is reused there.
    """
    from .train_model import build_calibrated_model

    names = cast(list[ModelName], list(cfg.timeline_models or trained))
    y_test = df.loc[test_ids, TARGET_COLUMN].to_numpy(int)
    weeks = list(range(1, WINDOW_WEEKS + 1))
    p: dict[str, dict[int, np.ndarray]] = {n: {} for n in names}
    thresholds: dict[str, dict[int, float]] = {n: {} for n in names}

    for week in weeks:
        at_week = features_at_week(df, weekly, week)
        X_train = at_week.loc[train_ids, FEATURE_COLUMNS]
        y_train = at_week.loc[train_ids, TARGET_COLUMN].astype(int)
        X_test = at_week.loc[test_ids, FEATURE_COLUMNS]
        for name in names:
            if week == cfg.prediction_week and name in trained:
                model = trained[name]
            else:
                model = build_calibrated_model(name, settings=cfg).fit(X_train, y_train)
            p[name][week] = mastery_proba(model, X_test)
            thresholds[name][week] = decision_threshold(model)
        logger.info("timeline_week", extra={"week": week, "models": names})

    def auc_only(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return {"roc_auc": roc_auc(yy, pp)}

    models_out: dict[str, Any] = {}
    for name in names:
        rows = []
        for week in weeks:
            m = binary_metrics(y_test, p[name][week], thresholds[name][week])
            ci = bootstrap_intervals(
                y_test,
                p[name][week],
                auc_only,
                n_boot=cfg.bootstrap_samples,
                level=cfg.ci_level,
                seed=cfg.random_state,
            )["roc_auc"]
            row: dict[str, Any] = {
                "week": week,
                "threshold": thresholds[name][week],
                **{k: m[k] for k in WEEK_METRICS},
                "roc_auc_ci": list(ci),
            }
            if week < WINDOW_WEEKS:
                d = delong_test(y_test, p[name][week], p[name][WINDOW_WEEKS], cfg.ci_level)
                row["vs_window"] = {
                    k: d[k] for k in ("difference", "difference_lower", "difference_upper")
                } | {"p_value": d["p_value"]}
            rows.append(row)
        adjusted = holm([r["vs_window"]["p_value"] for r in rows[:-1]])
        for row, p_holm in zip(rows[:-1], adjusted, strict=True):
            row["vs_window"]["p_holm"] = p_holm
        models_out[name] = {
            "weeks": rows,
            # the first week from which no week is significantly worse than the window's end
            # (no significant loss is not the same as no loss: see the intervals)
            "no_significant_loss_from": _no_significant_loss_from(rows),
        }

    out: dict[str, Any] = {
        "description": "Each model refitted on the features recorded by the end of each week "
        "of the measurement window and scored on the same test students.",
        "weeks": weeks,
        "window_weeks": WINDOW_WEEKS,
        "prediction_week": cfg.prediction_week,
        "n_test": len(test_ids),
        "ci_level": cfg.ci_level,
        "comparison": "DeLong's test against the same model at the end of the window, "
        "Holm-adjusted across its earlier weeks",
        "models": models_out,
    }
    if TRUE_P_COLUMN in df:
        out["truth"] = {"roc_auc": roc_auc(y_test, df.loc[test_ids, TRUE_P_COLUMN].to_numpy())}
    return out


def _no_significant_loss_from(rows: list[dict[str, Any]], alpha: float = 0.05) -> int:
    """First week such that it and every later week are not significantly below week 6."""
    first = WINDOW_WEEKS
    for row in reversed(rows[:-1]):
        if row["vs_window"]["p_holm"] < alpha and row["vs_window"]["difference"] < 0:
            break
        first = row["week"]
    return first


def plot_timeline(timeline: dict[str, Any], path: Path) -> Path:
    """ROC-AUC by prediction week with intervals, one line per model, the truth as ceiling."""
    import matplotlib.pyplot as plt

    weeks = np.array(timeline["weeks"], dtype=float)
    names = list(timeline["models"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    offsets = np.linspace(-0.12, 0.12, max(len(names), 1))
    for offset, name in zip(offsets, names, strict=True):
        rows = timeline["models"][name]["weeks"]
        auc = np.array([r["roc_auc"] for r in rows])
        lo = np.array([r["roc_auc_ci"][0] for r in rows])
        hi = np.array([r["roc_auc_ci"][1] for r in rows])
        ax.errorbar(
            weeks + offset,
            auc,
            yerr=[auc - lo, hi - auc],
            marker="o",
            ms=4,
            capsize=2,
            lw=1.5,
            label=MODEL_LABELS.get(name, name),
        )
    if "truth" in timeline:
        ax.axhline(timeline["truth"]["roc_auc"], color="black", ls="--", lw=1)
        ax.annotate(
            "true P(mastery), whole window",
            (weeks[0] - 0.2, timeline["truth"]["roc_auc"]),
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xticks(weeks)
    ax.set_xlabel(f"Prediction week (features recorded by the end of week k of {len(weeks)})")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("How early can we predict?")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
