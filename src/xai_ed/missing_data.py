"""
missing_data.py — what records missing not at random cost, and what recovers it.

The same students are simulated twice from the settings: with every record
(``missing_data="none"``) and with the enrolment survey, placement check and weekly
quizzes missing not at random (``"mnar"``; see ``xai_ed.missingness``). Each model is
trained four ways on the saved split and scored on the same test students:

==============  ===============================================================
complete        no missing records: what the model could do if nothing were
                missing (not available in practice; the reference)
indicators      missing values filled with the training median and a 0/1
                was-missing column per feature (the pipeline's default)
impute          missing values filled with the training median only
drop            trained on the students with complete records only; at
                prediction time missing values are filled with the median
==============  ===============================================================

Each model keeps its own threshold (chosen on its own out-of-fold predictions), as it
would in use. Reported, overall and for the test students with a missing record: ROC-AUC,
at-risk recall and flag rate at the model's threshold, calibration, and the mean predicted
P(mastery) against the simulator's true P(mastery), whose difference is the bias a
missing record leaves. Strategies are compared with the pipeline's default by DeLong's
test, Holm-adjusted per model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, cast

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
from .missingness import MAY_BE_MISSING, QUIZ_FEATURE, simulate_records
from .settings import Settings

logger = logging.getLogger(__name__)

Strategy = Literal["complete", "indicators", "impute", "drop"]
STRATEGIES: tuple[Strategy, ...] = ("complete", "indicators", "impute", "drop")
REFERENCE: Strategy = "indicators"
STRATEGY_LABELS: dict[str, str] = {
    "complete": "No missing records (reference, not available in practice)",
    "indicators": "Median fill + was-missing flags (pipeline default)",
    "impute": "Median fill only",
    "drop": "Trained on complete records only",
}
GROUP_METRICS = ("at_risk_recall", "flag_rate")


def simulate_both(cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The settings' students with every record and with records missing not at random."""
    args = (cfg.n_students, cfg.data_seed, cfg.scenario, cfg.prediction_week)
    complete, _ = simulate_records(*args, missing_data="none")
    observed, _ = simulate_records(*args, missing_data="mnar")
    return complete.set_index(ID_COLUMN), observed.set_index(ID_COLUMN)


def fit_strategy(
    name: ModelName,
    strategy: Strategy,
    complete: pd.DataFrame,
    observed: pd.DataFrame,
    train_ids: list[str],
    cfg: Settings,
) -> Any:
    """A calibrated model trained the way ``strategy`` describes."""
    from .train_model import MissingStrategy, build_calibrated_model

    train = (complete if strategy == "complete" else observed).loc[train_ids]
    if strategy == "drop":
        train = train[train[FEATURE_COLUMNS].notna().all(axis=1)]
    fill: MissingStrategy = "impute" if strategy == "impute" else "indicators"
    model = build_calibrated_model(name, settings=cfg, missing=fill)
    return model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN].astype(int))


def _group(
    y: np.ndarray, p: np.ndarray, t: np.ndarray, threshold: float, cfg: Settings
) -> dict[str, Any]:
    m = binary_metrics(y, p, threshold)

    def bias(tt: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return {"bias": float(np.mean(pp - tt))}

    ci = bootstrap_intervals(t, p, bias, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)
    return {
        "n": len(y),
        "at_risk_rate": float(1 - y.mean()),
        "roc_auc": m["roc_auc"],
        **{k: m[k] for k in GROUP_METRICS},
        "mean_p_mastery": float(p.mean()),
        "mean_true_p_mastery": float(t.mean()),
        # mean predicted minus mean true P(mastery): + = the model is too optimistic
        "bias": float(np.mean(p - t)),
        "bias_ci": list(ci["bias"]),
        "mean_abs_error": float(np.mean(np.abs(p - t))),
    }


def _describe_missingness(complete: pd.DataFrame, observed: pd.DataFrame) -> dict[str, Any]:
    """Who goes missing, over every simulated student."""
    any_missing = observed[MAY_BE_MISSING].isna().any(axis=1)
    at_risk = complete[TARGET_COLUMN] == 0
    ses = pd.qcut(complete["ses_index"], 3, labels=["low", "middle", "high"])
    quiz_seen = observed[QUIZ_FEATURE].notna()
    quiz_gap = (observed[QUIZ_FEATURE] - complete[QUIZ_FEATURE])[quiz_seen]
    return {
        "n": len(observed),
        "share_missing": {f: float(observed[f].isna().mean()) for f in MAY_BE_MISSING},
        "any_missing": float(any_missing.mean()),
        "any_missing_by_ses": {
            str(k): float(v) for k, v in any_missing.groupby(ses, observed=True).mean().items()
        },
        "any_missing_by_first_gen": {
            str(k): float(v)
            for k, v in any_missing.groupby(complete["first_gen"].astype(int)).mean().items()
        },
        "at_risk_rate": {
            "missing": float(at_risk[any_missing].mean()),
            "complete": float(at_risk[~any_missing].mean()),
        },
        # observed quiz average (quizzes taken) minus the average over every quiz
        "quiz_average_inflation": {
            "all": float(quiz_gap.mean()),
            "at_risk": float(quiz_gap[at_risk[quiz_seen]].mean()),
        },
    }


def run_missing_data(
    cfg: Settings,
    train_ids: list[str],
    test_ids: list[str],
    trained: dict[str, Any],
) -> dict[str, Any]:
    """
    Every model of ``cfg.missing_models`` (default: those in ``trained``) trained four ways
    and scored on the same test students. A model the pipeline already trained on the
    same data (``complete`` when ``cfg.missing_data`` is "none", ``indicators`` when it
    is "mnar") is reused.
    """
    complete, observed = simulate_both(cfg)
    reused: Strategy = "complete" if cfg.missing_data == "none" else "indicators"
    names = cast(list[ModelName], list(cfg.missing_models or trained))
    y = complete.loc[test_ids, TARGET_COLUMN].to_numpy(int)
    t = complete.loc[test_ids, TRUE_P_COLUMN].to_numpy(float)
    X = {
        "complete": complete.loc[test_ids, FEATURE_COLUMNS],
        "observed": observed.loc[test_ids, FEATURE_COLUMNS],
    }
    missing = X["observed"].isna().any(axis=1).to_numpy()
    n_drop_train = int(observed.loc[train_ids, FEATURE_COLUMNS].notna().all(axis=1).sum())

    def auc_only(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return {"roc_auc": roc_auc(yy, pp)}

    models_out: dict[str, Any] = {}
    for name in names:
        p: dict[str, np.ndarray] = {}
        rows: dict[str, Any] = {}
        for strategy in STRATEGIES:
            if strategy == reused and name in trained:
                model = trained[name]
            else:
                model = fit_strategy(name, strategy, complete, observed, train_ids, cfg)
            Xs = X["complete" if strategy == "complete" else "observed"]
            p[strategy] = mastery_proba(model, Xs)
            threshold = decision_threshold(model)
            m = binary_metrics(y, p[strategy], threshold)
            ci = bootstrap_intervals(
                y,
                p[strategy],
                auc_only,
                n_boot=cfg.bootstrap_samples,
                level=cfg.ci_level,
                seed=cfg.random_state,
            )["roc_auc"]
            rows[strategy] = {
                "threshold": threshold,
                "roc_auc": m["roc_auc"],
                "roc_auc_ci": list(ci),
                **{k: m[k] for k in GROUP_METRICS},
                "ece": m["ece"],
                "mean_abs_error": float(np.mean(np.abs(p[strategy] - t))),
                "with_missing_record": _group(
                    y[missing], p[strategy][missing], t[missing], threshold, cfg
                ),
                "complete_record": _group(
                    y[~missing], p[strategy][~missing], t[~missing], threshold, cfg
                ),
            }
        others = [s for s in STRATEGIES if s != REFERENCE]
        tests = {s: delong_test(y, p[s], p[REFERENCE], cfg.ci_level) for s in others}
        for s, p_holm in zip(others, holm([tests[s]["p_value"] for s in others]), strict=True):
            rows[s]["vs_indicators"] = {
                k: tests[s][k] for k in ("difference", "difference_lower", "difference_upper")
            } | {"p_value": tests[s]["p_value"], "p_holm": p_holm}
        models_out[name] = rows
        logger.info("missing_data_model", extra={"model": name})

    return {
        "description": "Each model trained four ways on the same split and scored on the same "
        "test students; records missing not at random (xai_ed.missingness).",
        "strategies": {s: STRATEGY_LABELS[s] for s in STRATEGIES},
        "reference": REFERENCE,
        "comparison": "DeLong's test against the pipeline default (indicators), "
        "Holm-adjusted per model",
        "pipeline_missing_data": cfg.missing_data,
        "prediction_week": cfg.prediction_week,
        "n_test": len(test_ids),
        "n_test_with_missing_record": int(missing.sum()),
        "n_train_complete_records": n_drop_train,
        "ci_level": cfg.ci_level,
        "missingness": _describe_missingness(complete, observed),
        "truth": {
            "roc_auc": roc_auc(y, t),
            "roc_auc_with_missing_record": roc_auc(y[missing], t[missing]),
        },
        "models": models_out,
    }


def plot_missing_data(result: dict[str, Any], path: Path) -> Path:
    """Per model and strategy: ROC-AUC, and recall and bias for students with a gap."""
    import matplotlib.pyplot as plt

    names = list(result["models"])
    strategies = list(result["strategies"])
    colors = {
        "complete": "#9e9e9e",
        "indicators": "#1565c0",
        "impute": "#ef6c00",
        "drop": "#c62828",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    ys = np.arange(len(names))
    offsets = np.linspace(-0.27, 0.27, len(strategies))
    panels = [
        ("roc_auc", "Test ROC-AUC (all students)", None),
        ("at_risk_recall", "At-risk recall, students with a missing record", "with_missing_record"),
        ("bias", "Mean P(mastery) − true, students with a missing record", "with_missing_record"),
    ]
    for ax, (key, title, group) in zip(axes, panels, strict=True):
        for offset, s in zip(offsets, strategies, strict=True):
            rows = [result["models"][n][s] for n in names]
            vals = np.array([(r[group] if group else r)[key] for r in rows])
            if key == "roc_auc":
                lo = np.array([r["roc_auc_ci"][0] for r in rows])
                hi = np.array([r["roc_auc_ci"][1] for r in rows])
                xerr = [vals - lo, hi - vals]
            elif key == "bias":
                lo = np.array([r[group]["bias_ci"][0] for r in rows])
                hi = np.array([r[group]["bias_ci"][1] for r in rows])
                xerr = [vals - lo, hi - vals]
            else:
                xerr = None
            ax.errorbar(
                vals,
                ys + offset,
                xerr=xerr,
                fmt="o",
                ms=4,
                capsize=2,
                color=colors.get(s),
                label=s,
            )
        if key == "bias":
            ax.axvline(0, color="#555", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(ys, [MODEL_LABELS.get(n, n) for n in names], fontsize=8)
    axes[0].invert_yaxis()
    # below the panels, so it covers no model's row
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(strategies), fontsize=8)
    fig.suptitle("When records are missing not at random", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
