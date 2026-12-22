"""
tuning.py — Is tuning worth it? Nested cross-validation with Optuna.

Trying many hyperparameters and reporting the best cross-validated score overstates it: the
winner is partly the luckiest (Cawley & Talbot, 2010). Nested cross-validation keeps the
search and the scoring apart, on the training students only:

* the **outer** folds (stratified, repeated) score. Each held-out part is seen once, by
  models fitted without it;
* inside each outer training part, an **inner** stratified CV scores every candidate and
  Optuna's seeded TPE sampler picks the next one. The hand-set hyperparameters are scored
  on the same inner folds and win ties, so "tuned" means the best of them and the trials.

Both versions are then calibrated, given a threshold and scored on the outer part, so their
difference is what the search *delivered*; the difference in inner score is what it
*promised*. Folds share training students, so the intervals and tests use Nadeau & Bengio's
corrected variance (``inference.corrected_resampled_test``).

The pipeline's own models keep the hyperparameters in ``Settings``: ``search_on_all`` holds
what the same search finds on every training student, for whoever decides to adopt it.

Every fit uses one thread and the outer folds run in parallel processes, so the results do
not depend on the number of cores. Needs Optuna (``pip install 'xai-ed[tuning]'``).
"""

from __future__ import annotations

import logging
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from .config import FEATURE_COLUMNS, MODEL_LABELS, TARGET_COLUMN, TRUE_P_COLUMN, ModelName
from .decision import decision_threshold, mastery_proba
from .evaluate import binary_metrics, roc_auc
from .inference import corrected_resampled_test, holm
from .train_model import base_score, build_calibrated_model, build_model

if TYPE_CHECKING:
    from .settings import Settings

logger = logging.getLogger(__name__)

# What the search may change, per model. ``log``: sampled on a log scale; two integers: an
# integer. The scorecard stays small enough to add up by hand, however well a larger one does.
SEARCH_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "logreg": {"C": {"low": 1e-3, "high": 1e2, "log": True}},
    "rf": {
        "max_depth": {"low": 3, "high": 20},
        "min_samples_leaf": {"low": 1, "high": 50, "log": True},
        "max_features": {"low": 0.1, "high": 1.0},
    },
    "xgb": {
        "n_estimators": {"low": 50, "high": 600, "log": True},
        "learning_rate": {"low": 0.01, "high": 0.3, "log": True},
        "max_depth": {"low": 1, "high": 8},
        "min_child_weight": {"low": 0.5, "high": 32.0, "log": True},
        "subsample": {"low": 0.5, "high": 1.0},
        "colsample_bytree": {"low": 0.4, "high": 1.0},
        "reg_lambda": {"low": 1e-2, "high": 1e2, "log": True},
    },
    "lgbm": {
        "n_estimators": {"low": 50, "high": 600, "log": True},
        "learning_rate": {"low": 0.01, "high": 0.3, "log": True},
        "num_leaves": {"low": 2, "high": 64, "log": True},
        "min_child_samples": {"low": 5, "high": 100, "log": True},
        "subsample": {"low": 0.5, "high": 1.0},
        "colsample_bytree": {"low": 0.4, "high": 1.0},
        "reg_lambda": {"low": 1e-2, "high": 1e2, "log": True},
    },
    "ebm": {
        "learning_rate": {"low": 0.01, "high": 0.1, "log": True},
        "max_leaves": {"low": 2, "high": 4},
        "min_samples_leaf": {"low": 2, "high": 50, "log": True},
        "interactions": {"low": 0, "high": 10},
    },
    "gam": {
        "n_knots": {"low": 4, "high": 12},
        "smoothing": {"low": 1e-4, "high": 1e-1, "log": True},
        "one_se_rule": {"choices": [True, False]},
    },
    "scorecard": {
        "n_bins": {"low": 3, "high": 5},
        "max_features": {"low": 4, "high": 8},
        "max_points": {"low": 3, "high": 10},
    },
}
# Set in every trial but not searched: LightGBM ignores ``subsample`` without it
FIXED: dict[str, dict[str, Any]] = {"lgbm": {"subsample_freq": 1}}

SUMMARY_METRICS = ("roc_auc", "brier_score", "at_risk_recall", "at_risk_precision")
KINDS = ("default", "tuned")


def optuna_available() -> bool:
    return find_spec("optuna") is not None


# ── Settings for one fit ──────────────────────────────────────────────────────


def single_threaded(cfg: Settings) -> Settings:
    """``cfg`` with every model fitted on one thread, for fits that run in parallel."""
    params = cfg.hyperparameters
    one = {
        name: getattr(params, name).model_copy(update={"n_jobs": 1})
        for name in type(params).model_fields
        if "n_jobs" in type(getattr(params, name)).model_fields
    }
    return cfg.model_copy(update={"hyperparameters": params.model_copy(update=one)})


def with_params(cfg: Settings, name: str, params: dict[str, Any]) -> Settings:
    """``cfg`` with ``params`` (validated) as the hyperparameters of model ``name``."""
    kind = type(getattr(cfg.hyperparameters, name))
    updated = cfg.hyperparameters.model_copy(update={name: kind(**params)})
    return cfg.model_copy(update={"hyperparameters": updated})


# ── The search ────────────────────────────────────────────────────────────────


def suggest(trial: Any, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, spec in space.items():
        if "choices" in spec:
            out[key] = trial.suggest_categorical(key, spec["choices"])
        elif isinstance(spec["low"], int):
            out[key] = trial.suggest_int(key, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            out[key] = trial.suggest_float(
                key, spec["low"], spec["high"], log=spec.get("log", False)
            )
    return out


def inner_score(
    name: ModelName,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    random_state: int,
) -> float:
    """
    Mean validation ROC-AUC over ``folds``. The model is not calibrated here: Platt scaling
    keeps the order of the students, so it cannot change the ROC-AUC.
    """
    scores = []
    for tr, va in folds:
        model = build_model(name, params=params, random_state=random_state)
        model.fit(X.iloc[tr], y[tr])
        scores.append(roc_auc(y[va], base_score(model, X.iloc[va])))
    return float(np.mean(scores))


def tune(
    name: ModelName, X: pd.DataFrame, y: np.ndarray, cfg: Settings, seed: int
) -> dict[str, Any]:
    """
    Search ``SEARCH_SPACES[name]`` with ``cfg.tuning_trials`` trials, each scored by a
    stratified ``cfg.inner_folds``-fold CV on ``(X, y)`` alone.

    Returns the full winning hyperparameters (``params``), their inner score, the hand-set
    ones' inner score on the same folds, and whether any trial beat them.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    skf = StratifiedKFold(n_splits=cfg.inner_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))
    default = cfg.hyperparameters.for_model(name)
    default_score = inner_score(name, default, X, y, folds, cfg.random_state)
    base = {**default, **FIXED.get(name, {})}

    def objective(trial: Any) -> float:
        params = {**base, **suggest(trial, SEARCH_SPACES[name])}
        return inner_score(name, params, X, y, folds, cfg.random_state)

    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=min(10, max(1, cfg.tuning_trials // 2))
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.tuning_trials)
    improved = bool(study.best_value > default_score)
    return {
        "params": {**base, **study.best_params} if improved else default,
        "inner_score": float(study.best_value) if improved else default_score,
        "default_inner_score": default_score,
        "improved": improved,
    }


def searched(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """The part of ``params`` the search may change (and what it fixes)."""
    keys = [*SEARCH_SPACES[name], *FIXED.get(name, {})]
    return {k: params[k] for k in keys}


# ── Nested cross-validation ───────────────────────────────────────────────────


def _outer_fold(
    name: ModelName,
    X: pd.DataFrame,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    cfg: Settings,
    seed: int,
) -> dict[str, Any]:
    """Tune on the outer training part; score hand-set and tuned on the held-out part."""
    X_tr, y_tr = X.iloc[tr], y[tr]
    search = tune(name, X_tr, y_tr, cfg, seed)
    out: dict[str, Any] = {
        "params": searched(name, search["params"]),
        **{k: search[k] for k in ("inner_score", "default_inner_score", "improved")},
    }
    default = cfg.hyperparameters.for_model(name)
    for kind, params in (("default", default), ("tuned", search["params"])):
        if kind == "tuned" and not search["improved"]:
            out["tuned"] = out["default"]
            continue
        model = build_calibrated_model(name, settings=with_params(cfg, name, params))
        model.fit(X_tr, y_tr)
        m = binary_metrics(y[va], mastery_proba(model, X.iloc[va]), decision_threshold(model))
        out[kind] = {k: m[k] for k in SUMMARY_METRICS}
    return out


def _search_on_all(
    name: ModelName, X: pd.DataFrame, y: np.ndarray, cfg: Settings
) -> dict[str, Any]:
    search = tune(name, X, y, cfg, cfg.random_state)
    return {**search, "params": searched(name, search["params"])}


def _summary(values: list[float], ratio: float, level: float) -> dict[str, Any]:
    t = corrected_resampled_test(values, ratio, level)
    return {
        "mean": t["mean"],
        "std": float(np.std(values)),
        "ci": [t["lower"], t["upper"]],
        "folds": values,
    }


def run_nested_cv(cfg: Settings, train_df: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    """
    Nested CV of ``cfg.nested_models`` (default: ``names``) on the training students, the
    same outer folds for every model, with one search per model and outer fold, plus one per
    model on all training students.
    """
    from joblib import Parallel, delayed

    models = cast(list[ModelName], list(cfg.nested_models or names))
    one = single_threaded(cfg)
    X, y = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy(int)
    k, r = cfg.nested_folds, cfg.nested_repeats
    outer = list(
        RepeatedStratifiedKFold(n_splits=k, n_repeats=r, random_state=cfg.random_state).split(X, y)
    )
    ratio = 1.0 / (k - 1)  # test students per training student in an outer fold

    # Slowest model first, so that no core is left with a long job at the end
    slow_first = sorted(models, key=lambda n: (n != "ebm", n != "gam", n != "rf"))
    jobs: list[tuple[ModelName, int | None]] = [
        (n, f) for n in slow_first for f in (*range(len(outer)), None)
    ]
    logger.info(
        "nested_cv_started",
        extra={"models": models, "outer_folds": len(outer), "trials": cfg.tuning_trials},
    )

    def run(name: ModelName, f: int | None) -> tuple[tuple[ModelName, int | None], dict[str, Any]]:
        if f is None:
            return (name, f), _search_on_all(name, X, y, one)
        tr, va = outer[f]
        return (name, f), _outer_fold(name, X, y, tr, va, one, cfg.random_state + 1 + f)

    by_job: dict[tuple[ModelName, int | None], dict[str, Any]] = {}
    pool = Parallel(n_jobs=cfg.workers, return_as="generator_unordered")
    for key, result in pool(delayed(run)(n, f) for n, f in jobs):
        by_job[key] = result
        if len(by_job) % max(1, len(jobs) // 10) == 0:
            logger.info("nested_cv_progress", extra={"done": len(by_job), "searches": len(jobs)})

    models_out: dict[str, Any] = {}
    for name in models:
        folds = [by_job[name, f] for f in range(len(outer))]
        gain = [f["tuned"]["roc_auc"] - f["default"]["roc_auc"] for f in folds]
        promised = [f["inner_score"] - f["default_inner_score"] for f in folds]
        models_out[name] = {
            **{
                kind: {
                    m: _summary([f[kind][m] for f in folds], ratio, cfg.ci_level)
                    for m in SUMMARY_METRICS
                }
                for kind in KINDS
            },
            # What tuning delivers on unseen students, and what the search said it would
            "gain": {**corrected_resampled_test(gain, ratio, cfg.ci_level), "folds": gain},
            "promised_gain": {"mean": float(np.mean(promised)), "folds": promised},
            "folds_improved_by_search": int(sum(f["improved"] for f in folds)),
            "chosen": [f["params"] for f in folds],
            "search_on_all": by_job[name, None],
        }
        logger.info(
            "nested_cv_model",
            extra={
                "model": name,
                "default": models_out[name]["default"]["roc_auc"]["mean"],
                "tuned": models_out[name]["tuned"]["roc_auc"]["mean"],
            },
        )
    adjusted = holm([models_out[n]["gain"]["p_value"] for n in models])
    for name, p_holm in zip(models, adjusted, strict=True):
        models_out[name]["gain"]["p_holm"] = p_holm

    out: dict[str, Any] = {
        "description": "Nested cross-validation on the training students: every outer fold "
        "tunes each model on its own training part and scores it, next to the hand-set "
        "hyperparameters, on the part held out.",
        "n_train": len(train_df),
        "outer_folds": k,
        "outer_repeats": r,
        "inner_folds": cfg.inner_folds,
        "trials": cfg.tuning_trials,
        "sampler": "Optuna TPE, one seed per outer fold",
        "objective": "inner cross-validated ROC-AUC",
        "ci_level": cfg.ci_level,
        "comparison": "corrected resampled t-test (Nadeau & Bengio, 2003) on paired outer "
        "folds, Holm-adjusted across models",
        "search_spaces": {n: SEARCH_SPACES[n] for n in models},
        "models": models_out,
        "pick_best": _pick_best(by_job, models, len(outer), ratio, cfg.ci_level),
    }
    if TRUE_P_COLUMN in train_df:
        p_true = train_df[TRUE_P_COLUMN].to_numpy(float)
        truth = [roc_auc(y[va], p_true[va]) for _, va in outer]
        out["truth"] = {"roc_auc": _summary(truth, ratio, cfg.ci_level)}
    return out


def _pick_best(
    by_job: dict[tuple[ModelName, int | None], dict[str, Any]],
    models: list[ModelName],
    n_folds: int,
    ratio: float,
    level: float,
) -> dict[str, Any]:
    """
    Choosing the model is a search too: in every outer fold, take the tuned model with the
    best inner score and see how it does on the held-out part.
    """
    picks, inner, outer = [], [], []
    for f in range(n_folds):
        best = max(models, key=lambda n: by_job[n, f]["inner_score"])
        picks.append(best)
        inner.append(by_job[best, f]["inner_score"])
        outer.append(by_job[best, f]["tuned"]["roc_auc"])
    return {
        "picked": {n: picks.count(n) for n in models if n in picks},
        "inner_score": float(np.mean(inner)),
        "roc_auc": _summary(outer, ratio, level),
    }


# ── Figure ────────────────────────────────────────────────────────────────────


def plot_nested_cv(result: dict[str, Any], path: Path) -> Path:
    """Left: ROC-AUC of hand-set and tuned models. Right: what tuning gained, promised
    and delivered, with intervals."""
    import matplotlib.pyplot as plt

    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    names = list(result["models"])
    rows = np.arange(len(names))[::-1]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 1.6 + 0.48 * len(names)), sharey=True, width_ratios=[1, 1]
    )

    default = [result["models"][n]["default"]["roc_auc"]["mean"] for n in names]
    tuned = [result["models"][n]["tuned"]["roc_auc"]["mean"] for n in names]
    left.hlines(rows, default, tuned, color="#c8c8c8", lw=2, zorder=1)
    # an open ring around a smaller diamond: both stay visible when tuning changed nothing
    left.scatter(
        default, rows, s=130, facecolor="white", edgecolor=blue, lw=2.2, label="hand-set", zorder=3
    )
    left.scatter(tuned, rows, s=38, color=orange, marker="D", label="tuned", zorder=4)
    if "truth" in result:
        truth = result["truth"]["roc_auc"]["mean"]
        left.axvline(truth, color=ink, ls="--", lw=1, label="true P(mastery)")
    left.set_yticks(rows, [MODEL_LABELS.get(n, n) for n in names])
    left.set_xlabel("ROC-AUC on held-out folds")

    gains = [result["models"][n]["gain"] for n in names]
    mean = np.array([g["mean"] for g in gains])
    err = [
        mean - np.array([g["lower"] for g in gains]),
        np.array([g["upper"] for g in gains]) - mean,
    ]
    right.axvline(0, color=muted, lw=1)
    right.errorbar(
        mean,
        rows,
        xerr=err,
        fmt="D",
        ms=8,
        color=orange,
        mec="white",
        ecolor=orange,
        elinewidth=2,
        capsize=0,
        label=f"delivered ({result['ci_level']:.0%} interval)",
        zorder=2,
    )
    promised = [result["models"][n]["promised_gain"]["mean"] for n in names]
    right.scatter(
        promised, rows, s=75, marker="|", color=ink, lw=2, label="promised by the search", zorder=3
    )
    right.set_xlabel("ROC-AUC gained by tuning")

    for ax in (left, right):
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncol=3,
            frameon=False,
            fontsize=8.5,
            handletextpad=0.4,
            columnspacing=1.2,
        )
    fig.suptitle("Is tuning worth it?", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
