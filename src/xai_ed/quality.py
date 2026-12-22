"""
quality.py — Are the explanations and the advice right? The quality stage.

Runs ``xai_ed.groundtruth`` on the pipeline's own models and test students, then repeats it
on freshly simulated courses → metrics/explanation_quality.json and
figures/explanation_quality.png.

For every model:

- its SHAP explanations against the simulator's true effects;
- LIME, SHAP and (for the tree ensembles) interventional SHAP on the same students, and how
  far SHAP and LIME agree with each other;
- the counterfactual advice given to flagged students, against what it truly does;
- the pairs of features it treats as interacting, against the one pair that does.

The confidence intervals of that first part resample the test students. They say nothing
about a different class having trained a different model, which matters more: so every model
is also fitted on ``quality_cohorts`` new courses, and the spread over those is reported
next to it. The comparison of the best glass box with the best black box uses the courses.

An overfitted model explains itself badly, whatever its kind. So the courses are run twice
when the nested stage has results: with the hand-set hyperparameters of the pipeline, and
with those its search chose on the pipeline's training students (never on these courses).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agreement import compare, mean_intervals, rank_agreement
from .config import ALL_MODELS, FEATURE_COLUMNS, GLASS_BOX_MODELS, MODEL_LABELS, ModelName
from .counterfactual import generate_counterfactuals
from .decision import decision_threshold
from .evaluate import roc_auc
from .explain import TREE_MODELS, ShapExplainer
from .groundtruth import (
    MIN_REAL_GAIN,
    NULL_FEATURES,
    Course,
    interaction_strengths,
    local_scores,
    make_course,
    recommendation_outcomes,
    score_explanations,
    score_interactions,
    score_recommendations,
    true_interaction_strength,
)
from .inference import corrected_resampled_test, holm
from .settings import Settings
from .train_model import CalibratedModel, build_calibrated_model
from .tuning import single_threaded, with_params

# Interactions are averaged over fewer students: 45 pairs × students × background
INTERACTION_STUDENTS = 200
INTERACTION_BACKGROUND = 100

# What the fresh courses report, and which of those the two finalists are compared on
COURSE_METRICS = (
    "rank_correlation",
    "top_k_precision",
    "right_direction",
    "wrong_reason",
    "same_for_everyone",
    "credit_to_null",
    "promised",
    "true_gain",
    "knock_on_gain",
    "best_gain",
    "random_gain",
    "delivered",
    "delivered_knock_on",
    "no_real_gain",
)
COMPARED = ("rank_correlation", "wrong_reason", "delivered")


# ── The pipeline's own models ─────────────────────────────────────────────────


def _advice(course: Course, model: CalibratedModel, n_boot: int, cfg: Settings) -> dict[str, Any]:
    found = generate_counterfactuals(model, course.X_test)
    outcomes = recommendation_outcomes(
        course, found.edited, found.before, found.after, found.steps, seed=cfg.random_state
    )
    return score_recommendations(
        outcomes, decision_threshold(model), n_boot, cfg.ci_level, cfg.random_state
    )


def _methods(
    course: Course,
    model: CalibratedModel,
    shap_values: np.ndarray,
    truth: pd.DataFrame,
    lime: pd.DataFrame,
    cfg: Settings,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every explanation method on the students LIME explained, and SHAP against LIME."""
    at = course.X_test.index.get_indexer(lime.index)
    students, true, k = course.X_test.iloc[at], truth.to_numpy(float)[at], cfg.quality_top_k
    boot = (cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)
    phi = {"shap": shap_values[at], "lime": lime[FEATURE_COLUMNS].to_numpy(float)}
    if model.base_.named_steps["clf"].__class__.__name__ in TREE_MODELS:
        exact = ShapExplainer(model, background=course.background, interventional_trees=True)
        phi["shap_interventional"] = exact.explain(students).values
    scores = {}
    for method, values in phi.items():
        scores[method] = mean_intervals(local_scores(values, true, k), *boot)
        if method != "shap":
            gap = rank_agreement(values, true) - rank_agreement(phi["shap"], true)
            versus = mean_intervals({"gap": gap}, *boot)
            scores[method]["rank_correlation_minus_shap"] = {
                "difference": versus["metrics"]["gap"],
                "confidence_interval": versus["confidence_intervals"]["gap"],
            }
    agreement = mean_intervals(compare(phi["shap"], phi["lime"], k), *boot)
    return {"n_students": len(at), "scores": scores}, {"n_students": len(at), **agreement}


def _model_job(
    course: Course, model: CalibratedModel, lime: pd.DataFrame | None, cfg: Settings
) -> dict[str, Any]:
    """Everything reported about one of the pipeline's models."""
    truth = course.truth()
    phi = ShapExplainer(model, background=course.background).explain(course.X_test).values
    boot = (cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)
    pairs = interaction_strengths(
        model.decision_function,
        course.X_test.iloc[:INTERACTION_STUDENTS],
        course.background.iloc[:INTERACTION_BACKGROUND],
    )
    out = {
        "explanations": score_explanations(phi, truth, cfg.quality_top_k, *boot),
        "methods": None,
        "shap_vs_lime": None,
        "recommendations": _advice(course, model, cfg.bootstrap_samples, cfg),
        "interactions": score_interactions(pairs),
    }
    if lime is not None and len(lime):
        out["methods"], out["shap_vs_lime"] = _methods(course, model, phi, truth, lime, cfg)
    return out


# ── Fresh courses ─────────────────────────────────────────────────────────────


def _course_job(
    name: ModelName, seed: int, n_train: int, n_test: int, cfg: Settings
) -> dict[str, float]:
    """One model fitted and scored on one freshly simulated course."""
    course = make_course(n_train, n_test, seed, cfg.scenario)
    model = build_calibrated_model(name, settings=cfg).fit(course.X_train, course.y_train)
    phi = ShapExplainer(model, background=course.background).explain(course.X_test).values
    scores = score_explanations(phi, course.truth(), cfg.quality_top_k, n_boot=0)
    advice = _advice(course, model, 0, cfg)["metrics"]
    found = {
        **scores["local"]["metrics"],
        "same_for_everyone": scores["same_for_everyone"]["rank_correlation"],
        "credit_to_null": scores["global"]["metrics"]["credit_to_null"],
        **advice,
    }
    return {
        "selection_auc": roc_auc(model.oof_y_, model.oof_p_mastery_),
        **{m: found.get(m, float("nan")) for m in COURSE_METRICS},
    }


def _spread(runs: list[dict[str, float]], level: float) -> dict[str, Any] | None:
    """Mean, standard deviation and t interval of the mean of each metric over courses."""
    if not runs:
        return None
    out: dict[str, Any] = {
        "selection_auc": {"mean": float(np.mean([r["selection_auc"] for r in runs]))}
    }
    for m in COURSE_METRICS:
        values = np.array([r[m] for r in runs], dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        entry: dict[str, Any] = {"mean": float(values.mean()), "values": values.tolist()}
        if len(values) > 1:
            t = corrected_resampled_test(values.tolist(), 0.0, level)  # independent courses
            entry |= {"sd": float(values.std(ddof=1)), "interval": [t["lower"], t["upper"]]}
        out[m] = entry
    return out


def _glass_versus_black(
    runs: dict[ModelName, list[dict[str, float]]], level: float
) -> dict[str, Any] | None:
    """
    The best glass box against the best black box, paired by course. The two are picked on
    out-of-fold ROC-AUC, so on how well they predict, not on what is being compared.
    """
    if not runs or len(next(iter(runs.values()))) < 2:
        return None
    auc = {n: float(np.mean([r["selection_auc"] for r in rs])) for n, rs in runs.items()}
    glass = [n for n in runs if n in GLASS_BOX_MODELS]
    black = [n for n in runs if n not in GLASS_BOX_MODELS]
    if not glass or not black:
        return None
    g, b = max(glass, key=auc.__getitem__), max(black, key=auc.__getitem__)
    tests = {}
    for m in COMPARED:
        gaps = np.array([x[m] - y[m] for x, y in zip(runs[g], runs[b], strict=True)])
        gaps = gaps[np.isfinite(gaps)]
        if len(gaps) < 2:
            continue
        t = corrected_resampled_test(gaps.tolist(), 0.0, level)
        tests[m] = {
            "difference": t["mean"],
            "lower": t["lower"],
            "upper": t["upper"],
            "p_value": t["p_value"],
        }
    for t, p in zip(tests.values(), holm([t["p_value"] for t in tests.values()]), strict=True):
        t["p_holm"] = p
    return {
        "glass_box": g,
        "black_box": b,
        "selected_by": "mean out-of-fold ROC-AUC over the courses",
        "selection_auc": {g: auc[g], b: auc[b]},
        "tests": tests,
    }


# ── The stage ─────────────────────────────────────────────────────────────────


def run_quality(
    cfg: Settings,
    course: Course,
    models: Mapping[str, CalibratedModel],
    lime: Mapping[str, pd.DataFrame],
    tuned: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Score ``models`` on ``course`` and on fresh courses. ``lime`` holds the LIME weights of
    some test students per model; a model without them is scored on SHAP alone. ``tuned``
    holds hyperparameters to run the fresh courses with a second time.
    """
    from joblib import Parallel, delayed

    wanted = cfg.quality_models or cfg.models
    names: list[ModelName] = [n for n in ALL_MODELS if n in models and n in wanted]
    one = single_threaded(cfg)
    n_train, n_test = len(course.train), len(course.test)
    seeds = [course.seed + 1 + i for i in range(cfg.quality_cohorts)]
    # The slowest first, so that no core is left waiting for one at the end
    jobs: list[tuple[Any, Any]] = [
        (n, delayed(_model_job)(course, models[n], lime.get(n), one)) for n in names
    ]
    versions = {"hand_set": dict.fromkeys(names, one)}
    if tuned and set(names) <= set(tuned):
        versions["tuned"] = {
            # The search leaves some hyperparameters alone: those stay as they are
            n: with_params(one, n, {**one.hyperparameters.for_model(n), **tuned[n]})
            for n in names
        }
    for version, settings in versions.items():
        for n in sorted(names, key=lambda n: n not in ("ebm", "gam", "rf")):
            for s in seeds:
                job = delayed(_course_job)(n, s, n_train, n_test, settings[n])
                jobs.append(((version, n, s), job))
    results = Parallel(n_jobs=cfg.workers)(job for _, job in jobs)
    done = {key: r for (key, _), r in zip(jobs, results, strict=True)}

    truth = course.truth()
    runs: dict[str, dict[ModelName, list[dict[str, float]]]] = {
        v: {n: [done[v, n, s] for s in seeds] for n in names} for v in versions
    }
    importance = truth.abs().mean().sort_values(ascending=False, kind="stable")
    return {
        "evaluation": {
            "n_students": n_test,
            "top_k": cfg.quality_top_k,
            "min_real_gain": MIN_REAL_GAIN,
            "ci_level": cfg.ci_level,
            "bootstrap_samples": cfg.bootstrap_samples,
            "courses": {
                "n": len(seeds),
                "n_train": n_train,
                "n_test": n_test,
                "seeds": seeds,
                "hyperparameters": list(versions),
            },
        },
        "truth": {
            "importance": {str(f): float(v) for f, v in importance.items()},
            "null_features": list(NULL_FEATURES),
            "interactions": true_interaction_strength(
                course.X_test.iloc[:INTERACTION_STUDENTS],
                course.background.iloc[:INTERACTION_BACKGROUND],
            ),
        },
        "models": {
            n: {
                "glass_box": n in GLASS_BOX_MODELS,
                **done[n],
                "courses": {v: _spread(runs[v][n], cfg.ci_level) for v in versions},
            }
            for n in names
        },
        "glass_vs_black": {v: _glass_versus_black(runs[v], cfg.ci_level) for v in versions},
    }


VERSION_LABELS = {"hand_set": "Hand-set hyperparameters", "tuned": "Tuned hyperparameters"}


def plot_quality(result: dict[str, Any], path: Path) -> Path | None:
    """
    One row of panels per version of the models, one line per model. Left: how close its
    explanations rank the features to the truth, a small dot per fresh course and a large
    one for their mean. Right: the rise in P(mastery) its advice promises, what truly
    follows, and what random advice would give. None (and no figure) without courses.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = result["models"]
    versions = [v for v in VERSION_LABELS if all((m["courses"].get(v)) for m in models.values())]
    if not versions:
        path.unlink(missing_ok=True)
        return None
    colors = {True: "#0072B2", False: "#D55E00"}  # as in the leaderboard figure
    shapes = {True: "o", False: "s"}
    order = [m for m in MODEL_LABELS if m in models]
    order.sort(key=lambda m: m not in GLASS_BOX_MODELS)
    fig, axes = plt.subplots(
        len(versions),
        2,
        figsize=(10.5, len(versions) * (0.36 * len(order) + 0.8) + 1.4),
        sharex="col",
        sharey=True,
        squeeze=False,
    )
    tick = {"marker": "|", "color": "#444444", "ms": 13, "mew": 1.8, "ls": "none"}
    for (left, right), version in zip(axes, versions, strict=True):
        for i, name in enumerate(reversed(order)):
            glass, c = name in GLASS_BOX_MODELS, models[name]["courses"][version]
            style = {"color": colors[glass], "marker": shapes[glass], "ls": "none"}
            ranks = c["rank_correlation"]
            left.plot(ranks["values"], [i] * len(ranks["values"]), ms=5, alpha=0.3, mew=0, **style)
            left.plot(ranks["mean"], i, ms=9, mec="white", **style)
            left.plot(c["same_for_everyone"]["mean"], i, **tick)
            if "promised" not in c:  # no advice for any student on any course
                continue
            promised, true = c["promised"]["mean"], c["true_gain"]["mean"]
            right.plot([true, promised], [i, i], color="#c9c9c9", lw=2, zorder=1.5)
            right.plot(promised, i, ms=8, mfc="white", **style)
            right.plot(true, i, ms=9, mec="white", **style)
            right.plot(c["random_gain"]["mean"], i, **tick)
        left.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in reversed(order)])
        left.set_title(f"Are the reasons right? {VERSION_LABELS[version]}", fontsize=10, loc="left")
        right.set_title("Does the advice work?", fontsize=10, loc="left")
        for ax in (left, right):
            ax.tick_params(axis="both", labelsize=9, length=0)
            ax.grid(axis="x", color="#e5e5e5", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_ylim(-0.6, len(order) - 0.4)
    left, right = axes[-1]
    left.set_xlabel("Agreement with the true ranking of reasons\n(Kendall's τ: 1 perfect, 0 none)")
    right.set_xlabel("Mean rise in P(mastery) of the students advised")
    right.set_xlim(left=0)

    def key(label: str, **kw: Any) -> Line2D:
        return Line2D([], [], **{"ls": "none", "label": label, **kw})

    grey = {"marker": "o", "color": "#777777", "ms": 7}
    below = {"loc": "upper left", "fontsize": 8.5, "frameon": False, "handletextpad": 0.3}
    left.legend(
        handles=[
            key("Glass box", marker="o", color=colors[True], ms=8),
            key("Black box", marker="s", color=colors[False], ms=8),
            key("One list for everyone", **tick),
        ],
        bbox_to_anchor=(-0.05, -0.26),
        ncol=3,
        **below,
    )
    right.legend(
        handles=[
            key("Promised by the model", mfc="white", **grey),
            key("True", **grey),
            key("Random advice", **tick),
        ],
        bbox_to_anchor=(-0.03, -0.26),
        ncol=3,
        **below,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
