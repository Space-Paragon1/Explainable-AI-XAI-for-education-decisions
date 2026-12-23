"""
methods.py — More ways to explain every model, each one tested. The methods stage.

Runs ``xai_ed.rules``, ``xai_ed.effects`` and ``xai_ed.coalitions`` on every model and the
test students → metrics/explanation_methods.json and figures/effect_curves.png:

- *rules*: for how many students does a short rule decide the prediction, and does it hold
  for students it was not found on?
- *tree*: how much of the model does a tree of eight leaves reproduce?
- *curves*: how the prediction changes with each feature, next to the simulator's truth;
- *groups*: how much of an explanation is about what students do, know, or live with;
- *related features*: SHAP values that ask what the model does with a feature against those
  that ask what the feature tells us. Where features go together the answers differ;
- *similar students*: what would following successful similar students truly gain?

The dashboard and the API make the explanations of one student live, with the same functions.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agreement import mean_intervals, rank_agreement
from .coalitions import Copula, Output, conditional_values, marginal_values, shapley_values
from .config import ALL_MODELS, FEATURE_COLUMNS, GLASS_BOX_MODELS, ModelName
from .decision import decision_threshold
from .effects import curve_error, effect_curves, group_attributions
from .explain import ShapExplainer
from .groundtruth import NULL_FEATURES, Course
from .rules import (
    RuleFinder,
    fidelity,
    follow_similar,
    similar_students,
    surrogate_tree,
    tree_splits,
)
from .settings import Settings
from .simulator import true_logit

logger = logging.getLogger(__name__)

TREE_SIZES = (4, 8, 16, 32)  # leaves
SHOWN_LEAVES = 8
CURVE_STUDENTS = 300
CONDITIONAL_DRAWS = 100
MARGINAL_BACKGROUND = 100
MIN_COMPLETE = 100  # training students with every value recorded, to learn how features relate
KINDS_OF_UNKNOWN = ("interventional", "conditional")


def threshold_log_odds(model: Any) -> float:
    """The decision threshold on the scale of ``decision_function``."""
    t = float(decision_threshold(model))
    return float(np.log(t / (1 - t)))


# ── One model ─────────────────────────────────────────────────────────────────


def _rules(model: Any, X_train: pd.DataFrame, X_test: pd.DataFrame, cfg: Settings) -> dict:
    """How often a short rule decides the prediction, and how it does on the test students."""
    cut = threshold_log_odds(model)
    finder = RuleFinder(X_train, model.decision_function(X_train) < cut)
    flagged = model.decision_function(X_test) < cut
    rows = X_test.iloc[: cfg.methods_students]
    rules = [finder.find(rows.iloc[i], bool(flagged[i])) for i in range(len(rows))]
    found = np.array([r.found for r in rules])
    mine = flagged[: len(rows)]
    held_out = [
        float((flagged[at] == r.flagged).mean())
        for r in rules
        if r.found and (at := r.holds(X_test)).any()
    ]

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    return {
        "n_students": len(rows),
        "found": float(found.mean()),
        "found_flagged": float(found[mine].mean()) if mine.any() else None,
        "conditions": mean([len(r.conditions) for r in rules if r.found]),
        "coverage": mean([r.coverage for r in rules if r.found]),
        "precision": mean([r.precision for r in rules if r.found]),
        "precision_test": mean(held_out),
    }


def _tree(model: Any, X_train: pd.DataFrame, X_test: pd.DataFrame, seed: int) -> dict[str, Any]:
    z_train, z_test = model.decision_function(X_train), model.decision_function(X_test)
    cut = threshold_log_odds(model)
    trees = {n: surrogate_tree(X_train, z_train, n, seed) for n in TREE_SIZES}
    return {
        "leaves": SHOWN_LEAVES,
        "fidelity": {str(n): fidelity(t, X_test, z_test, cut) for n, t in trees.items()},
        "splits": tree_splits(trees[SHOWN_LEAVES]),
    }


def _related_values(
    output: Output, kind: str, X_train: pd.DataFrame, students: pd.DataFrame, cfg: Settings
) -> np.ndarray:
    """Exact SHAP values of ``output`` with one meaning of an unknown feature."""
    if kind == "conditional":
        copula = Copula.fit(X_train)
        v = conditional_values(output, students, copula, CONDITIONAL_DRAWS, cfg.random_state)
    else:
        n = min(MARGINAL_BACKGROUND, len(X_train))
        v = marginal_values(output, students, X_train.sample(n=n, random_state=cfg.random_state))
    return shapley_values(v)


def _related(
    phi: dict[str, np.ndarray], truth: dict[str, np.ndarray] | None, cfg: Settings
) -> dict[str, Any]:
    """Interventional against conditional SHAP values, and each against its own truth."""
    boot = (cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)

    def credit(values: dict[str, np.ndarray]) -> dict[str, float]:
        null = [f in NULL_FEATURES for f in FEATURE_COLUMNS]
        size = {kind: np.abs(p).sum(axis=0) for kind, p in values.items()}
        return {kind: float(s[null].sum()) / float(s.sum()) for kind, s in size.items()}

    alike = rank_agreement(phi["interventional"], phi["conditional"])
    out: dict[str, Any] = {
        "n_students": len(phi["interventional"]),
        "importance": {
            kind: dict(zip(FEATURE_COLUMNS, np.abs(p).mean(axis=0).tolist(), strict=True))
            for kind, p in phi.items()
        },
        "agreement": mean_intervals({"rank": alike}, *boot),
    }
    if truth is not None:
        right = {kind: rank_agreement(phi[kind], truth[kind]) for kind in KINDS_OF_UNKNOWN}
        out["right"] = mean_intervals(right, *boot)
        out["credit_to_null"], out["credit_to_null_truth"] = credit(phi), credit(truth)
    return out


def _model_job(
    model: Any, X_train: pd.DataFrame, X_test: pd.DataFrame, course: Course | None, cfg: Settings
) -> dict[str, Any]:
    students = X_test.iloc[:CURVE_STUDENTS]
    curves = effect_curves(model.decision_function, students, FEATURE_COLUMNS)
    phi = ShapExplainer(model).explain(X_test).values
    size = group_attributions(np.abs(phi), FEATURE_COLUMNS).sum()
    out: dict[str, Any] = {
        "rules": _rules(model, X_train, X_test, cfg),
        "tree": _tree(model, X_train, X_test, cfg.random_state),
        "curves": curves,
        "groups": {g: float(v) for g, v in (size / size.sum()).items()},
    }
    if course is not None:
        truth = effect_curves(true_logit, students, FEATURE_COLUMNS)
        out["curve_error"] = {
            f: curve_error(np.array(curves[f]["ale"]), np.array(truth[f]["ale"]))
            for f in FEATURE_COLUMNS
        }
    return out


# ── Similar students, once for all models ─────────────────────────────────────


def _similar(
    models: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    course: Course,
    cfg: Settings,
) -> dict[str, Any]:
    """The true gain of doing as successful similar students did, for each model's flagged."""
    X = course.X_test
    found = [similar_students(X_train, y_train, X.iloc[i]) for i in range(len(X))]
    outcome = course.outcome(follow_similar(X, found))
    gains = {
        "true_gain": outcome["as_edited"].to_numpy() - course.p_true,
        "knock_on_gain": outcome["with_knock_on"].to_numpy() - course.p_true,
    }
    n_changes = np.array([int(s.habits["stands_out"].sum()) for s in found])
    boot = (cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)
    out = {}
    for name, model in models.items():
        flagged = model.decision_function(X) < threshold_log_odds(model)
        if not flagged.any():
            continue
        advised = flagged & (n_changes > 0)
        out[name] = {
            "n_flagged": int(flagged.sum()),
            "advised": float(advised.sum() / flagged.sum()),
            "changes": float(np.minimum(n_changes[advised], 3).mean()) if advised.any() else 0.0,
            **mean_intervals({k: g[advised] for k, g in gains.items()}, *boot),
        }
    return out


# ── The stage ─────────────────────────────────────────────────────────────────


def run_methods(
    cfg: Settings,
    models: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    course: Course | None = None,
) -> dict[str, Any]:
    """
    Every method on every calibrated model. ``course`` is the simulated course the data came
    from, when its truth is known: then the curves, the related-features SHAP values and the
    similar students' example are compared with it.
    """
    from joblib import Parallel, delayed

    names: list[ModelName] = [n for n in ALL_MODELS if n in models]
    outputs: dict[str, Output] = {n: models[n].decision_function for n in names}
    if course is not None:
        outputs["truth"] = true_logit
    complete, students = X_train.dropna(), X_test.iloc[: cfg.methods_related].dropna()
    comparable = len(complete) >= MIN_COMPLETE and len(students) > 0
    # The forest is by far the slowest to evaluate: it goes first
    order = sorted(outputs, key=lambda n: n != "rf")
    pairs = [(n, kind) for n in order for kind in KINDS_OF_UNKNOWN] if comparable else []
    parallel = Parallel(n_jobs=cfg.workers)
    values = parallel(
        delayed(_related_values)(outputs[n], kind, complete, students, cfg) for n, kind in pairs
    )
    phi: dict[str, dict[str, np.ndarray]] = {n: {} for n in order}
    for (n, kind), p in zip(pairs, values, strict=True):
        phi[n][kind] = p
    results = parallel(
        delayed(_model_job)(models[n], X_train, X_test, course, cfg) for n in order if n in models
    )
    done = dict(zip([n for n in order if n in models], results, strict=True))
    for n in names:
        done[n]["related"] = _related(phi[n], phi.get("truth"), cfg) if comparable else None
    out: dict[str, Any] = {
        "evaluation": {
            "ci_level": cfg.ci_level,
            "bootstrap_samples": cfg.bootstrap_samples,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "curve_students": min(CURVE_STUDENTS, len(X_test)),
            "conditional_draws": CONDITIONAL_DRAWS,
        },
        "models": {n: done[n] for n in names},
        "truth_curves": None,
        "similar": None,
    }
    if course is not None:
        out["truth_curves"] = effect_curves(
            true_logit, X_test.iloc[:CURVE_STUDENTS], FEATURE_COLUMNS
        )
        out["similar"] = _similar({n: models[n] for n in names}, X_train, y_train, course, cfg)
    return out


def plot_effect_curves(result: Mapping[str, Any], path: Path) -> Path:
    """Every model's ALE curve of every feature, with the truth where it is known."""
    import matplotlib.pyplot as plt

    from .translator import FRIENDLY_NAMES

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.4), sharey=True)
    truth = result.get("truth_curves")
    # Blue: models one can read. Orange: black boxes. Seven hues would not be told apart
    for ax, f in zip(axes.flat, FEATURE_COLUMNS, strict=True):
        for name, m in result["models"].items():
            c = m["curves"][f]
            color = "#2a78d6" if name in GLASS_BOX_MODELS else "#eb6834"
            ax.plot(c["grid"], c["ale"], color=color, linewidth=1.2, alpha=0.75)
        if truth:
            ax.plot(truth[f]["grid"], truth[f]["ale"], color="#0b0b0b", linewidth=2.2)
        ax.axhline(0, color="#d8d7d2", linewidth=0.8, zorder=0)
        ax.set_title(FRIENDLY_NAMES.get(f, f).capitalize(), fontsize=10, loc="left")
        ax.tick_params(labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Effect on the log-odds of mastery", fontsize=8.5)
    entries = [("Models one can read", "#2a78d6", 1.6), ("Black boxes", "#eb6834", 1.6)]
    if truth:
        entries.append(("The truth", "#0b0b0b", 2.4))
    handles = [plt.Line2D([], [], color=c, linewidth=w, label=n) for n, c, w in entries]
    fig.legend(handles=handles, loc="upper right", ncols=3, frameon=False, fontsize=9)
    fig.suptitle(
        "How the prediction changes with each feature (accumulated local effects)",
        x=0.01, ha="left", fontsize=12,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
