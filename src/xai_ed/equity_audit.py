"""
equity_audit.py — The fairness audit of every model, and what each fix would do.

``run_equity`` asks four questions (the measures are in ``xai_ed.equity``):

1. **Who is missed, who is flagged without need?** On the audit students, by socioeconomic
   status, first-generation status, gender and their combinations, with intervals and the gap
   chance alone would give.
2. **How large are the gaps really?** A few hundred audit students leave the answer open. On
   simulated data the same models are also judged on a class of tens of thousands, next to
   the true probabilities: the gap even a perfect model would have.
3. **Where do they come from?** How well the recorded features tell the groups apart, and
   which of them make a model rate one group lower.
4. **What would help?** Three mitigations at several strengths, trained on fresh courses and
   judged on large classes: how much gap they remove, and what it costs.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ALL_MODELS,
    DEMOGRAPHIC_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_LABELS,
    TARGET_COLUMN,
    TRUE_P_COLUMN,
    ModelName,
)
from .conformal import conformal_rule, set_metrics
from .equity import (
    AXIS_LABELS,
    HARMS,
    MIN_GROUP,
    Fit,
    apply_thresholds,
    attribution_gap,
    calibration_by_group,
    equalized_odds_gap,
    exponentiated_gradient,
    gap,
    gap_inference,
    group_labels,
    group_thresholds,
    harm_rates,
    mean_harm,
    pareto_front,
    proxy_audit,
    reweighing,
    ses_cuts,
)
from .explain import ShapExplainer
from .groundtruth import default_background, make_course
from .inference import corrected_resampled_test
from .policy import recall_threshold
from .settings import Settings
from .simulator import sample, true_effects
from .train_model import CalibratedModel, build_calibrated_model, build_model
from .tuning import single_threaded

FRESH_SEED = 1_000_003  # far from the seeds of the courses the models are trained on
METHODS = {
    "none": "No mitigation",
    "reweighing": "Reweighing",
    "constrained": "Constrained training",
    "thresholds": "A threshold per group",
    "thresholds_both": "A threshold per group, SES × first-gen",
}
NEEDS_GROUP = ("thresholds", "thresholds_both")  # must know a student's group to decide
STRENGTHS = {
    "reweighing": (1.0, 2.0, 4.0),
    "constrained": (0.1, 0.05, 0.0),  # the slack: smaller is stricter
    "thresholds": (0.5, 1.0),
    "thresholds_both": (1.0,),
}


def _both(groups: pd.DataFrame) -> np.ndarray:
    return (groups["ses_index"] + ", " + groups["first_gen"]).to_numpy(str)


def _axes(
    y: np.ndarray, flagged: np.ndarray, groups: pd.DataFrame, cfg: Settings, infer: bool
) -> dict[str, Any]:
    """Both harms and their gaps on every axis."""
    out: dict[str, Any] = {}
    for axis in groups.columns:
        g = groups[axis].to_numpy(str)
        rates = harm_rates(y, flagged, g)
        gaps = {}
        for harm in HARMS:
            found = gap(rates, harm)
            if found is not None and infer:
                found |= gap_inference(
                    y, flagged, g, harm, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state
                )
            gaps[harm] = found
        out[axis] = {"groups": rates, "gaps": gaps}
    return out


def _sets_by_group(
    model: CalibratedModel, y: np.ndarray, p: np.ndarray, groups: pd.DataFrame, alpha: float
) -> dict[str, Any]:
    """
    The conformal sets within each group. Their guarantee holds over all students of one
    outcome, so a group could still be covered less often than promised.
    """
    rule = conformal_rule(model, alpha)
    out: dict[str, Any] = {}
    for axis in ("ses_index", "first_gen"):
        g = groups[axis].to_numpy(str)
        out[axis] = {}
        for name in sorted(set(g)):
            own = g == name
            metrics = set_metrics(y[own], p[own], rule)
            few = {
                "coverage_at_risk": (y[own] == 0).sum() < MIN_GROUP,
                "coverage_on_track": (y[own] == 1).sum() < MIN_GROUP,
                "refer_rate": own.sum() < MIN_GROUP,
            }
            out[axis][name] = {k: None if small else metrics[k] for k, small in few.items()}
    return out


def _judge(y: np.ndarray, flagged: np.ndarray, groups: pd.DataFrame) -> dict[str, float]:
    """One decision rule in a row of numbers."""
    out = {
        "mean_harm": mean_harm(y, flagged),
        "missed_support": float(1 - flagged[y == 0].mean()),
        "stigma": float(flagged[y == 1].mean()),
    }
    for axis in groups.columns:
        out[f"gap_{axis}"] = equalized_odds_gap(y, flagged, groups[axis].to_numpy(str))
    return out


def _weighted_fit(name: ModelName, X: pd.DataFrame, cfg: Settings) -> Fit:
    """Base models of ``name`` fitted to other labels and weights."""

    def fit(labels: np.ndarray, weights: np.ndarray):
        if len(np.unique(labels)) == 1:  # the same decision for everyone is the cheapest
            same = float(labels[0])
            return lambda frame: np.full(len(frame), same)
        model = build_model(
            name, params=cfg.hyperparameters.for_model(name), random_state=cfg.random_state
        )
        model.fit(X, labels, clf__sample_weight=weights)
        return lambda frame: np.asarray(model.predict(frame), dtype=float)

    return fit


def mitigate(
    name: ModelName, train: pd.DataFrame, judged_on: pd.DataFrame, cfg: Settings
) -> list[dict[str, Any]]:
    """
    Every mitigation of one model, trained on ``train`` and judged on other students. All aim
    at the gap between the thirds of socioeconomic status; the other axes show what that does
    to everyone else.
    """
    X, y = train[FEATURE_COLUMNS], train[TARGET_COLUMN].to_numpy(int)
    X_new, y_new = judged_on[FEATURE_COLUMNS], judged_on[TARGET_COLUMN].to_numpy(int)
    cuts = ses_cuts(train["ses_index"])
    own, new = (group_labels(df[DEMOGRAPHIC_COLUMNS], cuts) for df in (train, judged_on))
    ses = own["ses_index"].to_numpy(str)
    target = cfg.target_at_risk_recall

    model = build_calibrated_model(name, settings=cfg).fit(X, train[TARGET_COLUMN])
    p = model.predict_proba(X_new)[:, 1]
    t = float(model.threshold_)
    points = [{"method": "none", "strength": 0.0, **_judge(y_new, (p < t).astype(float), new)}]

    def add(method: str, strength: float, flagged: np.ndarray) -> None:
        points.append({"method": method, "strength": strength, **_judge(y_new, flagged, new)})

    for s in STRENGTHS["reweighing"]:
        weights = reweighing(y, ses, s)
        again = build_calibrated_model(name, settings=cfg).fit(X, train[TARGET_COLUMN], weights)
        add("reweighing", s, (again.predict_proba(X_new)[:, 1] < again.threshold_).astype(float))
    for slack in STRENGTHS["constrained"]:
        # The threshold says how many needless flags one missed student is worth
        fair = exponentiated_gradient(
            _weighted_fit(name, X, cfg), X, y, ses, slack, cost_missed=t, cost_stigma=1 - t
        )
        add("constrained", slack, fair.flagged(X_new))
    for method, mine, theirs in (
        ("thresholds", ses, new["ses_index"].to_numpy(str)),
        ("thresholds_both", _both(own), _both(new)),
    ):
        for s in STRENGTHS[method]:
            cut = group_thresholds(y, model.oof_p_mastery_, mine, target, t, s)
            add(method, s, apply_thresholds(p, theirs, cut))
    return points


def _course_job(name: ModelName, seed: int, n_train: int, cfg: Settings) -> list[dict[str, Any]]:
    course = make_course(n_train, 1, seed, cfg.scenario)
    fresh = sample(cfg.equity_fresh, FRESH_SEED + seed, cfg.scenario)
    return mitigate(name, course.cohort.iloc[course.train], fresh, cfg)


def _over_courses(runs: list[list[dict[str, Any]]], level: float) -> list[dict[str, Any]]:
    """Each mitigation's numbers averaged over the courses, with t intervals of the mean."""
    out = []
    for same in zip(*runs, strict=True):
        point: dict[str, Any] = {k: same[0][k] for k in ("method", "strength")}
        point["needs_group"] = point["method"] in NEEDS_GROUP
        for key in same[0]:
            if key in point:
                continue
            values = [r[key] for r in same]
            entry: dict[str, Any] = {"mean": float(np.mean(values))}
            if len(values) > 1:
                t = corrected_resampled_test(values, 0.0, level)
                entry["interval"] = [t["lower"], t["upper"]]
            point[key] = entry
        out.append(point)
    front = pareto_front([(p["gap_ses_index"]["mean"], p["mean_harm"]["mean"]) for p in out])
    for i, p in enumerate(out):
        p["on_front"] = i in front
    return out


def _attributions(model: CalibratedModel, X: pd.DataFrame, background: pd.DataFrame):
    values = ShapExplainer(model, background=background).explain(X).values
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def _large_class(
    cfg: Settings, models: Mapping[str, CalibratedModel], cuts: np.ndarray
) -> dict[str, Any]:
    """The pipeline's models, and the truth, judged on tens of thousands of new students."""
    fresh = sample(cfg.equity_fresh, FRESH_SEED, cfg.scenario)
    groups = group_labels(fresh[DEMOGRAPHIC_COLUMNS], cuts)
    y, p_true = fresh[TARGET_COLUMN].to_numpy(int), fresh[TRUE_P_COLUMN].to_numpy(float)
    perfect = p_true < recall_threshold(y, p_true, cfg.target_at_risk_recall)

    def entry(flagged: np.ndarray, p: np.ndarray) -> dict[str, Any]:
        return {
            **_judge(y, flagged.astype(float), groups),
            "axes": _axes(y, flagged.astype(float), groups, cfg, infer=False),
            "calibration": calibration_by_group(y, p, groups["ses_index"].to_numpy(str)),
        }

    out = {"truth": entry(perfect, p_true)}
    for name, model in models.items():
        p = model.predict_proba(fresh[FEATURE_COLUMNS])[:, 1]
        out[name] = entry(p < model.threshold_, p) | {
            "sets": _sets_by_group(model, y, p, groups, cfg.conformal_alpha)
        }
    return {"n": len(fresh), "models": out}


def run_equity(
    cfg: Settings,
    models: Mapping[str, CalibratedModel],
    train: pd.DataFrame,
    audit: pd.DataFrame,
    simulated: bool,
) -> dict[str, Any]:
    """
    The whole audit (see the module). ``simulated``: the data come from the current simulator,
    so that new students can be drawn to measure the gaps on.
    """
    from joblib import Parallel, delayed

    names: list[ModelName] = [n for n in ALL_MODELS if n in models]
    mitigated: list[ModelName] = [n for n in ALL_MODELS if n in names and n in cfg.equity_models]
    one = single_threaded(cfg)
    cuts = ses_cuts(train["ses_index"])
    groups = group_labels(audit[DEMOGRAPHIC_COLUMNS], cuts)
    X, y = audit[FEATURE_COLUMNS], audit[TARGET_COLUMN].to_numpy(int)
    low = (groups["ses_index"] == "Low SES").to_numpy(int)
    background = default_background(train[FEATURE_COLUMNS], cfg.random_state)

    audited: dict[str, Any] = {}
    why: dict[str, Any] = {}
    for name in names:
        model = models[name]
        p = model.predict_proba(X)[:, 1]
        audited[name] = {
            "axes": _axes(y, (p < model.threshold_).astype(float), groups, cfg, infer=True),
            "calibration": {
                axis: calibration_by_group(y, p, groups[axis].to_numpy(str))
                for axis in DEMOGRAPHIC_COLUMNS
            },
            "sets": _sets_by_group(model, y, p, groups, cfg.conformal_alpha),
        }
        why[name] = attribution_gap(_attributions(model, X, background), low)

    seeds = [cfg.data_seed + 1 + i for i in range(cfg.equity_courses)] if simulated else []
    jobs: dict[tuple[str, Any], Any] = {
        (n, s): delayed(_course_job)(n, s, len(train), one) for n in mitigated for s in seeds
    }
    jobs |= {(n, "audit"): delayed(mitigate)(n, train, audit, one) for n in mitigated}
    done = dict(zip(jobs, Parallel(n_jobs=cfg.workers)(jobs.values()), strict=True))

    if simulated and X.notna().to_numpy().all():
        why["truth"] = attribution_gap(true_effects(X, background)[0], low)
    return {
        "evaluation": {
            "n_audit": len(audit),
            "min_group": MIN_GROUP,
            "draws": cfg.bootstrap_samples,
            "ci_level": cfg.ci_level,
            "target_at_risk_recall": cfg.target_at_risk_recall,
            "conformal_level": 1 - cfg.conformal_alpha,
            "ses_cuts": [float(c) for c in cuts],
            "courses": len(seeds),
            "n_train": len(train),
            "n_fresh": cfg.equity_fresh if simulated else 0,
        },
        "axes": AXIS_LABELS,
        "methods": METHODS,
        "models": audited,
        "large_class": _large_class(cfg, {n: models[n] for n in names}, cuts)
        if simulated
        else None,
        "proxies": {
            "Low SES": proxy_audit(X, low, cfg.random_state),
            "First-gen": proxy_audit(X, audit["first_gen"].to_numpy(int), cfg.random_state),
            "Female": proxy_audit(X, (audit["gender"] == 0).to_numpy(int), cfg.random_state),
        },
        "attribution_gap": {"group": "Low SES", "models": why},
        "mitigation": {
            "aims_at": "ses_index",
            "courses": {
                n: _over_courses([done[n, s] for s in seeds], cfg.ci_level) for n in mitigated
            }
            if seeds
            else None,
            "audit": {n: done[n, "audit"] for n in mitigated},
        },
    }


def plot_equity(result: dict[str, Any], path: Path) -> Path | None:
    """What each fix removes from the gap, and what it costs: one panel per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    courses = result["mitigation"]["courses"]
    if not courses:
        path.unlink(missing_ok=True)
        return None
    look = {
        "reweighing": ("#2a78d6", "o", True),
        "constrained": ("#1baf7a", "s", True),
        "thresholds": ("#eb6834", "^", True),
        "thresholds_both": ("#eb6834", "v", False),  # the same remedy, for finer groups
        "none": ("#0b0b0b", "D", True),  # last, so that nothing hides where it starts
    }
    fig, axes = plt.subplots(
        1, len(courses), figsize=(5.2 * len(courses), 4.4), sharey=True, squeeze=False
    )
    truth = (result["large_class"] or {}).get("models", {}).get("truth")
    for ax, (name, points) in zip(axes[0], courses.items(), strict=True):
        for method, (color, marker, filled) in look.items():
            own = [p for p in points if p["method"] == method]
            x = [p["gap_ses_index"]["mean"] for p in own]
            y = [p["mean_harm"]["mean"] for p in own]
            ax.plot(x, y, color=color, lw=1.2, alpha=0.6)
            ax.scatter(
                x,
                y,
                s=60,
                facecolor=color if filled else "white",
                marker=marker,
                ec="white" if filled else color,
                lw=1 if filled else 1.8,
                label=METHODS[method],
                zorder=5 if method == "none" else 3,
            )
        if truth:
            ax.scatter(
                truth["gap_ses_index"], truth["mean_harm"], s=110, color="#777777", marker="*",
                label="A perfect model", zorder=3,
            )  # fmt: skip
        ax.set_title(MODEL_LABELS[name], loc="left", fontsize=11, color="#0b0b0b")
        ax.set_xlabel("Equalized-odds gap between SES thirds", color="#0b0b0b")
        ax.set_xlim(left=0)
        ax.grid(color="#e5e4df", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Mean harm: missed and needless flags", color="#0b0b0b")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
