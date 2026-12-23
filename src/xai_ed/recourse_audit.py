"""
recourse_audit.py — Is the advice worth its effort, and who has to make it?

``run_advice`` compares four ways to find advice for flagged students on simulated courses,
where the truth says what following it is worth (``xai_ed.recourse`` has the methods):

    greedy     the step-by-step search the project started with
    least      the least effort that reaches the model's threshold
    knock_on   the same, counting what a change does to the other habits
    robust     the same, and most models trained on other halves of the class must agree

and measures the **burden**: the effort asked of the average student of a group, those not
flagged included. A group that is flagged more often, or further from the threshold, carries
more. The burden is measured before and after the institution has done its part.

``build_advice`` writes the robust advice for the flagged test students of every model, which
is what the dashboard and the API show.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit

from .config import ALL_MODELS, DEMOGRAPHIC_COLUMNS, ModelName
from .counterfactual import generate_counterfactuals
from .equity import group_labels, ses_cuts
from .explanation_checks import _fit, _slowest_first, half_of
from .groundtruth import Course, make_course
from .inference import corrected_resampled_test
from .policy import recall_threshold
from .recourse import (
    AGREEMENT,
    INSTITUTION_ACTIONS,
    MAX_CHANGES,
    REACH,
    STEPS,
    STUDENT_ACTIONS,
    Advice,
    CausalModel,
    Effort,
    Neighbourhood,
    RecourseFinder,
    Works,
    above,
    apply_advice,
    most_agree,
    support,
)
from .settings import Settings
from .simulator import SCENARIOS, true_logit, true_p_mastery
from .train_model import CalibratedModel, base_score, build_calibrated_model
from .tuning import single_threaded

METHODS = {
    "greedy": "Step by step (greedy)",
    "least": "Least effort",
    "knock_on": "Least effort, with knock-on effects",
    "robust": "The same, for other models too",
}
NO_ADVICE = float(
    MAX_CHANGES * STEPS[-1]
)  # effort counted when no plan works: the most asked of anyone
OPTIONS = 3  # shown to a student's advisor
GROUPS = {
    "Low SES": "ses_index",
    "High SES": "ses_index",
    "First-gen": "first_gen",
    "Continuing": "first_gen",
}
BURDEN_GAPS = {"ses": ("Low SES", "High SES"), "first_gen": ("First-gen", "Continuing")}

Score = Callable[[pd.DataFrame], np.ndarray]


def _refit_scores(
    name: ModelName, model: CalibratedModel, X: pd.DataFrame, y: pd.Series, cfg: Settings
) -> list[Score]:
    """
    The model's log-odds from refits on random halves of the students, with its own
    calibration.
    """

    def scorer(number: int) -> Score:
        half = half_of(len(X), cfg.random_state, number)
        base = _fit(name, cfg, X.iloc[half], y.iloc[half], cfg.random_state + 1 + number)
        return lambda frame: np.asarray(model.platt_a_ * base_score(base, frame) + model.platt_b_)

    return [scorer(r) for r in range(cfg.advice_refits)]


def _agreeing(model: CalibratedModel, refits: list[Score]) -> Works:
    t = float(logit(model.threshold_))
    return most_agree([model.decision_function, *refits], [t] * (len(refits) + 1))


# ── Simulated courses ─────────────────────────────────────────────────────────


def _fit_course(name: ModelName, seed: int, n_train: int, cfg: Settings) -> CalibratedModel:
    course = make_course(n_train, 1, seed, cfg.scenario)
    return build_calibrated_model(name, settings=cfg).fit(course.X_train, course.y_train)


def _burden(
    flagged: np.ndarray, effort: np.ndarray, groups: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """
    Per group: the effort asked of the average student (0 when not flagged) and of the average
    flagged one.
    """
    everyone = np.zeros(len(flagged))
    everyone[flagged] = effort
    out = {}
    for g, axis in GROUPS.items():
        own = (groups[axis] == g).to_numpy()
        out[g] = {
            "flag_rate": float(flagged[own].mean()),
            "burden": float(everyone[own].mean()),
            "effort_if_flagged": float(everyone[own & flagged].mean()),
        }
    return out


def _effort_needed(finder: RecourseFinder, X: pd.DataFrame, works: Works) -> np.ndarray:
    """The least effort per student: none when they are there already, the most when no plan works."""
    there = np.asarray(works(X), dtype=bool)
    advice = finder.find(X, works)
    needed = [
        0.0 if t else (a[0].effort if a else NO_ADVICE) for t, a in zip(there, advice, strict=True)
    ]
    return np.array(needed)


def _supported(finder: RecourseFinder, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The students once the institution has helped, knock-on effects included."""
    helped, given = support(X)
    assert finder.causal is not None
    after = finder.causal.follow(X.to_numpy(float), helped.to_numpy(float))
    return pd.DataFrame(after, columns=X.columns, index=X.index), given


def _course(seed: int, n_train: int, cfg: Settings) -> tuple[Course, pd.DataFrame]:
    course = make_course(n_train, cfg.advice_students, seed, cfg.scenario)
    cuts = ses_cuts(course.cohort.iloc[course.train]["ses_index"])
    return course, group_labels(course.cohort.iloc[course.test][DEMOGRAPHIC_COLUMNS], cuts)


def _finder(X: pd.DataFrame, causal: CausalModel | None) -> RecourseFinder:
    return RecourseFinder(X, Effort(X), causal, Neighbourhood(X))


def _course_job(
    name: ModelName,
    seed: int,
    n_train: int,
    model: CalibratedModel,
    others: list[CalibratedModel],
    cfg: Settings,
) -> dict[str, Any]:
    """The four methods and the burden, for one model on one course."""
    course, groups = _course(seed, n_train, cfg)
    X, y, X_test = course.X_train, course.y_train, course.X_test
    flagged = model.predict_proba(X_test)[:, 1] < model.threshold_
    rows = np.flatnonzero(flagged)
    asked = X_test.iloc[rows].astype(float)
    causal = CausalModel(X)
    with_effects, without = _finder(X, causal), _finder(X, None)
    effort, near = with_effects.effort, with_effects.near
    reaches = above(model.decision_function, float(logit(model.threshold_)))
    agree = _agreeing(model, _refit_scores(name, model, X, y, cfg))

    greedy = generate_counterfactuals(model, asked)
    advice: dict[str, tuple[pd.DataFrame, np.ndarray]] = {
        "greedy": (greedy.edited, greedy.after >= model.threshold_)
    }
    for method, finder, works in (
        ("least", without, reaches),
        ("knock_on", with_effects, reaches),
        ("robust", with_effects, agree),
    ):
        plans = finder.find(asked, works)
        advice[method] = (apply_advice(asked, plans), np.array([bool(a) for a in plans]))

    same = np.all([f for _, f in advice.values()], axis=0)  # whom every method can advise
    before = asked.to_numpy(float)
    true_before = true_p_mastery(asked, SCENARIOS[course.scenario].label_noise)
    p_before = model.predict_proba(asked)[:, 1]
    limit = np.maximum(near.limit, near.distance(before))
    methods = {}
    for method, (edited, found) in advice.items():
        everyone = X_test.astype(float).copy()
        everyone.iloc[rows] = edited.to_numpy(float)
        gain = course.outcome(everyone)["with_knock_on"].to_numpy()[rows] - true_before
        after = pd.DataFrame(causal.follow(before, edited.to_numpy(float)), columns=asked.columns)
        judged = after if method in ("knock_on", "robust") else edited
        asks = effort.of(asked, edited)
        other = [(m.predict_proba(after)[:, 1] >= m.threshold_)[same].mean() for m in others]
        methods[method] = {
            "found": float(found.mean()),
            "effort": float(asks[same].mean()),
            "changes": float((np.abs(edited.to_numpy(float) - before) > 1e-9)[same].sum(1).mean()),
            "promised": float((model.predict_proba(judged)[:, 1] - p_before)[same].mean()),
            "true_gain": float(gain[same].mean()),
            "gain_per_10": float(10 * gain[same].sum() / asks[same].sum()),
            "holds_for_others": float(np.mean(other)) if other else float("nan"),
            "plausible": float((near.distance(after.to_numpy(float)) <= limit + 1e-9)[same].mean()),
        }
    helped, given = _supported(with_effects, asked)
    return {
        "flagged": float(flagged.mean()),
        "compared": float(same.mean()),
        "methods": methods,
        "burden": {
            "alone": _burden(flagged, _effort_needed(with_effects, asked, agree), groups),
            "supported": _burden(flagged, _effort_needed(with_effects, helped, agree), groups),
        },
        "support": {k: float(given[k].mean()) for k in given}
        | {"any": float(given.any(axis=1).mean())},
    }


def _truth_job(seed: int, n_train: int, cfg: Settings) -> dict[str, Any]:
    """The burden if the model were the truth: what the students' situations alone make of it."""
    course, groups = _course(seed, n_train, cfg)
    X_test = course.X_test
    t = recall_threshold(course.y_test, true_logit(X_test), cfg.target_at_risk_recall)
    flagged = true_logit(X_test) < t
    asked = X_test.iloc[np.flatnonzero(flagged)].astype(float)
    finder = _finder(course.X_train, CausalModel(course.X_train))
    helped, _ = _supported(finder, asked)
    works = above(true_logit, t)
    return {
        "flagged": float(flagged.mean()),
        "burden": {
            "alone": _burden(flagged, _effort_needed(finder, asked, works), groups),
            "supported": _burden(flagged, _effort_needed(finder, helped, works), groups),
        },
    }


def _mean(values: list[float], level: float) -> dict[str, Any]:
    """Mean over courses with its t interval."""
    kept = [v for v in values if np.isfinite(v)]
    out: dict[str, Any] = {"mean": float(np.mean(kept)) if kept else None}
    if len(kept) > 1:
        t = corrected_resampled_test(kept, 0.0, level)
        out["interval"] = [t["lower"], t["upper"]]
    return out


def _summary(runs: list[dict[str, Any]], level: float) -> dict[str, Any]:
    """One model's courses put together, with the gaps in burden paired by course."""
    out: dict[str, Any] = {"flagged": _mean([r["flagged"] for r in runs], level)}
    if "methods" in runs[0]:
        out["compared"] = _mean([r["compared"] for r in runs], level)
        out["methods"] = {
            m: {k: _mean([r["methods"][m][k] for r in runs], level) for k in runs[0]["methods"][m]}
            for m in runs[0]["methods"]
        }
        out["support"] = {
            k: _mean([r["support"][k] for r in runs], level) for k in runs[0]["support"]
        }
    out["burden"] = {}
    for when in ("alone", "supported"):
        groups = {
            g: {
                k: _mean([r["burden"][when][g][k] for r in runs], level)
                for k in ("flag_rate", "burden", "effort_if_flagged")
            }
            for g in GROUPS
        }
        gaps = {
            axis: {
                k: _mean([r["burden"][when][a][k] - r["burden"][when][b][k] for r in runs], level)
                for k in ("burden", "effort_if_flagged")
            }
            for axis, (a, b) in BURDEN_GAPS.items()
        }
        out["burden"][when] = {"groups": groups, "gaps": gaps}
    out["burden"]["gap_removed"] = {
        axis: _mean(
            [
                (r["burden"]["alone"][a]["burden"] - r["burden"]["alone"][b]["burden"])
                - (r["burden"]["supported"][a]["burden"] - r["burden"]["supported"][b]["burden"])
                for r in runs
            ],
            level,
        )
        for axis, (a, b) in BURDEN_GAPS.items()
    }
    return out


# ── The advice shown ──────────────────────────────────────────────────────────


def _describe(options: list[Advice], x: pd.Series) -> list[dict[str, Any]]:
    return [
        {
            "changes": {f: {"from": float(x[f]), "to": v} for f, v in a.changes.items()},
            "effort": a.effort,
            "plausible": a.plausible,
        }
        for a in options
    ]


def build_advice(
    name: ModelName,
    model: CalibratedModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X: pd.DataFrame,
    cfg: Settings,
) -> dict[str, Any]:
    """
    For every flagged student of X: up to three options that most refits agree on, or that at
    least this model accepts (``holds`` false), the support the institution could give, and
    the effort that is left for the student once it has.
    """
    rows = np.flatnonzero(model.predict_proba(X)[:, 1] < model.threshold_)
    asked = X.iloc[rows].astype(float)
    finder = _finder(X_train, CausalModel(X_train))
    reaches = above(model.decision_function, float(logit(model.threshold_)))
    agree = _agreeing(model, _refit_scores(name, model, X_train, y_train, cfg))
    options = finder.find(asked, agree, OPTIONS)
    alone = [i for i, o in enumerate(options) if not o]
    fallback = (
        dict(zip(alone, finder.find(asked.iloc[alone], reaches, OPTIONS), strict=True))
        if alone
        else {}
    )
    helped, given = _supported(finder, asked)
    there = agree(helped) if len(helped) else np.empty(0, dtype=bool)
    left = finder.find(helped, agree)
    students = {}
    for i, sid in enumerate(asked.index):
        chosen = options[i] or fallback.get(i, [])
        actions = [k for k in given.columns if given[k].iloc[i]]
        students[str(sid)] = {
            "p_mastery": float(model.predict_proba(asked.iloc[[i]])[0, 1]),
            "options": _describe(chosen, asked.iloc[i]),
            "holds": bool(options[i]),
            "support": actions,
            "after_support": (
                None
                if not actions
                else {
                    "enough": bool(there[i]),
                    "option": None
                    if there[i] or not left[i]
                    else _describe(left[i], helped.iloc[i])[0],
                }
            ),
        }
    return {"model": name, "threshold": float(model.threshold_), "students": students}


# ── The stage ─────────────────────────────────────────────────────────────────


def run_advice(
    cfg: Settings,
    models: Mapping[str, CalibratedModel],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    simulated: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The comparison on simulated courses (when the data are simulated), and every model's advice."""
    from joblib import Parallel, delayed

    names: list[ModelName] = [n for n in ALL_MODELS if n in models]
    wanted: list[ModelName] = [n for n in names if n in (cfg.advice_models or names)]
    one = single_threaded(cfg)
    n_train = len(X_train)
    seeds = [cfg.data_seed + 1 + i for i in range(cfg.advice_courses)] if simulated else []
    order = _slowest_first(wanted)
    run = Parallel(n_jobs=cfg.workers)

    keys = [(n, s) for n in order for s in seeds]
    fitted = dict(
        zip(keys, run(delayed(_fit_course)(n, s, n_train, one) for n, s in keys), strict=True)
    )
    jobs: dict[tuple[str, Any], Any] = {
        (n, "advice"): delayed(build_advice)(n, models[n], X_train, y_train, X_test, one)
        for n in _slowest_first(names)
    }
    for n, s in keys:
        others = [fitted[n, o] for o in seeds if o != s]
        jobs[n, s] = delayed(_course_job)(n, s, n_train, fitted[n, s], others, one)
    jobs |= {("truth", s): delayed(_truth_job)(s, n_train, one) for s in seeds}
    done = dict(zip(jobs, run(jobs.values()), strict=True))

    result: dict[str, Any] = {
        "evaluation": {
            "courses": len(seeds),
            "n_train": n_train,
            "n_test": cfg.advice_students,
            "refits": cfg.advice_refits,
            "agreement": AGREEMENT,
            "steps": list(STEPS),
            "reach": list(REACH),
            "max_changes": MAX_CHANGES,
            "no_advice_effort": NO_ADVICE,
            "effort_weights": {f: w for f, (_, w) in STUDENT_ACTIONS.items()},
            "ci_level": cfg.ci_level,
        },
        "methods": METHODS,
        "support_actions": {k: a.label for k, a in INSTITUTION_ACTIONS.items()},
        "models": {n: _summary([done[n, s] for s in seeds], cfg.ci_level) for n in wanted}
        if seeds
        else {},
        "truth": _summary([done["truth", s] for s in seeds], cfg.ci_level) if seeds else None,
    }
    return result, {n: done[n, "advice"] for n in names}
