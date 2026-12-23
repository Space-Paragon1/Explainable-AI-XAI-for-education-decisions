"""
explanation_checks.py — Do explanations hold up where nobody knows the truth? The checks stage.

Runs the measures of ``xai_ed.faithfulness`` on every model and every dataset, real
students included → metrics/explanation_checks.json and figures/explanation_checks.png.

For every model, on the main dataset and on each downloaded benchmark dataset (at its last
prediction point, where the most is known):

- *faithful*: do the reasons given drive the model's prediction? Deletion, insertion and
  sensitivity-n, next to giving every student the same list;
- *stable*: does a student keep the same reasons when the model is fitted again on a random
  half of the training students, or when the student changes slightly?
- *informative*: does a model trained without the features called important predict worse
  than one trained without as many others?

What are these worth? They compare an explanation with the model or with itself, never with
the truth. So they are first run on simulated courses, where the truth is known, to measure
whether the models that pass are the ones that are right (``validity``), and whether the
students whose reasons are stable are the ones given the right reasons.

A dataset with cross-validation instead of a test set is checked in every fold, each student
explained by a model that never saw them, and the students are pooled.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from .agreement import mean_intervals, rank_agreement, top_k_jaccard, weighted_intervals
from .benchmark import benchmark_adapters, cohort_split, person_folds
from .config import ALL_MODELS, GLASS_BOX_MODELS, MODEL_LABELS, ModelName
from .datasets import PERSON_COLUMN, dataset_folder, load_tables
from .explain import ShapExplainer
from .faithfulness import (
    Reasons,
    feature_sets,
    like_everyone,
    nudge,
    refit_agreement,
    relative_faithfulness,
    removal_scores,
    sensitivity_n,
)
from .groundtruth import default_background, local_scores, make_course
from .inference import corrected_resampled_test, delong_covariance
from .settings import Settings
from .train_model import base_score, build_model
from .tuning import single_threaded, with_params

logger = logging.getLogger(__name__)

REMOVAL_BACKGROUND = 30  # students a removed reason is averaged over
RANDOM_ORDERS = 5  # random orders that deletion and insertion are measured from
NUDGES = 3  # slightly different copies of each student
NUDGE_WIDTH = 0.05  # how far a value may move, as a share of the ranking of all students
RETRAIN_SHARES = (0.25, 0.5)  # shares of the reasons to drop before training again
RANDOM_SETS = 5  # random sets of reasons that dropping the important ones is compared with
COURSE_STUDENTS = 200  # explained on every simulated course
COURSE_REMOVAL_STUDENTS = 40

FAITHFUL = ("deletion", "insertion", "sensitivity_n")
STABLE = ("rank_agreement", "top_k_jaccard", "sign_agreement", "same_main_reason")
NUDGED = ("nudged_rank_agreement", "nudged_top_k_jaccard")
# What each check is called in the report, the dashboard and the figure
CHECK_LABELS = {
    "deletion": "Reasons taken away (deletion)",
    "insertion": "Reasons put back (insertion)",
    "sensitivity_n": "Sums of attributions (sensitivity-n)",
    "rank_agreement": "Same ranking after a refit",
    "top_k_jaccard": "Same top reasons after a refit",
    "sign_agreement": "Same direction after a refit",
    "same_main_reason": "Same main reason after a refit",
    "nudged_rank_agreement": "Same ranking for an almost identical student",
    "nudged_top_k_jaccard": "Same top reasons for an almost identical student",
}


# ── What is checked ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Fold:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


@dataclass(frozen=True)
class CheckedDataset:
    """A dataset with its split (or its folds), and the columns that belong together."""

    title: str
    point: str
    folds: tuple[Fold, ...] = field(repr=False)
    labels: Mapping[str, str] = field(default_factory=dict, repr=False)
    joint: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reasons(self) -> Reasons:
        return Reasons.of(list(self.folds[0].X_train.columns), self.joint)


def benchmark_data(cfg: Settings) -> dict[str, CheckedDataset]:
    """Every downloaded benchmark dataset at its last prediction point, split as there."""
    out = {}
    for adapter in benchmark_adapters(cfg):
        spec = adapter.spec
        try:
            tables = load_tables(adapter, dataset_folder(cfg, adapter))
        except FileNotFoundError:
            logger.info("checks_not_downloaded", extra={"dataset": spec.key})
            continue
        table = tables[spec.points[-1].key]
        X, y = table.X, table.y
        if spec.evaluation == "latest_cohort":
            _, train, test, _ = cohort_split(tables, cfg.random_state)
            parts = [(X.index.isin(train), X.index.isin(test))]
        else:
            persons = table.frame[PERSON_COLUMN].to_numpy()
            parts = person_folds(y.to_numpy(int), persons, cfg.cv_folds, 1, cfg.random_state)
        out[spec.key] = CheckedDataset(
            title=spec.title,
            point=table.point.label,
            folds=tuple(Fold(X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]) for a, b in parts),
            labels={f.name: f.label for f in spec.features},
            joint=spec.joint(list(X.columns)),
        )
    return out


# ── Jobs: one fit each ────────────────────────────────────────────────────────


def _fit(name: ModelName, cfg: Settings, X: pd.DataFrame, y: pd.Series, seed: int):
    """
    The model without its calibration, which rescales every attribution of a model alike
    and so changes none of the measures here, at a sixth of the cost.
    """
    params = cfg.hyperparameters.for_model(name)
    return build_model(name, params=params, random_state=seed).fit(X, y)


def _pick(n: int, size: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).permutation(n)[: min(size, n)])


def half_of(n: int, seed: int, number: int) -> np.ndarray:
    """A random half of the training students, the same for every model."""
    return np.sort(np.random.default_rng([seed, number]).permutation(n)[: n // 2])


def _explain_job(
    name: ModelName, cfg: Settings, fold: Fold, reasons: Reasons, students: int, removal: int
) -> dict[str, Any]:
    """Fit on all training students: the explanations, and whether they are faithful."""
    model = _fit(name, cfg, fold.X_train, fold.y_train, cfg.random_state)
    return _explained(model, cfg, fold, reasons, students, removal)


def _explained(
    model: Any, cfg: Settings, fold: Fold, reasons: Reasons, students: int, removal: int
) -> dict[str, Any]:
    seed = cfg.random_state
    background = default_background(fold.X_train, seed, cfg.background_size)
    explainer = ShapExplainer(model, background=background)
    X = fold.X_test.iloc[_pick(len(fold.X_test), students, seed)]
    phi = reasons.add_up(explainer.explain(X).values)

    def score(rows: pd.DataFrame) -> np.ndarray:
        return base_score(model, rows)

    rng = np.random.default_rng(seed)
    few, bg = min(removal, len(X)), background.iloc[:REMOVAL_BACKGROUND]
    args = (score, X.iloc[:few], bg, phi[:few], reasons, rng)
    areas = removal_scores(*args, random_orders=RANDOM_ORDERS)
    return {"attributions": phi, "areas": areas, "sensitivity_n": sensitivity_n(*args)}


def _nudge_job(
    name: ModelName, cfg: Settings, fold: Fold, reasons: Reasons, students: int
) -> list[np.ndarray]:
    """
    The explanations of slightly different copies of the same students by the same model. It
    is fitted again here, so that this and ``_explain_job`` can run side by side.
    """
    model = _fit(name, cfg, fold.X_train, fold.y_train, cfg.random_state)
    return _nudged(model, cfg, fold, reasons, students)


def _nudged(
    model: Any, cfg: Settings, fold: Fold, reasons: Reasons, students: int
) -> list[np.ndarray]:
    seed = cfg.random_state
    background = default_background(fold.X_train, seed, cfg.background_size)
    explainer = ShapExplainer(model, background=background)
    X = fold.X_test.iloc[_pick(len(fold.X_test), students, seed)]
    rngs = [np.random.default_rng([seed, number]) for number in range(NUDGES)]
    near = [nudge(X, fold.X_train, rng, NUDGE_WIDTH) for rng in rngs]
    return [reasons.add_up(explainer.explain(rows).values) for rows in near]


def _refit_job(
    name: ModelName, cfg: Settings, fold: Fold, reasons: Reasons, students: int, number: int
) -> np.ndarray:
    """The same students' explanations by a model fitted on half of the training students."""
    seed = cfg.random_state
    half = half_of(len(fold.X_train), seed, number)
    model = _fit(name, cfg, fold.X_train.iloc[half], fold.y_train.iloc[half], seed + number)
    background = default_background(fold.X_train, seed, cfg.background_size)
    X = fold.X_test.iloc[_pick(len(fold.X_test), students, seed)]
    return reasons.add_up(ShapExplainer(model, background=background).explain(X).values)


def _retrain_job(name: ModelName, cfg: Settings, fold: Fold, columns: Sequence[int]) -> np.ndarray:
    """Test predictions of a model fitted on some columns only."""
    keep = list(columns)
    model = _fit(name, cfg, fold.X_train.iloc[:, keep], fold.y_train, cfg.random_state)
    return base_score(model, fold.X_test.iloc[:, keep])


# ── Putting the folds together ────────────────────────────────────────────────


def _per_student(
    phi: np.ndarray, refits: Sequence[np.ndarray], nudges: Sequence[np.ndarray], k: int
) -> dict[str, np.ndarray]:
    """Every measure of stability: ``phi`` explains the students, ``nudges`` their copies."""
    return {
        **refit_agreement(refits, k),
        "nudged_rank_agreement": np.mean([rank_agreement(phi, x) for x in nudges], axis=0),
        "nudged_top_k_jaccard": np.mean([top_k_jaccard(phi, x, k) for x in nudges], axis=0),
        "like_everyone": like_everyone(phi),
    }


def _faithfulness(runs: list[dict[str, Any]], n_boot: int, level: float, seed: int) -> dict:
    """Deletion, insertion and sensitivity-n over the students of every fold."""
    areas = {k: np.concatenate([r["areas"][k] for r in runs]) for k in runs[0]["areas"]}
    sensitivity = np.concatenate([r["sensitivity_n"] for r in runs])
    known = np.isfinite(sensitivity)

    def measures(w: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for kind in ("deletion", "insertion"):
            out[kind] = relative_faithfulness(areas, kind, "explained", w)
            out[f"{kind}_one_list"] = relative_faithfulness(areas, kind, "one_list", w)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["sensitivity_n"] = w[:, known] @ sensitivity[known] / w[:, known].sum(axis=1)
        return out

    return weighted_intervals(measures, len(sensitivity), n_boot, level, seed)


def _stability(per_student: list[dict[str, np.ndarray]], n_boot: int, level: float, seed: int):
    pooled = {m: np.concatenate([p[m] for p in per_student]) for m in per_student[0]}
    return mean_intervals(pooled, n_boot, level, seed)


def _retrained(
    y: list[np.ndarray], full: list[np.ndarray], dropped: dict[str, list[list[np.ndarray]]], cfg
) -> dict[str, Any]:
    """
    ROC-AUC without the ``top``, the ``bottom`` and ``random`` reasons, and how much more is
    lost without the top ones than without random ones. ``dropped[kind][fold]`` holds the
    predictions of each set. The interval is DeLong's over the test students, or a corrected
    t interval over the folds.
    """
    gaps: list[float] = []
    aucs: dict[str, list[float]] = {kind: [] for kind in ("full", *dropped)}
    lower = upper = float("nan")
    for f, truth in enumerate(y):
        scores = [full[f], *(p for kind in dropped for p in dropped[kind][f])]
        auc, cov = delong_covariance(truth, scores)
        group = np.array(["full", *(kind for kind in dropped for _ in dropped[kind][f])])
        for kind in aucs:
            aucs[kind].append(float(auc[group == kind].mean()))
        gaps.append(aucs["random"][-1] - aucs["top"][-1])
        if len(y) == 1:
            contrast = (group == "random") / (group == "random").sum() - (group == "top") * 1.0
            se = float(np.sqrt(max(0.0, contrast @ cov @ contrast)))
            half = float(norm.ppf(0.5 + cfg.ci_level / 2.0)) * se
            lower, upper = gaps[0] - half, gaps[0] + half
    if len(y) > 1:
        t = corrected_resampled_test(gaps, 1.0 / (len(y) - 1), cfg.ci_level)
        lower, upper = t["lower"], t["upper"]
    return {
        **{f"auc_{kind}": float(np.mean(v)) for kind, v in aucs.items()},
        "extra_loss": float(np.mean(gaps)),
        "extra_loss_ci": [float(lower), float(upper)],
    }


# ── One dataset ───────────────────────────────────────────────────────────────


def _slowest_first(names: Sequence[ModelName]) -> list[ModelName]:
    """So that no core is left waiting for one long job at the end."""
    return sorted(names, key=lambda n: n not in ("ebm", "gam", "rf"))


def check_dataset(
    data: CheckedDataset, names: Sequence[ModelName], cfg: Settings
) -> dict[str, Any]:
    """Every check for every model on one dataset."""
    from joblib import Parallel, delayed

    one, reasons = single_threaded(cfg), data.reasons
    folds = list(enumerate(data.folds))
    students = max(1, round(cfg.checks_students / len(folds)))
    removal = max(1, round(cfg.checks_removal_students / len(folds)))
    ordered = _slowest_first(names)

    keys: list[tuple[Any, ...]] = []
    jobs = []
    for n in ordered:
        for f, fold in folds:
            keys.append(("explain", n, f))
            jobs.append(delayed(_explain_job)(n, one, fold, reasons, students, removal))
            keys.append(("nudge", n, f))
            jobs.append(delayed(_nudge_job)(n, one, fold, reasons, students))
            for r in range(cfg.checks_refits):
                keys.append(("refit", n, f, r))
                jobs.append(delayed(_refit_job)(n, one, fold, reasons, students, r))
    with Parallel(n_jobs=cfg.workers) as pool:
        done = dict(zip(keys, pool(jobs), strict=True))

        # Which reasons to drop depends on the explanations above
        sizes = sorted({max(1, round(len(reasons) * s)) for s in RETRAIN_SHARES})
        keys, jobs = [], []
        for n in ordered:
            for f, fold in folds:
                every = range(fold.X_train.shape[1])
                keys.append(("full", n, f))
                jobs.append(delayed(_retrain_job)(n, one, fold, every))
                for size in sizes:
                    rng = np.random.default_rng([cfg.random_state, f, size])  # as for others
                    phi = done["explain", n, f]["attributions"]
                    for kind, sets in feature_sets(phi, size, rng, RANDOM_SETS).items():
                        for i, dropped in enumerate(sets):
                            keep = np.flatnonzero(~np.isin(reasons.owner, dropped))
                            keys.append((size, kind, n, f, i))
                            jobs.append(delayed(_retrain_job)(n, one, fold, keep))
        done |= dict(zip(keys, pool(jobs), strict=True))

    boot = (cfg.bootstrap_samples, cfg.ci_level, cfg.random_state)
    models = {}
    for n in names:
        runs = [done["explain", n, f] for f, _ in folds]
        per_student = [
            _per_student(
                done["explain", n, f]["attributions"],
                [done["refit", n, f, r] for r in range(cfg.checks_refits)],
                done["nudge", n, f],
                cfg.quality_top_k,
            )
            for f, _ in folds
        ]
        weight = np.abs(np.concatenate([r["attributions"] for r in runs])).mean(axis=0)
        y = [fold.y_test.to_numpy(int) for _, fold in folds]
        retrained = []
        for s in sizes:
            without = {
                kind: [
                    [done[s, kind, n, f, i] for i in range(RANDOM_SETS if kind == "random" else 1)]
                    for f, _ in folds
                ]
                for kind in ("top", "bottom", "random")
            }
            full = [done["full", n, f] for f, _ in folds]
            retrained.append({"dropped": s, **_retrained(y, full, without, cfg)})
        models[n] = {
            "glass_box": n in GLASS_BOX_MODELS,
            "faithfulness": _faithfulness(runs, *boot),
            "stability": _stability(per_student, *boot),
            "retrained": retrained,
            # Each reason's share of the total importance, most important first
            "importance": {
                reasons.names[i]: float(weight[i] / weight.sum()) if weight.sum() else 0.0
                for i in np.argsort(-weight, kind="stable")
            },
        }
    explained = sum(len(done["explain", names[0], f]["attributions"]) for f, _ in folds)
    return {
        "title": data.title,
        "point": data.point,
        "n_train": round(float(np.mean([len(fold.X_train) for _, fold in folds]))),
        "n_test": sum(len(fold.X_test) for _, fold in folds),
        "n_folds": len(folds),
        "n_students": explained,
        "n_reasons": len(reasons),
        "labels": {r: data.labels.get(r, r) for r in reasons.names},
        "models": models,
    }


# ── What the checks are worth ─────────────────────────────────────────────────


def _course_job(
    name: ModelName, seed: int, n_train: int, n_test: int, cfg: Settings
) -> dict[str, float]:
    """Every check on one simulated course, and how right the explanations are."""
    course = make_course(n_train, n_test, seed, cfg.scenario)
    reasons = Reasons.of(list(course.X_train.columns))
    fold = Fold(course.X_train, course.y_train, course.X_test, course.y_test)
    model = _fit(name, cfg, fold.X_train, fold.y_train, cfg.random_state)
    job = (cfg, fold, reasons, COURSE_STUDENTS)
    explained = _explained(model, *job, COURSE_REMOVAL_STUDENTS)
    nudges = _nudged(model, *job)
    refits = [_refit_job(name, *job, r) for r in range(cfg.checks_refits)]
    phi = explained["attributions"]
    per_student = _per_student(phi, refits, nudges, cfg.quality_top_k)
    at = _pick(len(course.X_test), COURSE_STUDENTS, cfg.random_state)
    truth = course.truth().to_numpy(float)[at]
    right = local_scores(phi, truth, cfg.quality_top_k)

    # Within one model: are the students whose reasons hold still the ones given right ones?
    stable = per_student["rank_agreement"]
    known = np.isfinite(stable) & np.isfinite(right["rank_correlation"])
    third = max(1, known.sum() // 3)
    order = np.flatnonzero(known)[np.argsort(stable[known], kind="stable")]
    faithful = _faithfulness([explained], 0, cfg.ci_level, 0)["metrics"]
    return {
        **{m: faithful[m] for m in FAITHFUL},
        **{m: float(np.nanmean(per_student[m])) for m in (*STABLE, *NUDGED)},
        "right": float(np.nanmean(right["rank_correlation"])),
        "wrong_reason": float(np.nanmean(right["wrong_reason"])),
        "within": _spearman(stable[known], right["rank_correlation"][known]),
        "wrong_reason_least_stable": float(np.nanmean(right["wrong_reason"][order[:third]])),
        "wrong_reason_most_stable": float(np.nanmean(right["wrong_reason"][order[-third:]])),
    }


def _spearman(a: Any, b: Any) -> float:
    """Spearman's rank correlation; NaN when either side never varies or is not known."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or not np.isfinite([a, b]).all() or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _over_courses(values: Sequence[float], level: float) -> dict[str, Any]:
    """Mean over courses with its t interval (none for a single course)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    if len(v) == 1:
        return {"mean": float(v[0])}
    t = corrected_resampled_test(v.tolist(), 0.0, level)  # independent courses
    return {"mean": t["mean"], "interval": [t["lower"], t["upper"]]}


def check_validity(
    names: Sequence[ModelName],
    cfg: Settings,
    seeds: Sequence[int],
    n_train: int,
    n_test: int,
    tuned: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """
    Run the checks on simulated courses and compare them with the truth there.

    ``checks``: on each course, the Spearman correlation over the models between a check and
    how right their explanations are (Kendall's τ with the true ranking); 1 if the check
    puts the models in the right order, 0 if it says nothing. ``models``: within one model,
    the same between a student's stability across refits and how right their explanation is,
    and the share given a wrong reason in the least and the most stable third.

    ``tuned`` holds a second set of hyperparameters, which doubles the models compared.
    None without courses, or for a simulator that does not know its truth.
    """
    from joblib import Parallel, delayed

    if not seeds or cfg.scenario == "legacy":
        return None
    one = single_threaded(cfg)
    versions = {"hand_set": dict.fromkeys(names, one)}
    if tuned and set(names) <= set(tuned):
        versions["tuned"] = {
            n: with_params(one, n, {**one.hyperparameters.for_model(n), **tuned[n]}) for n in names
        }
    keys = [(v, n, s) for n in _slowest_first(names) for v in versions for s in seeds]
    results = Parallel(n_jobs=cfg.workers)(
        delayed(_course_job)(n, s, n_train, n_test, versions[v][n]) for v, n, s in keys
    )
    done = dict(zip(keys, results, strict=True))

    def ranked(check: str, s: int) -> float:
        runs = [done[v, n, s] for v in versions for n in names]
        return _spearman([r[check] for r in runs], [r["right"] for r in runs])

    enough = len(names) * len(versions) > 2
    return {
        "n_courses": len(seeds),
        "n_students": min(COURSE_STUDENTS, n_test),
        "hyperparameters": list(versions),
        "n_models_compared": len(names) * len(versions),
        "checks": {
            c: _over_courses([ranked(c, s) for s in seeds], cfg.ci_level)
            for c in (*FAITHFUL, *STABLE, *NUDGED)
        }
        if enough
        else {},
        "models": {
            v: {
                n: {
                    m: _over_courses([done[v, n, s][m] for s in seeds], cfg.ci_level)
                    for m in done[v, n, seeds[0]]
                }
                for n in names
            }
            for v in versions
        },
    }


# ── The stage ─────────────────────────────────────────────────────────────────


def run_checks(
    cfg: Settings,
    datasets: Mapping[str, CheckedDataset],
    course_size: tuple[int, int],
    tuned: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Every check on ``datasets``, and what the checks are worth, measured on simulated courses
    of ``course_size`` (training, test) students.
    """
    wanted = cfg.checks_models or cfg.models
    names: list[ModelName] = [n for n in ALL_MODELS if n in wanted]
    # The courses of the quality stage: never the main dataset's own seed
    seeds = [cfg.data_seed + 1 + i for i in range(cfg.quality_cohorts)]
    found = {}
    for key, data in datasets.items():
        logger.info("checks_started", extra={"dataset": key, "models": names})
        found[key] = check_dataset(data, names, cfg)
    return {
        "evaluation": {
            "top_k": cfg.quality_top_k,
            "ci_level": cfg.ci_level,
            "bootstrap_samples": cfg.bootstrap_samples,
            "refits": cfg.checks_refits,
            "nudges": NUDGES,
            "nudge_width": NUDGE_WIDTH,
            "random_sets": RANDOM_SETS,
        },
        "datasets": found,
        "validity": check_validity(names, cfg, seeds, *course_size, tuned),
    }


def plot_checks(result: dict[str, Any], path: Path) -> Path:
    """
    One panel per dataset, one line per model. A filled marker: how alike a student's ranking
    of the reasons is after a refit. A hollow one: how alike every student's ranking is to
    the average one. Stable and hollow far to the left is what one hopes for: reasons that
    hold still and are about the student.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    datasets = result["datasets"]
    colors = {True: "#0072B2", False: "#D55E00"}  # as in the leaderboard figure
    shapes = {True: "o", False: "s"}
    first = next(iter(datasets.values()))["models"]
    order = [m for m in MODEL_LABELS if m in first]
    order.sort(key=lambda m: m not in GLASS_BOX_MODELS)
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(2.6 + 3.1 * len(datasets), 0.38 * len(order) + 1.9),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    for ax, data in zip(axes[0], datasets.values(), strict=True):
        for i, name in enumerate(reversed(order)):
            glass, s = name in GLASS_BOX_MODELS, data["models"][name]["stability"]
            style = {"color": colors[glass], "marker": shapes[glass]}
            if ci := s.get("confidence_intervals"):
                ax.plot(ci["rank_agreement"], [i, i], color=colors[glass], lw=2)
            ax.plot(s["metrics"]["like_everyone"], i, ms=7, mfc="white", ls="none", **style)
            ax.plot(s["metrics"]["rank_agreement"], i, ms=8, mec="white", ls="none", **style)
        ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in reversed(order)])
        ax.set_title(f"{data['title']}\n{data['point']}", fontsize=9, loc="left")
        ax.tick_params(axis="both", labelsize=9, length=0)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0, 1)
    fig.supxlabel("Agreement between two rankings of the reasons (Kendall's τ)", fontsize=9.5)
    grey: dict[str, Any] = {"marker": "o", "color": "#777777", "ls": "none", "ms": 7}
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=colors[True], ls="none", ms=8, label="Glass box"),
            Line2D([], [], marker="s", color=colors[False], ls="none", ms=8, label="Black box"),
            Line2D([], [], label="Same student, model fitted again", **grey),
            Line2D([], [], mfc="white", label="This student and the average student", **grey),
        ],
        loc="upper left",
        ncol=4,
        fontsize=8.5,
        frameon=False,
        handletextpad=0.3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
