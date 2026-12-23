"""
confidence.py — How sure is each student's explanation? The confidence stage.

A SHAP value has no error bar of its own: it is exact for the model at hand. What is
uncertain is the model. Had other students been in the training data, the model, and so the
explanation, would have been different. This module measures by how much.

Every model is fitted again on random halves of its training students, and the test
students are explained by each refit. The spread of a SHAP value over refits on *half* the
students estimates its standard error on all of them (the delete-half jackknife), so

    SHAP value ± t × spread

is a range for it. Next to it stand the shares of the refits that agree: the same direction,
the same place among the main reasons → explanations/{model}_shap_confidence.parquet.

What the range means is measured, not assumed (``range_validity`` →
metrics/explanation_confidence.json). On simulated courses it is compared with the
explanations of models trained on new classes, and with the true effects. The first is what
it promises. The second it cannot promise: a model that is wrong in the same way whichever
students it learns from is wrong with a narrow range.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .agreement import top_k_mask
from .config import ALL_MODELS, ID_COLUMN, ModelName
from .explain import ShapExplainer
from .explanation_checks import _fit, _pick, _slowest_first, half_of
from .groundtruth import make_course
from .settings import Settings
from .tuning import single_threaded

logger = logging.getLogger(__name__)

COURSE_STUDENTS = 200  # explained on every simulated course
NEW_CLASS_SEED = 100_000  # keeps the new classes apart from every course used elsewhere

MIN_CASES = 50  # a share over fewer main reasons than this is not reported

MARGIN, SIGN, TOP = "margin", "same_direction", "main_reason"


def confidence_store_path(explanations_dir: str | Path, model_name: str) -> Path:
    return Path(explanations_dir) / f"{model_name}_shap_confidence.parquet"


# ── From refits to ranges ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Confidence:
    """How far each attribution would move with other training students (students × features)."""

    margin: np.ndarray  # half the width of the range around the attribution
    same_direction: np.ndarray  # share of the refits that push the same way
    main_reason: np.ndarray  # share of the refits with the feature among the top k
    same_main_reason: np.ndarray  # per student: share of the refits with the same first reason


def measure_confidence(phi: np.ndarray, refits: np.ndarray, level: float, top_k: int) -> Confidence:
    """
    ``phi`` (students × features) with its spread over ``refits`` (refits × students ×
    features), each fitted on a random half of the training students.

    The spread needs no rescaling. The mean of n/2 students drawn without replacement from
    n varies about the mean of all n with variance σ²/(n/2) × (1 − ½) = σ²/n, which is the
    variance of the mean of all n itself; and an attribution behaves like such a mean when
    each student moves the model a little. ``range_validity`` checks how far that holds.
    """
    phi, refits = np.asarray(phi, dtype=float), np.asarray(refits, dtype=float)
    if refits.ndim != 3 or refits.shape[1:] != phi.shape:
        raise ValueError(f"refits of shape {refits.shape} do not match {phi.shape}")
    n = len(refits)
    if n < 2:
        raise ValueError("a range needs at least two refits")
    spread = refits.std(axis=0, ddof=1)
    first = top_k_mask(phi, 1)
    return Confidence(
        margin=float(student_t.ppf(0.5 + level / 2, n - 1)) * spread,
        same_direction=(np.sign(refits) == np.sign(phi)).mean(axis=0),
        main_reason=np.mean([top_k_mask(r, top_k) for r in refits], axis=0),
        same_main_reason=np.mean([(top_k_mask(r, 1) & first).any(axis=1) for r in refits], axis=0),
    )


def is_firm(phi: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Whether each range stays on one side of zero: the direction holds up."""
    return np.abs(phi) > margin


# ── Stored next to the SHAP values ────────────────────────────────────────────


def _refit_attributions(
    name: ModelName,
    cfg: Settings,
    X: pd.DataFrame,
    y: pd.Series,
    background: pd.DataFrame,
    explained: pd.DataFrame,
    number: int | None,
    seed: int,
) -> np.ndarray:
    """SHAP values from a refit on half the students (all of them when ``number`` is None)."""
    if number is not None:
        half = half_of(len(X), cfg.random_state, number)
        X, y = X.iloc[half], y.iloc[half]
    return (
        ShapExplainer(_fit(name, cfg, X, y, seed), background=background).explain(explained).values
    )


def build_confidence_stores(
    models: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_explain: pd.DataFrame,
    cfg: Settings,
) -> dict[str, pd.DataFrame]:
    """
    One row per student and model, indexed by student_id: for every feature its ``margin``,
    ``same_direction`` and ``main_reason``, and the student's ``same_main_reason``.

    ``models`` are calibrated models. The refits skip the calibration and take the fitted
    model's slope, so the ranges are in the units of the stored SHAP values.
    """
    from joblib import Parallel, delayed

    names = [n for n in ALL_MODELS if n in models]
    one = single_threaded(cfg)
    keys = [(n, r) for n in _slowest_first(names) for r in range(cfg.confidence_refits)]
    values = Parallel(n_jobs=cfg.workers)(
        delayed(_refit_attributions)(
            n, one, X_train, y_train, models[n].background_, X_explain, r, cfg.random_state + 1 + r
        )
        for n, r in keys
    )
    done = dict(zip(keys, values, strict=True))
    stores: dict[str, pd.DataFrame] = {}
    for n in names:
        explainer = ShapExplainer(models[n])
        phi = explainer.explain(X_explain).values
        refits = explainer.a * np.stack([done[n, r] for r in range(cfg.confidence_refits)])
        c = measure_confidence(phi, refits, cfg.ci_level, cfg.quality_top_k)
        store = pd.DataFrame(
            {
                f"{f}|{kind}": matrix[:, j]
                for kind, matrix in (
                    (MARGIN, c.margin),
                    (SIGN, c.same_direction),
                    (TOP, c.main_reason),
                )
                for j, f in enumerate(X_explain.columns)
            },
            index=pd.Index([str(i) for i in X_explain.index], name=ID_COLUMN),
        )
        store["same_main_reason"] = c.same_main_reason
        store["model_output"] = explainer.model_output(X_explain)
        store["n_refits"] = cfg.confidence_refits
        store["level"] = cfg.ci_level
        stores[n] = store
    return stores


def load_confidence_store(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    return pd.read_parquet(path).set_index(ID_COLUMN) if path.exists() else None


@dataclass(frozen=True)
class StudentConfidence:
    """One student's row of the store, its arrays in the order of the features."""

    margin: np.ndarray
    same_direction: np.ndarray
    main_reason: np.ndarray
    same_main_reason: float
    n_refits: int
    level: float


def lookup_confidence(
    store: pd.DataFrame | None,
    student_id: str,
    model_output: float,
    feature_names: Sequence[str],
    tol: float = 1e-6,
) -> StudentConfidence | None:
    """
    A student's stored confidence; None when there is none, or it belongs to another model or
    to other values of the student's features (its model output differs).
    """
    if store is None or student_id not in store.index:
        return None
    row: pd.Series = store.loc[[student_id]].iloc[0]
    if abs(float(row["model_output"]) - model_output) > tol:
        return None

    def read(kind: str) -> np.ndarray:
        return row[[f"{f}|{kind}" for f in feature_names]].to_numpy(dtype=float)

    return StudentConfidence(
        margin=read(MARGIN),
        same_direction=read(SIGN),
        main_reason=read(TOP),
        same_main_reason=float(row["same_main_reason"]),
        n_refits=int(row["n_refits"]),
        level=float(row["level"]),
    )


# ── Do the ranges keep their promise? ─────────────────────────────────────────


def _course_attributions(
    name: ModelName, seed: int, kind: str, number: int, size: tuple[int, int], cfg: Settings
) -> np.ndarray:
    """A course's test students explained by the model, by a refit, or by a new class's model."""
    course = make_course(*size, seed, cfg.scenario)
    at = _pick(len(course.X_test), COURSE_STUDENTS, cfg.random_state)
    X, y = course.X_train, course.y_train
    if kind == "new_class":
        other = make_course(*size, NEW_CLASS_SEED + 1000 * seed + number, cfg.scenario)
        X, y = other.X_train, other.y_train
    return _refit_attributions(
        name,
        cfg,
        X,
        y,
        course.background,
        course.X_test.iloc[at],
        number if kind == "refit" else None,
        cfg.random_state + 1 + number,
    )


def score_ranges(
    phi: np.ndarray, margin: np.ndarray, new_classes: np.ndarray, truth: np.ndarray, top_k: int
) -> dict[str, float]:
    """
    What the ranges ``phi ± margin`` hold: the average explanation over models trained on
    ``new_classes`` (classes × students × features), and the true effects. And whether a
    firm main reason (its range excludes zero) is a wrong one (no true effect, or the
    opposite) less often than an uncertain one, with the number of each (``n_…``).
    """
    top = top_k_mask(phi, top_k)
    firm = is_firm(phi, margin)
    wrong = (np.sign(phi) != np.sign(truth)) | (np.abs(truth) < 1e-9)
    average = new_classes.mean(axis=0)
    real = np.sqrt(new_classes.var(axis=0, ddof=1).mean())

    def share(of: np.ndarray, among: np.ndarray) -> float:
        return float(of[among].mean()) if among.any() else float("nan")

    return {
        "holds_average": float((np.abs(phi - average) <= margin).mean()),
        "holds_truth": float((np.abs(phi - truth) <= margin).mean()),
        "mean_margin": float(margin.mean()),
        "real_spread": float(real),
        "firm_reasons": share(firm, top),
        "wrong_if_firm": share(wrong, top & firm),
        "wrong_if_uncertain": share(wrong, top & ~firm),
        "n_if_firm": int((top & firm).sum()),
        "n_if_uncertain": int((top & ~firm).sum()),
    }


def _pooled(runs: Sequence[dict[str, float]], key: str) -> dict[str, float] | None:
    """
    A share over all courses' cases, with the ``lowest`` and ``highest`` course. (A t interval
    over a few courses can leave 0–100%.) None when it rests on fewer than ``MIN_CASES``.
    """
    count = f"n_{key.removeprefix('wrong_')}"
    n = np.array([run.get(count, 1) for run in runs], dtype=float)
    if count in runs[0] and n.sum() < MIN_CASES:
        return None
    values = np.array([run[key] for run in runs])[n > 0]
    return {
        "mean": float(np.average(values, weights=n[n > 0])),
        "lowest": float(values.min()),
        "highest": float(values.max()),
    }


def range_validity(
    names: Sequence[ModelName], cfg: Settings, size: tuple[int, int]
) -> dict[str, Any] | None:
    """
    The ranges tested on ``confidence_courses`` simulated courses of ``size`` (training,
    test) students: each model's ranges against as many models trained on new classes as
    there are refits, and against the truth. None without courses, or for a simulator that
    does not know its truth.
    """
    from joblib import Parallel, delayed

    if cfg.confidence_courses < 1 or cfg.scenario == "legacy":
        return None
    one = single_threaded(cfg)
    seeds = [cfg.data_seed + 1 + i for i in range(cfg.confidence_courses)]
    n = cfg.confidence_refits
    runs = [("model", 0), *(("refit", r) for r in range(n)), *(("new_class", r) for r in range(n))]
    keys = [(m, s, *run) for m in _slowest_first(names) for s in seeds for run in runs]
    values = Parallel(n_jobs=cfg.workers)(
        delayed(_course_attributions)(m, s, kind, r, size, one) for m, s, kind, r in keys
    )
    done = dict(zip(keys, values, strict=True))

    truths = {}
    for s in seeds:
        course = make_course(*size, s, cfg.scenario)
        at = _pick(len(course.X_test), COURSE_STUDENTS, cfg.random_state)
        truths[s] = course.truth().to_numpy(float)[at]

    def scores(m: ModelName, s: int) -> dict[str, float]:
        phi = done[m, s, "model", 0]
        refits = np.stack([done[m, s, "refit", r] for r in range(n)])
        new = np.stack([done[m, s, "new_class", r] for r in range(n)])
        c = measure_confidence(phi, refits, cfg.ci_level, cfg.quality_top_k)
        return score_ranges(phi, c.margin, new, truths[s], cfg.quality_top_k)

    models: dict[str, dict[str, Any]] = {}
    for m in names:
        per_course = [scores(m, s) for s in seeds]
        models[m] = {k: _pooled(per_course, k) for k in per_course[0] if k[:2] != "n_"}
        models[m]["n_uncertain"] = sum(int(run["n_if_uncertain"]) for run in per_course)
    return {
        "n_courses": len(seeds),
        "n_students": min(COURSE_STUDENTS, size[1]),
        "n_new_classes": n,
        "models": models,
    }


# ── The stage ─────────────────────────────────────────────────────────────────


def summarize_store(
    store: pd.DataFrame, phi: pd.DataFrame, top_k: int, threshold: float = 0.5
) -> dict[str, float]:
    """How sure a model's explanations of the test students are, over all of them."""
    features = list(phi.columns)
    values = phi.to_numpy(float)
    margin = store[[f"{f}|{MARGIN}" for f in features]].to_numpy(float)
    top = top_k_mask(values, top_k)
    firm = is_firm(values, margin)
    return {
        "firm_reasons": float(firm[top].mean()) if top.any() else float("nan"),
        "firm_main_reason": float(firm[top_k_mask(values, 1)].mean()),
        "same_main_reason": float(store["same_main_reason"].mean()),
        "main_reason_changes": float((store["same_main_reason"] < threshold).mean()),
        "relative_margin": float(margin[top].mean() / np.abs(values[top]).mean()),
    }


def run_confidence(
    cfg: Settings,
    models: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_explain: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """The store of every model, and the summary with the test of the ranges."""
    names: list[ModelName] = [n for n in ALL_MODELS if n in models]
    stores = build_confidence_stores(models, X_train, y_train, X_explain, cfg)
    logger.info("confidence_stores_built", extra={"models": names, "n": len(X_explain)})
    summary = {}
    for n in names:
        values = ShapExplainer(models[n]).explain(X_explain).values
        phi = pd.DataFrame(values, columns=X_explain.columns)
        summary[n] = summarize_store(stores[n], phi, cfg.quality_top_k)
    return stores, {
        "evaluation": {
            "refits": cfg.confidence_refits,
            "ci_level": cfg.ci_level,
            "top_k": cfg.quality_top_k,
            "n_students": len(X_explain),
        },
        "models": summary,
        "validity": range_validity(names, cfg, (len(X_train), len(X_explain))),
    }
