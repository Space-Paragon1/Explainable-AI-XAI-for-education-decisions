"""
missing_equity.py — Do missing records treat groups alike, and does it depend on why they
are missing?

A record goes missing more often for low-SES and first-generation students, and a model that
is told "was missing" may use it against them. ``run_missing_equity`` trains models on fresh
simulated courses with every record and with gaps, and judges them on a class large enough to
see differences between groups. The students are the same in every version, so the change in a
harm is what the gaps did.

* **Two harms** (``xai_ed.equity``): an at-risk student is missed; a student who is on track is
  flagged. Each for the students with a missing record and for the others, by group.
* **Two changes**: ``gaps``, from every record there to the pipeline's median fill and flags;
  ``flags``, from the median fill alone to the fill with flags.
* **How far it stretches**: the same with gaps that depend on the missing value itself not at
  all, as usual, and twice as strongly (``strength``; see ``xai_ed.missingness``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ALL_MODELS,
    DEMOGRAPHIC_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRUE_P_COLUMN,
    ModelName,
)
from .decision import decision_threshold, mastery_proba
from .equity import (
    FIRST_GEN_LABELS,
    HARMS,
    SES_LABELS,
    group_labels,
    harm_rates,
    mean_harm,
    ses_cuts,
)
from .equity_audit import FRESH_SEED
from .evaluate import roc_auc
from .inference import corrected_resampled_test
from .missing_data import STRATEGIES, fit_strategy
from .missingness import apply_missingness
from .settings import Settings
from .tuning import single_threaded
from .weekly import features_at_week, weekly_records

STRENGTHS = (0.0, 1.0, 2.0)
USUAL = 1.0
PARTS = {
    "everyone": "All students",
    "missing": "Students with a missing record",
    "recorded": "Students with every record",
}
ALL = "All"
# The group more often at a disadvantage first: a difference is the first minus the second
DIFFERENCES = {
    "ses_index": ("Low SES", "High SES"),
    "first_gen": ("First-gen", "Continuing"),
}
ORDER = (ALL, *SES_LABELS, "ses_index", *reversed(FIRST_GEN_LABELS.values()), "first_gen")
CHANGES = {"gaps": ("indicators", "complete"), "flags": ("indicators", "impute")}

Harms = dict[tuple[str, str, str], float]  # part, group or difference, harm


def _course(
    n: int, seed: int, cfg: Settings
) -> tuple[pd.DataFrame, Callable[[float], pd.DataFrame]]:
    """``n`` students with every record, and the same ones with gaps of a given strength."""
    from .data_gen import generate_student_dataset

    students = generate_student_dataset(n=n, seed=seed, scenario=cfg.scenario)
    weekly = weekly_records(students, seed)

    def with_gaps(strength: float) -> pd.DataFrame:
        return features_at_week(
            *apply_missingness(students, weekly, seed, strength), cfg.prediction_week
        )

    return features_at_week(students, weekly, cfg.prediction_week), with_gaps


def _harms(y: np.ndarray, flagged: np.ndarray, gap: np.ndarray, groups: pd.DataFrame) -> Harms:
    """Both harms in every part of the class, by group, and the differences between groups."""
    out: Harms = {}
    for part, own in (("everyone", np.ones(len(y), bool)), ("missing", gap), ("recorded", ~gap)):
        found = harm_rates(y[own], flagged[own], np.full(own.sum(), ALL))
        for axis, (first, second) in DIFFERENCES.items():
            rates = harm_rates(y[own], flagged[own], groups[axis].to_numpy(str)[own])
            found |= rates
            found[axis] = {
                h: np.nan
                if first not in rates
                or second not in rates
                or rates[first][h] is None
                or rates[second][h] is None
                else rates[first][h] - rates[second][h]
                for h in HARMS
            }
        for who in ORDER:
            for h in HARMS:
                value = found[who][h] if who in found else None
                out[part, who, h] = np.nan if value is None else value
    return out


def _judge_course(name: ModelName, seed: int, n_train: int, cfg: Settings) -> dict[str, Any]:
    """One model trained every way on one fresh course and judged on one large class."""
    train, train_gaps = _course(n_train, seed, cfg)
    fresh, fresh_gaps = _course(cfg.equity_fresh, FRESH_SEED + seed, cfg)
    groups = group_labels(fresh[DEMOGRAPHIC_COLUMNS], ses_cuts(train["ses_index"]))
    y, t = fresh[TARGET_COLUMN].to_numpy(int), fresh[TRUE_P_COLUMN].to_numpy(float)
    rows = list(train.index)
    full = fit_strategy(name, "complete", train, train, rows, cfg)
    p_full = mastery_proba(full, fresh[FEATURE_COLUMNS])

    scores: dict[tuple[float, str], dict[str, float]] = {}
    harms: dict[str, Harms] = {}
    students: dict[float, dict[str, float]] = {}
    for strength in STRENGTHS:
        observed, X = train_gaps(strength), fresh_gaps(strength)[FEATURE_COLUMNS]
        gap = X.isna().any(axis=1).to_numpy()
        students[strength] = {
            "share_missing": float(gap.mean()),
            "at_risk_missing": float(1 - y[gap].mean()),
            "at_risk_recorded": float(1 - y[~gap].mean()),
        }
        for strategy in STRATEGIES:
            if strategy == "complete":
                model, p = full, p_full
            else:
                model = fit_strategy(name, strategy, train, observed, rows, cfg)
                p = mastery_proba(model, X)
            flagged = (p < decision_threshold(model)).astype(float)
            found = _harms(y, flagged, gap, groups)
            scores[strength, strategy] = {
                "roc_auc": roc_auc(y, p),
                "mean_harm": mean_harm(y, flagged),
                "flag_rate": float(flagged.mean()),
                "bias_missing": float((p - t)[gap].mean()),
                **{f"{h}_{part}": found[part, ALL, h] for part in list(PARTS)[1:] for h in HARMS},
            }
            if strength == USUAL:
                harms[strategy] = found
    return {"scores": scores, "harms": harms, "students": students}


def _over_courses(values: Sequence[float], level: float) -> dict[str, Any] | None:
    """The mean over the courses with its t interval; None when a course could not tell."""
    if not np.isfinite(values).all():
        return None
    out: dict[str, Any] = {"mean": float(np.mean(values))}
    if len(values) > 1:
        found = corrected_resampled_test(values, 0.0, level)
        out["interval"] = [found["lower"], found["upper"]]
    return out


def _nested(cells: Sequence[Harms], level: float) -> dict[str, Any]:
    """{part: {group: {harm: estimate}}} over the courses."""
    out: dict[str, Any] = {}
    for part, who, h in cells[0]:
        out.setdefault(part, {}).setdefault(who, {})[h] = _over_courses(
            [c[part, who, h] for c in cells], level
        )
    return out


def _summary(runs: Sequence[Mapping[str, Any]], level: float) -> dict[str, Any]:
    """One model over all its courses."""
    return {
        "harms": {
            s: _nested([r["harms"][s] for r in runs], level) for s in reversed(CHANGES["gaps"])
        },
        "changes": {
            name: _nested(
                [
                    {k: v - r["harms"][before][k] for k, v in r["harms"][after].items()}
                    for r in runs
                ],
                level,
            )
            for name, (after, before) in CHANGES.items()
        },
        "strengths": [
            {"strength": strength, "strategy": strategy}
            | {
                key: _over_courses([r["scores"][strength, strategy][key] for r in runs], level)
                for key in runs[0]["scores"][strength, strategy]
            }
            for strength, strategy in runs[0]["scores"]
        ],
    }


def run_missing_equity(
    cfg: Settings, trained: Sequence[str], n_train: int
) -> dict[str, Any] | None:
    """
    The models of ``cfg.equity_models`` that are ``trained``, on ``cfg.equity_courses`` fresh
    courses of ``n_train`` students, judged on ``cfg.equity_fresh`` others; None without any.
    """
    from joblib import Parallel, delayed

    names: list[ModelName] = [n for n in ALL_MODELS if n in trained and n in cfg.equity_models]
    if not names or not cfg.equity_courses:
        return None
    one = single_threaded(cfg)
    seeds = [cfg.data_seed + 1 + i for i in range(cfg.equity_courses)]
    jobs = [(name, seed) for name in names for seed in seeds]
    done = Parallel(n_jobs=cfg.workers)(
        delayed(_judge_course)(name, seed, n_train, one) for name, seed in jobs
    )
    runs = {name: [r for (n, _), r in zip(jobs, done, strict=True) if n == name] for name in names}
    students = [r["students"] for r in runs[names[0]]]  # the same for every model
    return {
        "description": "Models trained on fresh simulated courses, with every record and with "
        "gaps, and judged on the same large class. Means over the courses with t intervals.",
        "courses": len(seeds),
        "n_train": n_train,
        "n_fresh": cfg.equity_fresh,
        "ci_level": cfg.ci_level,
        "parts": PARTS,
        "differences": {k: " − ".join(v) for k, v in DIFFERENCES.items()},
        "changes": {
            "gaps": "every record there → median fill and flags",
            "flags": "median fill alone → median fill and flags",
        },
        "students": [
            {"strength": s}
            | {k: float(np.mean([r[s][k] for r in students])) for k in students[0][s]}
            for s in STRENGTHS
        ],
        "models": {name: _summary(r, cfg.ci_level) for name, r in runs.items()},
    }
