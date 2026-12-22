"""
counterfactual.py — Small changes to a student's behaviour that would change the prediction.

``greedy_search`` climbs any score one step at a time, for many students at once.
``generate_counterfactuals`` points it at a model, stopping when the prediction reaches the
on-track threshold; ``generate_counterfactual`` is the same for one student, as a readable
dict. ``xai_ed.groundtruth`` points it at the simulator's true probability, to know the best
advice there was to give.

The result says what would change the *model's* prediction. Whether it would change the
outcome is a different question, which only the simulator can answer
(``xai_ed.groundtruth.score_recommendations``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .decision import decision_threshold

MIN_IMPROVEMENT = 1e-6  # a step must raise the score by more than this


@dataclass(frozen=True)
class CounterfactualConfig:
    max_steps: int = 40
    # Step sizes per feature (one greedy step per iteration).
    # Only behaviours a student can choose to change are listed. Stress and device
    # reliability are circumstances, not choices: they are reported to instructors
    # as structural factors (see translator.summarize_for_instructor), never
    # suggested to students as edits.
    step_sizes: dict[str, float] = field(
        default_factory=lambda: {
            "practice_completion_rate": 0.05,
            "study_time_min": 20.0,
            "attendance_rate": 0.03,
            "quiz_attempts": 1.0,
            "prereq_mastery": 0.04,
            "hint_usage_rate": -0.04,  # negative: we *decrease* hint dependence
        }
    )
    # Hard bounds per feature
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "practice_completion_rate": (0.0, 1.0),
            "study_time_min": (0.0, 900.0),
            "attendance_rate": (0.0, 1.0),
            "quiz_attempts": (0.0, 25.0),
            "prereq_mastery": (0.0, 1.0),
            "hint_usage_rate": (0.0, 1.0),
        }
    )


# Ordered by expected impact — the greedy algorithm will try all and pick best
CONTROLLABLE = list(CounterfactualConfig().step_sizes.keys())


@dataclass
class SearchResult:
    """What ``greedy_search`` did for each student (rows in the order of the input)."""

    edited: pd.DataFrame  # the features after the changes
    before: np.ndarray  # the score before
    after: np.ndarray  # and after
    steps: np.ndarray  # steps taken
    changed: list[list[str]]  # the features changed, in the order they first were


def step(values: np.ndarray, feature: str, cfg: CounterfactualConfig) -> np.ndarray:
    """
    ``values`` of ``feature`` one step along, within its bounds. Rounded here, before any
    score is computed, so that the reported changes reproduce the reported score exactly
    (a tree ensemble can jump when a value is rounded across one of its splits).
    """
    lo, hi = cfg.bounds[feature]
    return np.round(np.clip(values + cfg.step_sizes[feature], lo, hi), 4)


def greedy_search(
    score: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    cfg: CounterfactualConfig | None = None,
    threshold: float | None = None,
    budget: np.ndarray | None = None,
) -> SearchResult:
    """
    Greedy hill-climbing for every row of X: at each step, try one step of every feature in
    ``cfg.step_sizes`` and keep the one that raises ``score`` most.

    A student is done when the score reaches ``threshold`` (if given; those already there
    are left alone), when ``budget`` steps have been taken (one number per student, if
    given; at most ``cfg.max_steps``), or when no single step raises the score. A feature
    that was not recorded (NaN) is left as it is: there is no value to change.
    """
    cfg = cfg or CounterfactualConfig()
    columns = list(X.columns)
    features = [f for f in cfg.step_sizes if f in columns]
    x = X.to_numpy(dtype=float).copy()
    limit = np.full(len(x), cfg.max_steps)
    if budget is not None:
        limit = np.minimum(limit, np.asarray(budget, dtype=int))

    def scores(values: np.ndarray) -> np.ndarray:
        return np.asarray(score(pd.DataFrame(values, columns=columns)), dtype=float)

    before = scores(x) if len(x) else np.empty(0)
    current, steps = before.copy(), np.zeros(len(x), dtype=int)
    changed: list[list[str]] = [[] for _ in range(len(x))]
    active = limit > 0
    if threshold is not None:
        active &= current < threshold

    while active.any():
        rows = np.flatnonzero(active)
        # Every student with every feature moved one step, scored in one call
        tries = np.repeat(x[rows][None], len(features), axis=0)
        movable = np.empty((len(features), len(rows)), dtype=bool)
        for i, f in enumerate(features):
            j = columns.index(f)
            tries[i, :, j] = step(x[rows, j], f, cfg)
            # NaN compares false: a missing value, like one at its bound, cannot move
            movable[i] = np.abs(tries[i, :, j] - x[rows, j]) >= 1e-9
        gains = np.full(movable.shape, -np.inf)
        if movable.any():
            gains[movable] = scores(tries[movable])
        best = gains.argmax(axis=0)  # the first of equals, in the order of step_sizes
        reached = gains[best, np.arange(len(rows))]
        better = reached > current[rows] + MIN_IMPROVEMENT
        active[rows[~better]] = False
        for at in np.flatnonzero(better):
            r, f = rows[at], features[best[at]]
            x[r] = tries[best[at], at]
            current[r] = reached[at]
            steps[r] += 1
            if f not in changed[r]:
                changed[r].append(f)
        active &= steps < limit
        if threshold is not None:
            active &= current < threshold

    edited = pd.DataFrame(x, columns=columns, index=X.index)
    return SearchResult(edited, before, current, steps, changed)


def generate_counterfactuals(
    model: Any, X: pd.DataFrame, cfg: CounterfactualConfig | None = None
) -> SearchResult:
    """
    For every flagged student in X, the changes that take the model's calibrated P(mastery)
    to its decision threshold, or as near as single steps can get. Students already on
    track are returned unchanged.
    """
    return greedy_search(
        lambda values: model.predict_proba(values)[:, 1],
        X,
        cfg,
        threshold=decision_threshold(model),
    )


def generate_counterfactual(
    model_pipeline,
    x_row: pd.Series,
    cfg: CounterfactualConfig | None = None,
) -> dict:
    """
    Generate a small counterfactual explanation for one student.

    Iteratively applies the single best incremental change across all
    controllable features until the prediction flips to on-track (calibrated
    P(mastery) >= the model's decision threshold) or the maximum number of
    steps is reached.

    Controllable features (and their directions):
        practice_completion_rate  ↑  (do more practice)
        study_time_min            ↑  (study longer)
        attendance_rate           ↑  (attend more sessions)
        quiz_attempts             ↑  (take more quizzes)
        prereq_mastery            ↑  (review prerequisites)
        hint_usage_rate           ↓  (rely less on hints)

    A feature that was not recorded (NaN) is left as it is: there is no value to change.

    Returns
    -------
    dict with keys: base_prob, status, edits, new_prob, delta_prob, steps_taken, threshold
    """
    threshold = decision_threshold(model_pipeline)
    found = generate_counterfactuals(model_pipeline, pd.DataFrame([x_row]), cfg)
    before, after = float(found.before[0]), float(found.after[0])
    if before >= threshold:
        status = "already_on_track"
    else:
        status = "flipped" if after >= threshold else "not_flipped"
    return {
        "base_prob": round(before, 4),
        "status": status,
        "edits": {f: float(found.edited[f].iloc[0]) for f in found.changed[0]},
        "new_prob": round(after, 4),
        "delta_prob": round(after - before, 4),
        "steps_taken": int(found.steps[0]),
        "threshold": round(threshold, 4),
    }
