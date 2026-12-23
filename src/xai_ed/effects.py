"""
effects.py — Reasons in groups, and how a prediction changes with one feature.

*Groups.* Ten numbers are many to read at once. ``group_attributions`` adds the attributions
of what the student does, what the student knows and the circumstances they study in. For a
model with at most pairwise interactions these sums are exactly the Shapley values of a game
in which each group is one player.

*Curves.* All in the model's log-odds, for one feature at a time:

- ICE (``ice_curves``): each student's prediction as the feature runs over its range while
  their other values stay put. Its mean over the students is the partial dependence (PDP).
- ALE (``accumulated_effects``): the average *change* of the prediction between neighbouring
  values, over students who really have about that value, added up. Unlike the PDP it never
  asks the model about combinations that do not occur (much practice, no study time).

Both work for any function of the features, so on simulated data the curves of the truth are
drawn with the same code, and ``curve_error`` says how far a model's curve is from it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

Output = Callable[[pd.DataFrame], np.ndarray]

REASON_GROUPS: dict[str, tuple[str, ...]] = {
    "What the student does": (
        "study_time_min",
        "practice_completion_rate",
        "quiz_attempts",
        "hint_usage_rate",
        "attendance_rate",
        "days_since_last_activity",
    ),
    "What the student knows": ("avg_quiz_score", "prereq_mastery"),
    "Circumstances": ("stress_index", "device_reliability"),
}


def group_attributions(values: Any, feature_names: Sequence[str]) -> pd.DataFrame:
    """Attributions (students × features) added up within each of ``REASON_GROUPS``."""
    frame = pd.DataFrame(
        np.atleast_2d(np.asarray(values, dtype=float)), columns=list(feature_names)
    )
    grouped = {f for fs in REASON_GROUPS.values() for f in fs}
    if left_out := set(feature_names) - grouped:
        raise ValueError(f"features in no group: {sorted(left_out)}")
    return pd.DataFrame(
        {g: frame[[f for f in fs if f in frame]].sum(axis=1) for g, fs in REASON_GROUPS.items()}
    )


def feature_grid(values: Any, n_points: int = 20) -> np.ndarray:
    """Up to ``n_points`` values at even steps through the ranking of the recorded ones."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        raise ValueError("no recorded values")
    return np.unique(np.quantile(v, np.linspace(0.025, 0.975, n_points), method="nearest"))


def ice_curves(output: Output, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """Each student's output with ``feature`` set to each value of ``grid`` (students × grid)."""
    many = pd.concat([X] * len(grid), ignore_index=True)
    many[feature] = np.repeat(np.asarray(grid, dtype=float), len(X))
    return np.asarray(output(many), dtype=float).reshape(len(grid), len(X)).T


def accumulated_effects(
    output: Output, X: pd.DataFrame, feature: str, grid: np.ndarray
) -> np.ndarray:
    """
    The accumulated local effect at each value of ``grid``, starting from 0 at the first.
    Between two neighbouring values, the mean change over the students who lie between them;
    an interval nobody lies in adds nothing.
    """
    grid = np.asarray(grid, dtype=float)
    value = X[feature].to_numpy(float)
    known = np.isfinite(value)
    X, value = X[known], value[known]
    interval = np.clip(np.searchsorted(grid, value, side="left") - 1, 0, len(grid) - 2)
    if len(grid) < 2:
        return np.zeros(len(grid))
    low, high = X.copy(), X.copy()
    low[feature], high[feature] = grid[interval], grid[interval + 1]
    change = np.asarray(output(high), dtype=float) - np.asarray(output(low), dtype=float)
    counts = np.bincount(interval, minlength=len(grid) - 1)
    sums = np.bincount(interval, weights=change, minlength=len(grid) - 1)
    return np.concatenate([[0.0], np.cumsum(sums / np.maximum(counts, 1))])


def centred(curve: np.ndarray) -> np.ndarray:
    """A curve minus its mean: only its shape can be compared with another's."""
    return np.asarray(curve, dtype=float) - np.mean(curve)


def curve_error(curve: np.ndarray, truth: np.ndarray) -> float:
    """Root mean squared distance between two centred curves, in log-odds."""
    return float(np.sqrt(np.mean((centred(curve) - centred(truth)) ** 2)))


def effect_curves(
    output: Output, X: pd.DataFrame, features: Sequence[str], n_points: int = 20
) -> dict[str, dict[str, list[float]]]:
    """
    For every feature: the ``grid``, the ``pdp`` and ``ale`` on it (centred), and the
    ``ice_low`` and ``ice_high`` between which the middle 80% of the students' own curves
    lie, each measured from its own average.
    """
    out = {}
    for f in features:
        grid = feature_grid(X[f], n_points)
        ice = ice_curves(output, X, f, grid)
        shape = ice - ice.mean(axis=1, keepdims=True)
        low, high = np.quantile(shape, [0.1, 0.9], axis=0)
        curves = {
            "grid": grid,
            "pdp": centred(ice.mean(axis=0)),
            "ale": centred(accumulated_effects(output, X, f, grid)),
            "ice_low": low,
            "ice_high": high,
        }
        out[f] = {k: [float(v) for v in c] for k, c in curves.items()}
    return out
