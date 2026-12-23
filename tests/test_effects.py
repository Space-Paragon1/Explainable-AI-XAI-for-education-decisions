"""
test_effects.py — Grouped reasons and effect curves on functions whose answers are known.
"""

import numpy as np
import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS
from xai_ed.effects import (
    REASON_GROUPS,
    accumulated_effects,
    centred,
    curve_error,
    effect_curves,
    feature_grid,
    group_attributions,
    ice_curves,
)


def test_every_feature_is_in_one_group():
    grouped = [f for fs in REASON_GROUPS.values() for f in fs]
    assert sorted(grouped) == sorted(FEATURE_COLUMNS)


def test_groups_add_up():
    values = np.arange(20.0).reshape(2, 10)
    groups = group_attributions(values, FEATURE_COLUMNS)
    assert groups.sum(axis=1).tolist() == values.sum(axis=1).tolist()
    with pytest.raises(ValueError, match="in no group"):
        group_attributions(np.ones((1, 1)), ["shoe_size"])


@pytest.fixture(scope="module")
def related_pair():
    """b is nearly a copy of a: some combinations never occur."""
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, 3000)
    return pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.02, 3000)})


def test_curves_of_a_sum_are_its_terms(related_pair):
    grid = feature_grid(related_pair["a"])
    ice = ice_curves(lambda F: (F["a"] ** 2 + F["b"]).to_numpy(), related_pair, "a", grid)
    assert ice.shape == (3000, len(grid))
    assert curve_error(ice.mean(axis=0), grid**2) < 1e-9
    ale = accumulated_effects(lambda F: (F["a"] ** 2 + F["b"]).to_numpy(), related_pair, "a", grid)
    assert curve_error(ale, grid**2) < 1e-9 and ale[0] == 0


def test_ale_ignores_what_the_model_says_where_nobody_is(related_pair):
    """The model is absurd where a and b disagree. Nobody is there; only the PDP notices."""

    def absurd(F):
        return np.where(np.abs(F["a"] - F["b"]) > 0.2, 50.0 * F["a"], F["a"])

    grid = feature_grid(related_pair["a"])
    pdp = ice_curves(absurd, related_pair, "a", grid).mean(axis=0)
    ale = accumulated_effects(absurd, related_pair, "a", grid)
    assert curve_error(ale, grid) < 0.01
    assert curve_error(pdp, grid) > 1


def test_the_grid_holds_recorded_values_only():
    grid = feature_grid([3, 1, np.nan, 2, 2, 2], n_points=50)
    assert grid.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        feature_grid([np.nan])


def test_effect_curves_skip_gaps_and_constants(related_pair):
    X = related_pair.iloc[:200].copy()
    X.loc[X.index[:50], "a"] = np.nan
    X["b"] = 1.0
    curves = effect_curves(lambda F: F["a"].fillna(0).to_numpy() * 2, X, ["a", "b"])
    assert np.ptp(curves["a"]["ale"]) == pytest.approx(2 * np.ptp(curves["a"]["grid"]))
    assert curves["b"]["ale"] == [0.0]
    assert centred([1, 3]).tolist() == [-1, 1]
