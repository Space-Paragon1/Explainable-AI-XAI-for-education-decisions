"""
test_agreement.py — Measures of how alike two sets of attributions are.
"""

import numpy as np
import pytest
from scipy.stats import kendalltau

from xai_ed.agreement import (
    compare,
    mean_intervals,
    rank_agreement,
    sign_agreement,
    top_k_jaccard,
    top_k_mask,
    top_k_precision,
)


@pytest.fixture(scope="module")
def two():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 10))
    return a, a + rng.normal(size=a.shape)


def test_rank_agreement_is_scipys_tau_b_with_and_without_ties(two):
    a, b = two
    for x, y in ((a, b), (a.round(0), b.round(0))):
        expected = [kendalltau(np.abs(p), np.abs(q)).statistic for p, q in zip(x, y, strict=True)]
        np.testing.assert_allclose(rank_agreement(x, y), expected, atol=1e-12)


def test_only_size_counts_for_the_ranking_and_not_the_unit(two):
    a, _ = two
    np.testing.assert_allclose(rank_agreement(a, -0.01 * a), 1.0)
    np.testing.assert_allclose(rank_agreement(a, 1 / a), -1.0)
    assert np.isnan(rank_agreement(np.ones(4), np.arange(4))).all(), "equal sizes rank nothing"


def test_top_k_by_hand():
    a = np.array([[3.0, -2.0, 1.0, 0.5], [0.0, 0.0, 4.0, 0.0]])
    b = np.array([[3.0, 2.0, 0.1, 5.0], [1.0, 2.0, 3.0, 0.0]])
    np.testing.assert_array_equal(top_k_mask(a, 2), [[1, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_allclose(top_k_precision(a, b, 2), [0.5, 0.5])
    np.testing.assert_allclose(top_k_jaccard(a, b, 2), [1 / 3, 1 / 2])
    np.testing.assert_allclose(sign_agreement(a, b, 2), [0.5, 1.0])


def test_a_feature_without_effect_is_no_reason():
    nothing, something = np.zeros((1, 3)), np.array([[1.0, 2.0, 3.0]])
    assert not top_k_mask(nothing, 2).any()
    assert np.isnan(sign_agreement(nothing, something, 2)).all()
    assert np.isnan(top_k_jaccard(nothing, nothing, 2)).all()
    # and a reason that truly has no effect does not push the right way
    np.testing.assert_allclose(sign_agreement(something, nothing, 2), 0.0)


def test_bad_input_is_refused(two):
    a, b = two
    with pytest.raises(ValueError, match="different shapes"):
        compare(a, b[:, :5], 3)
    for k in (0, 11):
        with pytest.raises(ValueError, match="k must be between"):
            top_k_mask(a, k)


def test_intervals_surround_the_mean_and_leave_out_the_undefined():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 2, 400)
    gaps = np.where(np.arange(400) < 100, np.nan, x)
    out = mean_intervals({"x": x, "gaps": gaps}, n_boot=2000, level=0.95, seed=0)
    assert out["metrics"]["x"] == pytest.approx(x.mean())
    assert out["metrics"]["gaps"] == pytest.approx(x[100:].mean())
    for name, values in (("x", x), ("gaps", x[100:])):
        low, high = out["confidence_intervals"][name]
        half_width = 1.96 * values.std() / np.sqrt(len(values))
        assert high - low == pytest.approx(2 * half_width, rel=0.1)
        assert low < values.mean() < high
    assert "confidence_intervals" not in mean_intervals({"x": x}, 0, 0.95, 0)
