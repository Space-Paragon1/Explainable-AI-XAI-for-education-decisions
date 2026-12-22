"""
agreement.py — How alike are two sets of feature attributions?

Every function compares two (students × features) matrices row by row and returns one
number per student. The same measures answer three questions, depending on what the second
matrix is:

- the simulator's true effects: is the explanation *right*? (``xai_ed.groundtruth``)
- another method's attributions: do SHAP and LIME tell a student the same story? This is
  the "disagreement problem" (Krishna et al., 2022).
- the same method on a refitted model: is the explanation *stable*?

Magnitudes are never compared across matrices, only order, membership and sign, because
methods report in different units (SHAP in log-odds, LIME in probability).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import combinations
from typing import Any

import numpy as np

Matrix = Any  # anything np.asarray turns into (n_students, n_features)


def _pair(a: Matrix, b: Matrix) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.atleast_2d(np.asarray(a, dtype=float)), np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape != b.shape:
        raise ValueError(f"attributions of different shapes: {a.shape} and {b.shape}")
    return a, b


def rank_agreement(a: Matrix, b: Matrix) -> np.ndarray:
    """
    Kendall's τ-b between the features' importances |a| and |b|, per student.

    Take any two features: τ is the share of such pairs both matrices put in the same
    order, minus the share they put in opposite orders. 1 is the same ranking, 0 no
    relation, −1 the reverse. Ties are corrected for (τ-b); a row whose importances are all
    equal ranks nothing and gives NaN.
    """
    a, b = _pair(a, b)
    i, j = np.array(list(combinations(range(a.shape[1]), 2)), dtype=int).reshape(-1, 2).T
    order_a = np.sign(np.abs(a[:, i]) - np.abs(a[:, j]))
    order_b = np.sign(np.abs(b[:, i]) - np.abs(b[:, j]))
    untied = np.sqrt((order_a != 0).sum(axis=1) * (order_b != 0).sum(axis=1).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (order_a * order_b).sum(axis=1) / untied


def top_k_mask(a: Matrix, k: int) -> np.ndarray:
    """
    Which features are among each row's ``k`` largest by absolute value. A feature with an
    attribution of exactly zero is never a reason, so a row can have fewer than ``k``.
    """
    size = np.abs(np.atleast_2d(np.asarray(a, dtype=float)))
    if not 1 <= k <= size.shape[1]:
        raise ValueError(f"k must be between 1 and {size.shape[1]}, not {k}")
    top = np.argsort(-size, axis=1, kind="stable")[:, :k]
    mask = np.zeros(size.shape, dtype=bool)
    np.put_along_axis(mask, top, True, axis=1)
    return mask & (size > 0)


def top_k_precision(a: Matrix, b: Matrix, k: int) -> np.ndarray:
    """
    The share of ``k`` places in a's top k that b's top k also holds, per student.
    A place left empty (fewer than ``k`` non-zero attributions) counts as missed.
    """
    a, b = _pair(a, b)
    return (top_k_mask(a, k) & top_k_mask(b, k)).sum(axis=1) / k


def top_k_jaccard(a: Matrix, b: Matrix, k: int) -> np.ndarray:
    """Features in both top-k sets over features in either, per student (NaN if both are empty)."""
    a, b = _pair(a, b)
    ta, tb = top_k_mask(a, k), top_k_mask(b, k)
    with np.errstate(invalid="ignore"):
        return (ta & tb).sum(axis=1) / (ta | tb).sum(axis=1)


def sign_agreement(a: Matrix, b: Matrix, k: int) -> np.ndarray:
    """
    Of a's top-k features, the share that push the same way in b, per student. A feature
    b gives exactly zero does not push the same way. NaN when a names no feature.
    """
    a, b = _pair(a, b)
    top = top_k_mask(a, k)
    with np.errstate(invalid="ignore"):
        return (top & (np.sign(a) == np.sign(b))).sum(axis=1) / top.sum(axis=1)


def compare(a: Matrix, b: Matrix, k: int) -> dict[str, np.ndarray]:
    """Rank agreement, top-k Jaccard and sign agreement of two methods, per student."""
    return {
        "rank_agreement": rank_agreement(a, b),
        "top_k_jaccard": top_k_jaccard(a, b, k),
        "sign_agreement": sign_agreement(a, b, k),
    }


def mean_intervals(
    per_student: Mapping[str, np.ndarray], n_boot: int, level: float, seed: int
) -> dict[str, Any]:
    """
    The mean over students of each measure, with a percentile bootstrap interval. Students
    are resampled together, so the measures share their resamples. A student for whom a
    measure is undefined (NaN) is left out of that measure.
    """
    values = {name: np.asarray(v, dtype=float) for name, v in per_student.items()}

    def means(weights: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name, v in values.items():
            known = np.isfinite(v)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = weights[:, known] @ v[known] / weights[:, known].sum(axis=1)
        return out

    return weighted_intervals(means, len(next(iter(values.values()))), n_boot, level, seed)


def weighted_intervals(
    measures: Callable[[np.ndarray], dict[str, np.ndarray]],
    n: int,
    n_boot: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    """
    Measures of ``n`` students with percentile bootstrap intervals (none if ``n_boot`` is 0).

    ``measures`` takes a (resamples × n) matrix of how often each student is drawn and
    returns one value per resample for every measure; a row of ones is the data itself.
    """
    out: dict[str, Any] = {
        "metrics": {m: float(v[0]) for m, v in measures(np.ones((1, n))).items()}
    }
    if n_boot > 0:
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), n_boot)
        tail = (1.0 - level) / 2.0
        out["confidence_intervals"] = {
            m: [float(q) for q in np.nanquantile(v, [tail, 1.0 - tail])]
            for m, v in measures(counts.astype(float)).items()
        }
    return out
