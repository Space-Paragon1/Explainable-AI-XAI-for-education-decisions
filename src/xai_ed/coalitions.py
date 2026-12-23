"""
coalitions.py — Exact Shapley values for any model, with any meaning of "unknown".

With ten features there are 1,024 sets of features a student's prediction can be based on.
That is few enough to evaluate them all, so nothing here is approximated by sampling sets.
``v(S)`` is the model's average output when only the features in S are known, and two
definitions of "the others are unknown" answer two different questions:

- *interventional* (``marginal_values``): the unknown values come from background students,
  whatever the known ones are. What does the **model** do with this feature?
- *conditional* (``conditional_values``): the unknown values are drawn as they occur among
  students who share the known ones. What does this feature **tell us** about the student?
  A feature the model ignores still gets credit when it goes together with one it uses.

The conditional distribution is a Gaussian copula (Aas, Jullum & Løland, 2021): every
feature keeps its own distribution, and their dependence is that of a normal distribution.

From the same ``v`` follow the Shapley values (``shapley_values``) and the Shapley
interaction values (``interaction_values``), which split them into each feature's own effect
and what pairs of features do together.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

Output = Callable[[pd.DataFrame], np.ndarray]
MAX_FEATURES = 14  # 16,384 sets


def coalitions(d: int) -> np.ndarray:
    """Every set of ``d`` features as a row of booleans; row i holds the bits of i."""
    if not 1 <= d <= MAX_FEATURES:
        raise ValueError(f"exact Shapley values need 1 to {MAX_FEATURES} features, not {d}")
    return (np.arange(2**d)[:, None] >> np.arange(d)) & 1 == 1


def shapley_values(v: np.ndarray) -> np.ndarray:
    """``v`` (students × sets, in the order of ``coalitions``) → Shapley values per feature."""
    sets, d = coalitions(int(np.log2(v.shape[1]))), int(np.log2(v.shape[1]))
    size = sets.sum(axis=1)
    joins = np.array([factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)])
    weights = np.where(sets, joins[np.maximum(size - 1, 0)][:, None], 0.0)
    weights -= np.where(sets, 0.0, joins[np.minimum(size, d - 1)][:, None])
    return v @ weights


def interaction_values(v: np.ndarray) -> np.ndarray:
    """
    Shapley interaction values (students × features × features), as SHAP defines them: the
    effect of a pair is split equally between its two cells, and the diagonal holds what is
    left of each feature's Shapley value. So every row adds up to a Shapley value.
    """
    sets, d = coalitions(int(np.log2(v.shape[1]))), int(np.log2(v.shape[1]))
    phi = shapley_values(v)
    out = np.zeros((len(v), d, d))
    if d > 1:
        size = sets.sum(axis=1)
        w = np.array(
            [factorial(s) * factorial(d - s - 2) / (2 * factorial(d - 1)) for s in range(d - 1)]
        )
        for i in range(d):
            for j in range(i + 1, d):
                others = size - sets[:, i] - sets[:, j]
                sign = np.where(sets[:, i] == sets[:, j], 1.0, -1.0)
                out[:, i, j] = out[:, j, i] = v @ (sign * w[others])
    out[:, range(d), range(d)] = phi - out.sum(axis=2)
    return out


# ── What the model says when only some features are known ─────────────────────


def _evaluate(
    output: Output,
    columns: list[str],
    n: int,
    n_draws: int,
    fill: Callable[[np.ndarray], np.ndarray],
    chunk_rows: int,
) -> np.ndarray:
    """v for every set; ``fill(known)`` gives the students' completed rows for one of them."""
    sets = coalitions(len(columns))
    v = np.empty((n, len(sets)))
    step = max(1, chunk_rows // (n * n_draws))
    for s in range(0, len(sets), step):
        rows = np.concatenate([fill(known) for known in sets[s : s + step]])
        scores = np.asarray(output(pd.DataFrame(rows, columns=columns)), dtype=float)
        v[:, s : s + step] = scores.reshape(-1, n, n_draws).mean(axis=2).T
    return v


def marginal_values(
    output: Output, X: pd.DataFrame, background: pd.DataFrame, chunk_rows: int = 100_000
) -> np.ndarray:
    """v(S) with the unknown features taken from every background student in turn."""
    x, b = X.to_numpy(float), background[list(X.columns)].to_numpy(float)

    def fill(known: np.ndarray) -> np.ndarray:
        return np.where(known, x[:, None, :], b[None, :, :]).reshape(-1, x.shape[1])

    return _evaluate(output, list(X.columns), len(x), len(b), fill, chunk_rows)


@dataclass(frozen=True)
class Copula:
    """Each feature's own distribution, tied together by a normal distribution's correlation."""

    columns: list[str]
    sorted_values: np.ndarray  # (students × features), each column sorted
    correlation: np.ndarray

    @classmethod
    def fit(cls, X: pd.DataFrame, shrink: float = 1e-3) -> Copula:
        x = X.to_numpy(float)
        if np.isnan(x).any():
            raise ValueError("the copula needs complete records")
        z = norm.ppf((rankdata(x, axis=0) - 0.5) / len(x))
        with np.errstate(invalid="ignore"):
            r = np.nan_to_num(np.corrcoef(z, rowvar=False))  # a constant column: no relation
        r = (1 - shrink) * np.atleast_2d(r)
        np.fill_diagonal(r, 1.0)
        return cls(list(X.columns), np.sort(x, axis=0), r)

    def to_normal(self, x: np.ndarray) -> np.ndarray:
        n = len(self.sorted_values)
        out = np.empty(x.shape)
        for j, s in enumerate(self.sorted_values.T):
            middle = (
                np.searchsorted(s, x[:, j], "left") + np.searchsorted(s, x[:, j], "right")
            ) / 2
            out[:, j] = norm.ppf(np.clip(middle / n, 0.5 / n, 1 - 0.5 / n))
        return out

    def from_normal(self, z: np.ndarray, j: int) -> np.ndarray:
        n = len(self.sorted_values)
        at = np.minimum((norm.cdf(z) * n).astype(int), n - 1)
        return self.sorted_values[at, j]

    def draw(self, x: np.ndarray, known: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """
        Complete each row of ``x`` once per row of ``noise`` (standard normal, draws ×
        features): its known features kept, the others drawn given those.
        """
        out = np.repeat(x[:, None, :], len(noise), axis=1)
        u, k = np.flatnonzero(~known), np.flatnonzero(known)
        if not len(u):
            return out
        r = self.correlation
        mean, cov = np.zeros((len(x), len(u))), r[np.ix_(u, u)]
        if len(k):
            slope = np.linalg.solve(r[np.ix_(k, k)], r[np.ix_(k, u)])
            mean = self.to_normal(x)[:, k] @ slope
            cov = cov - r[np.ix_(u, k)] @ slope
        root = np.linalg.cholesky(cov + 1e-10 * np.eye(len(u)))
        z = mean[:, None, :] + (noise[:, u] @ root.T)[None]
        for i, j in enumerate(u):
            out[:, :, j] = self.from_normal(z[:, :, i], int(j))
        return out


def conditional_values(
    output: Output,
    X: pd.DataFrame,
    copula: Copula,
    n_draws: int = 100,
    seed: int = 0,
    chunk_rows: int = 100_000,
) -> np.ndarray:
    """
    v(S) with the unknown features drawn from ``copula`` given the known ones. The same
    noise serves every set and student, so sampling error largely cancels in differences.
    """
    x = X[copula.columns].to_numpy(float)
    half = np.random.default_rng(seed).standard_normal(((n_draws + 1) // 2, x.shape[1]))
    noise = np.concatenate([half, -half])[:n_draws]  # antithetic pairs

    def fill(known: np.ndarray) -> np.ndarray:
        return copula.draw(x, known, noise).reshape(-1, x.shape[1])

    return _evaluate(output, copula.columns, len(x), n_draws, fill, chunk_rows)
