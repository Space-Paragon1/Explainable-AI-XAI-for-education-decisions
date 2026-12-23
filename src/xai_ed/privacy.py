"""
privacy.py — What a model gives away about the students it was trained on, and what privacy costs.

* **Who was in the training data?** ``membership`` plays the simplest attack: guess that a
  student was in it when the model is unusually right about them. Its ROC-AUC is 0.5 for a
  model that treats new students like old ones; a model that has memorised its students gives
  them away.
* **A formal guarantee**: ``PrivateLogisticRegression`` adds noise to the fitted weights
  (output perturbation; Chaudhuri, Monteleoni and Sarwate, 2011), so that whoever sees the
  model learns almost nothing about any one student: adding or removing one changes the chance
  of any result by a factor of at most e^ε.
* **Exports**: ``k_anonymous`` coarsens the attributes a person could be recognised by, and
  leaves out groups that stay too small, until at least k students look alike.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score

from .config import FEATURE_COLUMNS, TARGET_COLUMN
from .inference import delong_interval
from .settings import Settings

# Ranges known without looking at the students, so that scaling gives nothing away
PUBLIC_RANGES: dict[str, tuple[float, float]] = {
    "study_time_min": (0, 900),
    "practice_completion_rate": (0, 1),
    "avg_quiz_score": (0, 100),
    "quiz_attempts": (0, 25),
    "hint_usage_rate": (0, 1),
    "attendance_rate": (0, 1),
    "days_since_last_activity": (0, 30),
    "stress_index": (0, 1),
    "prereq_mastery": (0, 1),
    "device_reliability": (0, 1),
}
EPSILONS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
RECOGNISED_BY = ("gender", "first_gen", "ses_index")


# ── A model with a guarantee ──────────────────────────────────────────────────


class PrivateLogisticRegression(ClassifierMixin, BaseEstimator):
    """
    ε-differentially private logistic regression (``epsilon`` None: no noise, for comparison).

    Every student is scaled by ``PUBLIC_RANGES`` to a vector of length at most one. With the L2
    penalty λ, swapping one student then moves the weights by at most 2 / (nλ), and noise with
    density proportional to exp(−ε nλ |b| / 2) hides that. The guarantee covers the weights;
    values are filled with the middle of their range, which gives nothing away either.
    """

    def __init__(
        self, epsilon: float | None = 1.0, penalty: float = 0.01, random_state: int | None = 0
    ):
        self.epsilon = epsilon
        self.penalty = penalty
        self.random_state = random_state

    def _scaled(self, X: pd.DataFrame) -> np.ndarray:
        low, high = np.array([PUBLIC_RANGES[str(c)] for c in X.columns], dtype=float).T
        unit = np.clip(2 * (X.to_numpy(float) - low) / (high - low) - 1, -1, 1)
        rows = np.column_stack([np.nan_to_num(unit), np.ones(len(X))])
        return np.asarray(rows / np.sqrt(rows.shape[1]))

    def fit(self, X: pd.DataFrame, y: Any) -> PrivateLogisticRegression:
        Z, sign = self._scaled(X), 2.0 * np.asarray(y) - 1
        n, d = Z.shape

        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            margin = sign * (Z @ w)
            value = np.logaddexp(0, -margin).mean() + self.penalty / 2 * (w @ w)
            slope = -(Z * (sign * expit(-margin))[:, None]).mean(axis=0) + self.penalty * w
            return float(value), slope

        self.exact_ = minimize(loss, np.zeros(d), jac=True, method="L-BFGS-B", tol=1e-10).x
        self.sensitivity_ = 2 / (n * self.penalty)
        self.weights_ = self.exact_ + self._noise(np.random.default_rng(self.random_state), d)
        self.classes_ = np.array([0, 1])
        return self

    def _noise(self, rng: np.random.Generator, d: int) -> np.ndarray:
        if self.epsilon is None:
            return np.zeros(d)
        direction = rng.normal(size=d)
        length = rng.gamma(d, self.sensitivity_ / self.epsilon)
        return np.asarray(length * direction / np.linalg.norm(direction))

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._scaled(X) @ self.weights_)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)


def price_of_privacy(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    draws: int,
    seed: int,
    penalties: Sequence[float] = (0.003, 0.01, 0.03),
) -> dict[str, Any]:
    """
    Test ROC-AUC for every ε, over ``draws`` of the noise, with the penalty that does best on
    average for that ε. That choice looks at the results, so the figures are the best this
    method can do, not a private way to pick the penalty.
    """
    rng = np.random.default_rng(seed)
    exact = PrivateLogisticRegression(None, penalty=0.001).fit(X, y)
    out: dict[str, Any] = {
        "without": float(roc_auc_score(y_test, exact.decision_function(X_test))),
        "draws": draws,
        "by_epsilon": {},
    }
    models = {p: PrivateLogisticRegression(1.0, p).fit(X, y) for p in penalties}
    Z = exact._scaled(X_test)
    for eps in EPSILONS:
        best: dict[str, Any] | None = None
        for p, model in models.items():
            model.epsilon = eps
            scores = [
                roc_auc_score(y_test, Z @ (model.exact_ + model._noise(rng, Z.shape[1])))
                for _ in range(draws)
            ]
            low, mid, high = np.percentile(scores, [5, 50, 95])
            entry = {"median": float(mid), "lowest_5": float(low), "highest_5": float(high)}
            if best is None or entry["median"] > best["median"]:
                best = entry | {"penalty": p}
        out["by_epsilon"][str(eps)] = best
    return out


# ── What a model gives away ───────────────────────────────────────────────────


def membership(
    p_train: np.ndarray, y_train: np.ndarray, p_new: np.ndarray, y_new: np.ndarray, level: float
) -> dict[str, Any]:
    """How well "the model is unusually right about them" tells training students from new ones."""

    def right(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where(y == 1, p, 1 - p)

    was_in = np.r_[np.ones(len(p_train)), np.zeros(len(p_new))].astype(int)
    score = np.r_[right(p_train, y_train), right(p_new, y_new)]
    return {
        "roc_auc": float(roc_auc_score(was_in, score)),
        "interval": list(delong_interval(was_in, score, level)),
    }


# ── Exports ───────────────────────────────────────────────────────────────────


def smallest_group(df: pd.DataFrame, by: Sequence[str] = RECOGNISED_BY) -> int:
    """The k of k-anonymity: how many students share the rarest combination of attributes."""
    return int(df.groupby(list(by), observed=True, dropna=False).size().min()) if len(df) else 0


def k_anonymous(
    df: pd.DataFrame, k: int, by: Sequence[str] = RECOGNISED_BY
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    ``df`` with no combination of the attributes in ``by`` shared by fewer than ``k`` students,
    without student IDs and in random order, and a note of what that took. Numbers with many
    values become fifths, then thirds, then halves; students who still stand out are left out.
    It protects against recognising someone by these attributes only: whoever already knows a
    student's exact study times could still find the row.
    """
    out = (
        df.drop(columns="student_id", errors="ignore")
        .reset_index(drop=True)
        .sample(frac=1, random_state=0)
        .reset_index(drop=True)
    )
    numbers = [c for c in by if pd.api.types.is_float_dtype(out[c]) and out[c].nunique() > 10]
    best: tuple[int, pd.DataFrame, int] | None = None
    for parts in (5, 3, 2) if numbers else (0,):
        coarse = out.copy()
        for c in numbers:
            coarse[c] = pd.qcut(out[c], parts, duplicates="drop").astype(str)
        sizes = coarse.groupby(list(by), observed=True, dropna=False)[by[0]].transform("size")
        dropped = int((sizes < k).sum())
        if best is None or dropped < best[0]:
            best = (dropped, coarse[sizes >= k].reset_index(drop=True), parts)
        if dropped == 0:
            break
    assert best is not None
    return best[1], {
        "k": k,
        "left_out": best[0],
        "parts": best[2],
        "smallest_group": smallest_group(best[1], by),
    }


# ── The stage ─────────────────────────────────────────────────────────────────


def run_privacy(
    cfg: Settings,
    models: Mapping[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    demographics: pd.DataFrame,
) -> dict[str, Any]:
    """What every model gives away, the price of a guarantee, and how recognisable a table is."""
    y, y_test = train[TARGET_COLUMN].to_numpy(int), test[TARGET_COLUMN].to_numpy(int)
    leaks = {
        name: membership(
            m.predict_proba(train[FEATURE_COLUMNS])[:, 1], y,
            m.predict_proba(test[FEATURE_COLUMNS])[:, 1], y_test, cfg.ci_level,
        )
        for name, m in models.items()
    }  # fmt: skip
    _, exported = k_anonymous(demographics, cfg.export_k)
    return {
        "n_train": len(train),
        "n_test": len(test),
        "membership": leaks,
        "private_model": price_of_privacy(
            train[FEATURE_COLUMNS], train[TARGET_COLUMN], test[FEATURE_COLUMNS], test[TARGET_COLUMN],
            cfg.privacy_draws, cfg.random_state,
        ),
        "export": {"as_recorded": smallest_group(demographics), **exported},
    }  # fmt: skip
