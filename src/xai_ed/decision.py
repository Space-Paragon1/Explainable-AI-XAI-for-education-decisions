"""
decision.py — One decision rule for every part of XAI-ED.

Models predict the probability of mastery (1 = on track). A student is flagged
at risk when that probability is below the model's threshold. Calibrated models
carry their own threshold (``threshold_``); plain sklearn pipelines fall back to 0.5.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

DEFAULT_THRESHOLD = 0.5


class ProbabilisticClassifier(Protocol):
    """Anything with ``predict_proba``: a ``CalibratedModel`` or a sklearn pipeline."""

    def predict_proba(self, X: Any) -> Any: ...


def decision_threshold(model: object) -> float:
    t = getattr(model, "threshold_", None)
    if isinstance(t, (int, float, np.floating)) and not isinstance(t, bool):
        return float(t)
    return DEFAULT_THRESHOLD


def mastery_proba(model: ProbabilisticClassifier, X: Any) -> np.ndarray:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def predict_on_track(
    model: ProbabilisticClassifier, X: Any, proba: np.ndarray | None = None
) -> np.ndarray:
    """1 = on track, 0 = flagged at risk."""
    p = mastery_proba(model, X) if proba is None else np.asarray(proba, dtype=float)
    return (p >= decision_threshold(model)).astype(int)
