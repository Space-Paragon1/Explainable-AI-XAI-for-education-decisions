"""
conformal.py — Prediction sets with a coverage guarantee, and when to refer to a human.

A calibrated probability says how likely mastery is. A conformal prediction set adds
how sure the model can be about each student. At level 1 − α the set holds every outcome
the model cannot rule out:

* ``{at-risk}`` or ``{on-track}``: the model can decide;
* ``{at-risk, on-track}``: it cannot tell at this level, so an advisor should decide.
  These students form one band of P(mastery), the **refer-to-a-human band**;
* ``{}`` (only at large α): both outcomes look unusual; also referred.

The sets are **class-conditional** (Mondrian; Vovk et al., 2005): each outcome gets its
own quantile, so that at-risk students — the minority the system exists for — are covered
at 1 − α on their own, not just on average with everyone else. Nonconformity scores are
P(mastery) for at-risk students and 1 − P(mastery) for on-track students.

Calibration scores are the model's **out-of-fold** training predictions, already kept by
``CalibratedModel`` for its threshold, so no training data is set aside; test students are
scored by the model refitted on all training data. That is a cross-validation variant of
split conformal (cross-conformal, Vovk, 2015; CV+, Barber et al., 2021): the finite-sample
guarantee holds only approximately (CV+ is bounded at 1 − 2α), so the evaluate stage
measures coverage on the test set, per outcome and with confidence intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

AT_RISK, ON_TRACK = "at-risk", "on-track"


def conformal_quantile(scores: Any, alpha: float) -> float:
    """
    The ⌈(n + 1)(1 − α)⌉-th smallest score: an outcome whose score is at most this is
    kept in the set. Infinite when there are too few scores to reach the level.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1.0 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


@dataclass(frozen=True)
class ConformalRule:
    """
    Class-conditional conformal sets for one model at level 1 − ``alpha``.

    at-risk is in the set when P(mastery) <= ``q_at_risk``;
    on-track is in the set when P(mastery) >= 1 - ``q_on_track``.
    """

    alpha: float
    q_at_risk: float
    q_on_track: float
    n_at_risk: int
    n_on_track: int

    @property
    def level(self) -> float:
        return 1.0 - self.alpha

    @property
    def on_track_from(self) -> float:
        """Smallest P(mastery) at which on-track is still plausible."""
        return 1.0 - self.q_on_track

    @property
    def band(self) -> tuple[float, float] | None:
        """P(mastery) range where both outcomes are plausible (refer to a human)."""
        lo, hi = max(self.on_track_from, 0.0), min(self.q_at_risk, 1.0)
        return (lo, hi) if lo <= hi else None

    def contains(self, p: Any) -> tuple[np.ndarray, np.ndarray]:
        """(at-risk in the set, on-track in the set) for each probability in ``p``."""
        p = np.asarray(p, dtype=float)
        return p <= self.q_at_risk, p >= self.on_track_from

    def prediction_set(self, p: float) -> list[str]:
        at_risk, on_track = self.contains(np.array([p]))
        return [o for o, inside in ((AT_RISK, at_risk[0]), (ON_TRACK, on_track[0])) if inside]

    def refer(self, p: Any) -> np.ndarray:
        """True where the set is not a single outcome."""
        at_risk, on_track = self.contains(p)
        return at_risk == on_track

    def for_student(self, p: float) -> dict[str, Any]:
        """One student's set and referral, as the API and the reports show them."""
        band = self.band
        return {
            "level": round(self.level, 4),
            "prediction_set": self.prediction_set(p),
            "refer_to_human": bool(self.refer(np.array([p]))[0]),
            "refer_band": [round(b, 4) for b in band] if band else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready: an infinite quantile (the outcome is always kept) becomes None."""
        out: dict[str, Any] = {
            k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in asdict(self).items()
        }
        band = self.band
        out["level"] = self.level
        out["band"] = list(band) if band else None
        return out


def fit_conformal(p_mastery: Any, y: Any, alpha: float) -> ConformalRule:
    """Calibrate class-conditional sets on held-out probabilities and labels (1 = on track)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    p = np.asarray(p_mastery, dtype=float)
    yy = np.asarray(y).astype(int)
    at_risk, on_track = p[yy == 0], p[yy == 1]
    return ConformalRule(
        alpha=float(alpha),
        q_at_risk=conformal_quantile(at_risk, alpha),
        q_on_track=conformal_quantile(1.0 - on_track, alpha),
        n_at_risk=len(at_risk),
        n_on_track=len(on_track),
    )


def conformal_rule(model: Any, alpha: float) -> ConformalRule:
    """The rule for a ``CalibratedModel``, from its out-of-fold training predictions."""
    if not hasattr(model, "oof_p_mastery_"):
        raise ValueError("Conformal sets need a CalibratedModel with out-of-fold predictions.")
    return fit_conformal(model.oof_p_mastery_, model.oof_y_, alpha)


def set_metrics(y: Any, p: Any, rule: ConformalRule) -> dict[str, float]:
    """
    How the sets behave on labelled students: coverage overall and per outcome, the
    share referred (set not a single outcome), and how often a single-outcome set is right.
    """
    yy = np.asarray(y).astype(int)
    at_risk, on_track = rule.contains(p)
    covered = np.where(yy == 1, on_track, at_risk)
    decided = at_risk != on_track
    with np.errstate(invalid="ignore"):
        return {
            "coverage": float(covered.mean()),
            "coverage_at_risk": float(covered[yy == 0].mean()) if (yy == 0).any() else np.nan,
            "coverage_on_track": float(covered[yy == 1].mean()) if (yy == 1).any() else np.nan,
            "refer_rate": float((~decided).mean()),
            "empty_rate": float((~at_risk & ~on_track).mean()),
            "decided_accuracy": float(covered[decided].mean()) if decided.any() else np.nan,
            "mean_set_size": float((at_risk.astype(int) + on_track.astype(int)).mean()),
        }


def coverage_curve(model: Any, y: Any, p: Any, alphas: Sequence[float]) -> list[dict[str, Any]]:
    """For each α: the band, the share referred and the coverage per outcome on (y, p)."""
    rows = []
    for a in alphas:
        rule = conformal_rule(model, a)
        m = set_metrics(y, p, rule)
        band = rule.band
        rows.append(
            {
                "alpha": float(a),
                "band": list(band) if band else None,
                "refer_rate": m["refer_rate"],
                "coverage_at_risk": m["coverage_at_risk"],
                "coverage_on_track": m["coverage_on_track"],
            }
        )
    return rows
