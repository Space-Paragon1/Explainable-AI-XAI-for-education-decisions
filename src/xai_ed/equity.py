"""
equity.py — Who is missed, who is flagged without need, and what can be done about it.

A flag offers a student support, so two things can go wrong:

* **missed support**: a student who is at risk is not flagged, P(not flagged | at risk);
* **stigma**: a student who is on track is flagged, P(flagged | on track).

A gap is the difference between the groups treated worst and best. The larger of the two gaps
is the *equalized-odds gap*. Chance alone produces a gap, more so with many small groups, so
every gap comes with the gap expected if group membership did not matter.

The error rates of groups that differ in how often they are at risk cannot all be equal while
the probabilities stay calibrated, not even for a perfect model (Kleinberg et al., 2017;
Chouldechova, 2017). On simulated students the size of that built-in gap is known: it is the
one the true probabilities have.

Three ways to narrow a gap, each from a different place in the pipeline:

* ``reweighing`` (Kamiran and Calders, 2012): training weights that make group and outcome
  independent;
* ``exponentiated_gradient`` (Agarwal et al., 2018): a set of models trained so that their
  average keeps the error rates of the groups together;
* ``group_thresholds`` (after Hardt et al., 2016): one threshold per group, each reaching the
  same share of at-risk students.

Only the last one needs to know a student's group when it decides.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .policy import recall_threshold

HARMS = ("missed_support", "stigma")
HARM_LABELS = {"missed_support": "Missed support", "stigma": "Flagged without need"}
MIN_GROUP = 30  # students a rate must rest on before it is judged

GENDER_LABELS = {0: "Female", 1: "Male", 2: "Non-binary"}
FIRST_GEN_LABELS = {0: "Continuing", 1: "First-gen"}
SES_LABELS = ("Low SES", "Middle SES", "High SES")
INTERSECTION = "ses_first_gen_gender"
AXIS_LABELS = {
    "ses_index": "Socioeconomic status",
    "first_gen": "First-generation",
    "gender": "Gender",
    INTERSECTION: "SES × first-gen × gender",
}


# ── Groups ────────────────────────────────────────────────────────────────────


def ses_cuts(ses: pd.Series) -> np.ndarray:
    """The two values that cut the (training) students into thirds."""
    return np.quantile(ses.to_numpy(float), [1 / 3, 2 / 3])


def group_labels(demographics: pd.DataFrame, cuts: np.ndarray) -> pd.DataFrame:
    """Each student's group on every axis, and their combination, as readable labels."""
    ses = np.array(SES_LABELS)[np.searchsorted(cuts, demographics["ses_index"].to_numpy(float))]
    first = demographics["first_gen"].map(FIRST_GEN_LABELS).to_numpy(str)
    gender = demographics["gender"].map(GENDER_LABELS).to_numpy(str)
    out = pd.DataFrame(
        {"ses_index": ses, "first_gen": first, "gender": gender}, index=demographics.index
    )
    out[INTERSECTION] = [f"{s}, {f}, {g}" for s, f, g in zip(ses, first, gender, strict=True)]
    return out


# ── The two harms ─────────────────────────────────────────────────────────────


def _harm(name: str, y: np.ndarray, flagged: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Who can suffer this harm, and whether they do."""
    if name == "missed_support":
        return y == 0, 1.0 - flagged
    return y == 1, flagged.astype(float)


def harm_rates(
    y: np.ndarray, flagged: np.ndarray, groups: np.ndarray, min_group: int = MIN_GROUP
) -> dict[str, dict[str, Any]]:
    """
    Both harms for every group; ``None`` where fewer than ``min_group`` students could
    suffer it. ``y`` is 1 for on track; ``flagged`` is 0 or 1.
    """
    y, flagged = np.asarray(y).astype(int), np.asarray(flagged, dtype=float)
    out: dict[str, dict[str, Any]] = {}
    for g in sorted(set(groups)):
        own = groups == g
        row: dict[str, Any] = {
            "n": int(own.sum()),
            "at_risk_rate": float(1 - y[own].mean()),
            "flag_rate": float(flagged[own].mean()),
        }
        for harm in HARMS:
            can, does = _harm(harm, y, flagged)
            n = int((own & can).sum())
            row[f"n_{harm}"] = n
            row[harm] = float(does[own & can].mean()) if n >= min_group else None
        out[str(g)] = row
    return out


def gap(rates: Mapping[str, Mapping[str, Any]], harm: str) -> dict[str, Any] | None:
    """The worst group minus the best, among the groups large enough to judge."""
    judged = {g: r[harm] for g, r in rates.items() if r[harm] is not None}
    if len(judged) < 2:
        return None
    worst, best = max(judged, key=judged.__getitem__), min(judged, key=judged.__getitem__)
    return {
        "gap": judged[worst] - judged[best],
        "worst": worst,
        "best": best,
        "groups_judged": len(judged),
        "groups": len(rates),
    }


def gap_inference(
    y: np.ndarray,
    flagged: np.ndarray,
    groups: np.ndarray,
    harm: str,
    n_draws: int,
    level: float,
    seed: int,
    min_group: int = MIN_GROUP,
) -> dict[str, Any]:
    """
    An interval for a gap, and what chance alone would make of it.

    The interval resamples students within their group. ``by_chance`` is the average gap when
    the same decisions are dealt out regardless of group, and ``p_value`` the share of such
    deals with a gap at least as large.
    """
    can, does = _harm(harm, np.asarray(y).astype(int), np.asarray(flagged, dtype=float))
    names = [g for g in sorted(set(groups)) if (can & (groups == g)).sum() >= min_group]
    if len(names) < 2:
        return {}
    size = np.array([(can & (groups == g)).sum() for g in names])
    hit = np.array([does[can & (groups == g)].sum() for g in names]).astype(int)
    rng = np.random.default_rng(seed)
    resampled = rng.binomial(size, hit / size, size=(n_draws, len(names))) / size
    dealt = rng.multivariate_hypergeometric(size, int(hit.sum()), size=n_draws) / size
    tail = 100 * (1 - level) / 2
    lower, upper = np.percentile(np.ptp(resampled, axis=1), [tail, 100 - tail])
    chance = np.ptp(dealt, axis=1)
    observed = np.ptp(hit / size)
    return {
        "interval": [float(lower), float(upper)],
        "by_chance": float(chance.mean()),
        "p_value": float((1 + np.sum(chance >= observed - 1e-12)) / (n_draws + 1)),
    }


def equalized_odds_gap(y: np.ndarray, flagged: np.ndarray, groups: np.ndarray) -> float:
    """The larger of the two gaps."""
    rates = harm_rates(y, flagged, groups)
    found = [g["gap"] for g in (gap(rates, h) for h in HARMS) if g is not None]
    return float(max(found)) if found else float("nan")


def mean_harm(y: np.ndarray, flagged: np.ndarray) -> float:
    """The average of the two harms over all students (one minus the balanced accuracy)."""
    y, flagged = np.asarray(y).astype(int), np.asarray(flagged, dtype=float)
    return float(((1 - flagged[y == 0]).mean() + flagged[y == 1].mean()) / 2)


def calibration_by_group(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, z: float = 1.96
) -> dict[str, dict[str, Any]]:
    """
    Predicted minus actual share on track, per group. Below zero: the model underrates the
    group. The interval is the normal one for the mean of p − y.
    """
    out = {}
    for g in sorted(set(groups)):
        error = p[groups == g] - y[groups == g]
        half = z * error.std(ddof=1) / np.sqrt(len(error)) if len(error) > 1 else np.inf
        mean = float(error.mean())
        out[str(g)] = {"error": mean, "interval": [mean - float(half), mean + float(half)]}
    return out


# ── Proxies ───────────────────────────────────────────────────────────────────


def proxy_audit(X: pd.DataFrame, member: np.ndarray, seed: int, folds: int = 5) -> dict[str, Any]:
    """
    How well the recorded features tell who belongs to a group (0/1 ``member``): the
    out-of-fold ROC-AUC of a logistic regression on all of them, and of each one alone
    (0.5: they say nothing). A model that never sees the group can still act on it when
    this is high.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .inference import delong_interval

    filled = X.fillna(X.median())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    p = cross_val_predict(model, filled, member, cv=cv, method="predict_proba")[:, 1]
    alone = {}
    for f in X.columns:
        a = float(roc_auc_score(member, filled[f]))
        alone[str(f)] = max(a, 1 - a)
    return {
        "roc_auc": float(roc_auc_score(member, p)),
        "interval": list(delong_interval(member, p)),
        "each_feature": dict(sorted(alone.items(), key=lambda kv: -kv[1])),
    }


def attribution_gap(phi: pd.DataFrame, member: np.ndarray, z: float = 1.96) -> dict[str, Any]:
    """
    Why a model rates one group lower: the mean attribution of each feature in the group minus
    the mean outside it. They add up to the difference in mean log-odds.
    """
    inside, outside = phi[member == 1], phi[member == 0]
    difference = inside.mean() - outside.mean()
    error = np.sqrt(inside.var(ddof=1) / len(inside) + outside.var(ddof=1) / len(outside))
    return {
        "total": float(difference.sum()),
        "features": {
            str(f): {
                "difference": float(difference[f]),
                "interval": [
                    float(difference[f] - z * error[f]),
                    float(difference[f] + z * error[f]),
                ],
            }
            for f in difference.abs().sort_values(ascending=False).index
        },
    }


# ── Mitigation ────────────────────────────────────────────────────────────────


def reweighing(y: np.ndarray, groups: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Training weights that make outcome and group independent: P(group) P(outcome) over
    P(group, outcome). ``strength`` 0 leaves the students alone; the weights average one.
    """
    y, groups = np.asarray(y).astype(int), np.asarray(groups)
    weights = np.ones(len(y))
    for g in set(groups):
        for outcome in (0, 1):
            cell = (groups == g) & (y == outcome)
            if cell.any():
                weights[cell] = (groups == g).mean() * (y == outcome).mean() / cell.mean()
    weights = weights**strength
    return np.asarray(weights / weights.mean())


def group_thresholds(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    target_recall: float,
    common: float,
    strength: float = 1.0,
) -> dict[str, float]:
    """
    A threshold per group, each catching ``target_recall`` of the group's at-risk students in
    these (out-of-fold training) predictions, moved from the ``common`` one by ``strength``.
    """
    own = {
        str(g): recall_threshold(y[groups == g], p[groups == g], target_recall) for g in set(groups)
    }
    return {g: common + strength * (t - common) for g, t in sorted(own.items())}


def apply_thresholds(
    p: np.ndarray, groups: np.ndarray, thresholds: Mapping[str, float]
) -> np.ndarray:
    """1 where a student is flagged by the threshold of their own group."""
    return (p < np.array([thresholds[str(g)] for g in groups])).astype(float)


# Fits a classifier to labels and weights; the result says 1 for on track
Fit = Callable[[np.ndarray, np.ndarray], Callable[[pd.DataFrame], np.ndarray]]


@dataclass
class FairEnsemble:
    """What ``exponentiated_gradient`` found: classifiers whose weighted vote decides."""

    members: list[Callable[[pd.DataFrame], np.ndarray]]
    weights: np.ndarray
    gap_reached: float  # the largest difference left on the training students, by lottery

    def flag_share(self, X: pd.DataFrame) -> np.ndarray:
        """The chance that a classifier drawn by its weight flags each student."""
        votes = np.array([m(X) for m in self.members], dtype=float)
        return np.asarray(1.0 - self.weights @ votes)

    def flagged(self, X: pd.DataFrame) -> np.ndarray:
        """The majority's decision: nobody's support should depend on a lottery."""
        return (self.flag_share(X) > 0.5).astype(float)


def _best_mix(costs: np.ndarray, gaps: np.ndarray, slack: float, bound: float) -> np.ndarray:
    """
    The weights of the classifiers with the lowest average cost whose average gaps stay
    within ``slack``; going over it costs ``bound`` per unit.
    """
    from scipy.optimize import linprog

    n = len(costs)
    over = np.vstack([gaps, -gaps])
    found = linprog(
        np.append(costs, bound),
        A_ub=np.column_stack([over, -np.ones(len(over))]),
        b_ub=np.full(len(over), slack),
        A_eq=np.append(np.ones(n), 0.0)[None],
        b_eq=[1.0],
        bounds=[(0, None)] * (n + 1),
        method="highs",
    )
    weights = np.clip(found.x[:n], 0.0, None)
    return np.asarray(weights / weights.sum())


def exponentiated_gradient(
    fit: Fit,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    slack: float,
    cost_missed: float = 1.0,
    cost_stigma: float = 1.0,
    rounds: int = 40,
    bound: float = 10.0,
    rate: float = 2.0,
) -> FairEnsemble:
    """
    Train under the constraint that each group's error rates stay within ``slack`` of
    everyone's, for the two outcomes separately (equalized odds; Agarwal et al., 2018).

    A price on each broken constraint is raised or lowered every round, and a classifier is
    fitted to the costs that follow from the prices: each student is given the label that is
    cheaper for them, weighted by how much cheaper. A linear program then finds the best mix
    of the classifiers. ``bound`` caps the prices.
    """
    y, groups = np.asarray(y).astype(int), np.asarray(groups)
    cells = [
        (o, g) for o in (0, 1) for g in sorted(set(groups)) if ((y == o) & (groups == g)).any()
    ]
    inside = np.array([(y == o) & (groups == g) for o, g in cells])
    outcome = np.array([y == o for o, _ in cells])
    # How the rate gap of each cell, P(on track | outcome, group) − P(on track | outcome),
    # moves with each student's label
    pull = inside / inside.sum(axis=1, keepdims=True) - outcome / outcome.sum(axis=1, keepdims=True)
    base = np.where(y == 0, cost_missed, -cost_stigma) / len(y)  # of calling a student on track
    theta: np.ndarray = np.zeros((2, len(cells)))
    members, decisions = [], []
    for round_ in range(rounds):
        top = max(float(theta.max()), 0.0)
        grown = np.exp(theta - top)
        price = bound * grown / (np.exp(-top) + grown.sum())
        cost = base + (price[0] - price[1]) @ pull
        weight = np.abs(cost)
        member = fit((cost < 0).astype(int), weight / max(float(weight.mean()), 1e-12))
        members.append(member)
        decisions.append(np.asarray(member(X), dtype=float))
        found = pull @ decisions[-1]
        step = rate / np.sqrt(round_ + 1)
        theta = theta + step * np.stack([found - slack, -found - slack])
    votes = np.array(decisions)
    gaps = pull @ votes.T
    weights = _best_mix(votes @ base, gaps, slack, bound)
    return FairEnsemble(members, weights, float(np.abs(gaps @ weights).max()))


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """The points no other point beats on one measure without losing on the other (lower is better)."""
    keep = []
    for i, (a, b) in enumerate(points):
        beaten = any(
            (c <= a and d <= b) and (c < a or d < b) for j, (c, d) in enumerate(points) if j != i
        )
        if not beaten:
            keep.append(i)
    return sorted(keep, key=lambda i: points[i])
