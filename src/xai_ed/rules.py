"""
rules.py — Explanations made of rules and of other students, instead of numbers per feature.

*A rule for one student* (``explain_by_rule``, after the anchors of Ribeiro et al., 2018):
"students with attendance below 60% and a quiz average below 0.5 are flagged 97% of the
time, whatever else is true of them". The rule is the one that applies to the most students
among those that decide the prediction. The original method makes up students that fit a rule
by mixing values from different ones. Here the share is counted over real training students
who fit it, so no combination is ever asked about that does not occur, and the number means
what an advisor would take it to mean.

*A tree for the whole model* (``surrogate_tree``): a small decision tree trained to imitate
the model, with its fidelity on students neither has seen. A picture of the model, not the
model: the fidelity says how much of it is lost.

*Similar students* (``similar_students``): among the training students closest to this one in
what a student cannot change, what did those who succeeded do that the others did not? Shown
as medians over groups, never as individuals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.tree import DecisionTreeRegressor

from .config import FEATURE_COLUMNS

# ── A rule for one student ────────────────────────────────────────────────────

CUTS = (0.1, 0.25, 0.5, 0.75, 0.9)  # where conditions may cut, as ranks of the students
MAX_CONDITIONS = 3
BEAM = 15  # rules kept while conditions are added
MIN_FITTING = 30  # training students a rule must apply to
PRECISION = 0.95  # share of them the model must decide the same way


@dataclass(frozen=True)
class Condition:
    feature: str
    kind: str  # "at most", "more than" or "not recorded"
    value: float

    def holds(self, X: pd.DataFrame) -> np.ndarray:
        x = X[self.feature].to_numpy(float)
        if self.kind == "not recorded":
            return np.isnan(x)
        with np.errstate(invalid="ignore"):
            return x <= self.value if self.kind == "at most" else x > self.value


@dataclass(frozen=True)
class Rule:
    """``conditions`` that all hold for the student, and what the model does where they hold."""

    conditions: tuple[Condition, ...]
    flagged: bool  # the decision explained
    precision: float  # share of the fitting students who get the same decision
    precision_lower: float  # its lower confidence limit
    coverage: float  # share of all students the rule applies to
    n_fitting: int
    found: bool  # whether the lower limit reaches the wanted precision
    wanted: float = PRECISION

    @property
    def too_few_fit(self) -> bool:
        """Not certain only because too few students meet the conditions."""
        return not self.found and self.precision >= self.wanted

    def holds(self, X: pd.DataFrame) -> np.ndarray:
        return np.all([c.holds(X) for c in self.conditions], axis=0)


class RuleFinder:
    """The conditions rules are made of and which training students meet them; one per model."""

    def __init__(self, X: pd.DataFrame, flagged: Any, precision: float = PRECISION):
        self.X, self.flagged = X, np.asarray(flagged, dtype=bool)
        self.precision = precision
        self.cuts = {
            f: np.unique(np.nanquantile(X[f].to_numpy(float), CUTS, method="nearest"))
            for f in X.columns
            if X[f].notna().any()
        }

    def _conditions(self, row: pd.Series) -> list[Condition]:
        out = []
        for f, cuts in self.cuts.items():
            x = float(row[f])
            if np.isnan(x):
                out.append(Condition(f, "not recorded", float("nan")))
                continue
            out += [
                Condition(f, "at most" if x <= c else "more than", float(c))
                for c in cuts
                if np.nanmin(self.X[f]) <= c < np.nanmax(self.X[f])
            ]
        return out

    def _limits(self, same: np.ndarray, n: np.ndarray, level: float) -> np.ndarray:
        """Wilson's lower limit of a share ``same / n``."""
        z = norm.ppf(level)
        n = np.maximum(n, 1)
        p = same / n
        middle, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        return (middle - half) / (1 + z**2 / n)

    def find(self, row: pd.Series, flagged: bool, level: float = 0.95) -> Rule:
        """
        The rule of at most three conditions that covers the most training students among
        those whose precision is at least ``self.precision`` with confidence ``level``
        (one-sided). When no rule is that precise, the most precise one, ``found=False``.
        """
        conditions = self._conditions(row)
        holds = np.column_stack([c.holds(self.X) for c in conditions])
        same = self.flagged == flagged
        beam: list[tuple[int, ...]] = [()]
        best: tuple[Any, ...] | None = None
        for _ in range(MAX_CONDITIONS):
            grown: dict[tuple[int, ...], tuple[int, int]] = {}
            for rule in beam:
                base = holds[:, list(rule)].all(axis=1)
                n = holds[base].sum(axis=0)
                k = holds[base & same].sum(axis=0)
                used = {conditions[i].feature for i in rule}
                for i, c in enumerate(conditions):
                    if n[i] < MIN_FITTING or i in rule:
                        continue
                    # A second condition on a feature only makes sense from the other side
                    if c.feature in used and any(
                        conditions[r].feature == c.feature and conditions[r].kind == c.kind
                        for r in rule
                    ):
                        continue
                    grown[tuple(sorted((*rule, i)))] = (int(k[i]), int(n[i]))
            if not grown:
                break
            rules = list(grown)
            k, n = np.array([grown[r] for r in rules]).T
            lower = self._limits(k, n, level)
            good = lower >= self.precision
            order = np.lexsort((-n, -lower))
            at = order[0]
            if good.any():
                at = np.flatnonzero(good)[np.argmax(n[good])]
            candidate = (bool(good[at]), int(n[at]) if good[at] else 0, float(lower[at]))
            if best is None or candidate > best[0]:
                best = (candidate, rules[at], int(k[at]), int(n[at]))
            beam = [rules[i] for i in order[:BEAM]]
            if best[0][0]:
                break  # shorter rules win: they read better and cover more
        if best is None:
            raise ValueError("too few training students for a rule")
        (found, _, lower_limit), chosen, k_best, n_best = best
        return Rule(
            conditions=tuple(conditions[i] for i in chosen),
            flagged=bool(flagged),
            precision=k_best / n_best,
            precision_lower=lower_limit,
            coverage=n_best / len(self.X),
            n_fitting=n_best,
            found=found,
            wanted=self.precision,
        )


# ── A tree for the whole model ────────────────────────────────────────────────


@dataclass(frozen=True)
class Surrogate:
    tree: DecisionTreeRegressor
    feature_names: list[str]
    medians: np.ndarray

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """The tree's imitation of the model's log-odds."""
        x = X[self.feature_names].to_numpy(float)
        return np.asarray(self.tree.predict(np.where(np.isnan(x), self.medians, x)))


def surrogate_tree(X: pd.DataFrame, scores: Any, leaves: int = 8, seed: int = 0) -> Surrogate:
    """A regression tree with at most ``leaves`` leaves fitted to a model's log-odds."""
    x = X.to_numpy(float)
    medians = np.nan_to_num(np.nanmedian(x, axis=0))
    tree = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=20, random_state=seed)
    tree.fit(np.where(np.isnan(x), medians, x), np.asarray(scores, dtype=float))
    return Surrogate(tree, list(X.columns), medians)


def fidelity(
    surrogate: Surrogate, X: pd.DataFrame, scores: Any, threshold: float
) -> dict[str, float]:
    """
    How well the tree imitates the model on students it was not fitted to: the share of the
    variance of the model's log-odds it reproduces, the share of decisions it gets the same
    (``threshold`` in log-odds), and what always giving the more common decision would get.
    """
    scores, own = np.asarray(scores, dtype=float), surrogate.score(X)
    flagged = scores < threshold
    return {
        "variance_explained": float(1 - np.mean((scores - own) ** 2) / np.var(scores)),
        "same_decision": float(((own < threshold) == flagged).mean()),
        "same_decision_baseline": float(max(flagged.mean(), 1 - flagged.mean())),
    }


def tree_splits(surrogate: Surrogate) -> dict[str, Any]:
    """The tree as nested dictionaries: ``feature``, ``at_most``, ``yes``, ``no`` or a leaf."""
    t = surrogate.tree.tree_
    total = float(t.n_node_samples[0])

    def node(i: int) -> dict[str, Any]:
        if t.children_left[i] == -1:
            return {"score": float(t.value[i][0][0]), "share": float(t.n_node_samples[i] / total)}
        return {
            "feature": surrogate.feature_names[t.feature[i]],
            "at_most": float(t.threshold[i]),
            "yes": node(int(t.children_left[i])),
            "no": node(int(t.children_right[i])),
        }

    return node(0)


# ── Similar students ──────────────────────────────────────────────────────────

# What a student can change, and which direction helps; everything else describes who they
# are or what they know when the course starts
BEHAVIOURS: dict[str, int] = {
    "study_time_min": 1,
    "practice_completion_rate": 1,
    "quiz_attempts": 1,
    "attendance_rate": 1,
    "hint_usage_rate": -1,
    "days_since_last_activity": -1,
}
ALIKE_ON = [f for f in FEATURE_COLUMNS if f not in BEHAVIOURS and f != "avg_quiz_score"]
MIN_GROUP = 20  # students behind every number shown


@dataclass(frozen=True)
class SimilarStudents:
    """Students alike in ``alike_on``; ``habits`` has one row per behaviour."""

    n_succeeded: int
    n_others: int
    alike_on: list[str]
    habits: pd.DataFrame  # feature, student, succeeded, others, gap, stands_out


def similar_students(
    X: pd.DataFrame,
    y: Any,
    row: pd.Series,
    alike_on: Sequence[str] = tuple(ALIKE_ON),
    n_each: int = 50,
    min_gap: float = 0.25,
) -> SimilarStudents:
    """
    The ``n_each`` closest training students who succeeded and the ``n_each`` closest who
    did not, by the features in ``alike_on`` (in standard deviations; a value not recorded
    counts as typical).

    For each behaviour: the medians of both groups next to the student's own value. It
    ``stands_out`` when those who succeeded did better at it than those who did not, by at
    least ``min_gap`` standard deviations, and better than the student. ``gap`` is how far
    the student is from them, in standard deviations. What successful students did goes
    together with success; it need not be what caused it.
    """
    y = np.asarray(y, dtype=int)
    if min((y == 1).sum(), (y == 0).sum()) < MIN_GROUP:
        raise ValueError(f"needs {MIN_GROUP} students with each outcome")
    middle, spread = X.median(), X.std(ddof=0).replace(0.0, 1.0)
    alike = list(alike_on)
    z = ((X[alike] - middle[alike]) / spread[alike]).fillna(0.0).to_numpy(float)
    own = ((row[alike].astype(float) - middle[alike]) / spread[alike]).fillna(0.0).to_numpy(float)
    distance = np.sqrt(((z - own) ** 2).sum(axis=1))
    order = np.argsort(distance, kind="stable")
    won, lost = order[y[order] == 1][:n_each], order[y[order] == 0][:n_each]

    rows = []
    for f, better in BEHAVIOURS.items():
        a, b = float(X[f].iloc[won].median()), float(X[f].iloc[lost].median())
        mine = float(row[f])
        gap = better * (a - mine) / float(spread[f])
        between = better * (a - b) / float(spread[f])
        rows.append((f, mine, a, b, gap, bool(between >= min_gap and gap >= min_gap)))
    habits = pd.DataFrame(
        rows, columns=["feature", "student", "succeeded", "others", "gap", "stands_out"]
    )
    return SimilarStudents(
        n_succeeded=len(won),
        n_others=len(lost),
        alike_on=alike,
        habits=habits.sort_values("gap", ascending=False, kind="stable", ignore_index=True),
    )


def follow_similar(X: pd.DataFrame, found: Sequence[SimilarStudents], top: int = 3) -> pd.DataFrame:
    """
    ``X`` after each student does as the successful ones among their similar students did,
    in the (at most) ``top`` behaviours that stand out most: what the advice would be, for
    scoring it (``xai_ed.groundtruth.recommendation_outcomes``).
    """
    edited = X.astype(float).copy()
    for i, s in enumerate(found):
        for r in s.habits[s.habits["stands_out"]].head(top).itertuples():
            edited.at[X.index[i], str(r.feature)] = float(str(r.succeeded))
    return edited
