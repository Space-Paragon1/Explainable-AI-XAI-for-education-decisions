"""
recourse.py — Advice that asks for the least effort, holds up, and is fair in what it asks.

The greedy search in ``xai_ed.counterfactual`` takes whatever step raises the prediction most,
and says nothing about how hard the steps are. Here:

* **Effort** is counted in places in the class: raising a value from the 40th to the 60th
  percentile of the training students is 20 points, whatever the feature. Reviewing
  prerequisites counts double, because it means catching up on earlier courses.
* **The least effort** is found, not approximated: every combination of up to three changes on
  a grid is tried (at most 1,544 per student).
* **Several options**: each next one leaves out the main change of those before it.
* **Knock-on effects**: more practice also raises the quiz score. ``CausalModel`` follows the
  known graph with strengths estimated on the training students (Karimi et al., 2021).
* **Plausible**: the new profile must be about as close to real students as they are to each
  other.
* **Holds up**: advice can be asked to work for models trained on other halves of the students
  too, which also keeps it from exploiting one model's mistakes.
* **Who should act**: device access, stress and tutoring are for the institution
  (``INSTITUTION_ACTIONS``); the student is never told to change them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS
from .simulator import NODES

# What a student can change: which way, and what a percentile point of it costs
STUDENT_ACTIONS: dict[str, tuple[int, float]] = {
    "study_time_min": (1, 1.0),
    "practice_completion_rate": (1, 1.0),
    "attendance_rate": (1, 1.0),
    "quiz_attempts": (1, 1.0),
    "hint_usage_rate": (-1, 1.0),
    "prereq_mastery": (1, 2.0),
}
STEPS = (10, 20, 35, 50)  # percentile points a change may move a student
REACH = (0.05, 0.95)  # nobody is asked to go beyond these percentiles
MAX_CHANGES = 3
AGREEMENT = 0.9  # share of the refitted models robust advice must work for
CHECKED = 60  # cheapest candidates checked for plausibility, per student

Values = np.ndarray
Works = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class InstitutionAction:
    """Support a student can be offered. Who needs it is decided by circumstances, not group."""

    label: str
    feature: str
    needed: Callable[[Values], np.ndarray]
    result: Callable[[Values], np.ndarray]


INSTITUTION_ACTIONS: dict[str, InstitutionAction] = {
    "device_loan": InstitutionAction(
        "Lend a reliable device",
        "device_reliability",
        lambda v: v < 0.5,
        lambda v: np.maximum(v, 0.9),
    ),
    "tutoring": InstitutionAction(
        "Tutoring on the prerequisites",
        "prereq_mastery",
        lambda v: v < 0.4,
        lambda v: np.minimum(v + 0.15, 1.0),
    ),
    "flexible_schedule": InstitutionAction(
        "Flexible deadlines and a check-in",
        "stress_index",
        lambda v: v > 0.65,
        lambda v: np.maximum(v - 0.15, 0.0),
    ),
}


def advice_path(explanations_dir: str | Path, model_name: str) -> Path:
    """Where the advice stage keeps a model's advice for the flagged test students."""
    return Path(explanations_dir) / f"{model_name}_advice.json"


# ── Effort ────────────────────────────────────────────────────────────────────


class Effort:
    """Places in the class of the training students, per feature."""

    def __init__(self, X: pd.DataFrame, actions: Mapping[str, tuple[int, float]] | None = None):
        self.actions = dict(STUDENT_ACTIONS if actions is None else actions)
        self.sorted = {
            f: np.sort(X[f].dropna().to_numpy(float)) for f in self.actions if f in X.columns
        }
        self.actions = {f: a for f, a in self.actions.items() if len(self.sorted.get(f, ()))}

    def place(self, feature: str, values: Values) -> Values:
        """The share of students below, counting half of those with the same value."""
        own = self.sorted[feature]
        low = np.searchsorted(own, values, side="left")
        high = np.searchsorted(own, values, side="right")
        return np.where(np.isnan(values), np.nan, (low + high) / 2 / len(own))

    def of(self, before: pd.DataFrame, after: pd.DataFrame) -> Values:
        """What the changes to the student's own habits cost, in weighted percentile points."""
        total = np.zeros(len(before))
        for f, (_, weight) in self.actions.items():
            a, b = before[f].to_numpy(float), after[f].to_numpy(float)
            moved = np.abs(self.place(f, b) - self.place(f, a))
            total += 100 * weight * np.nan_to_num(moved)
        return total

    def targets(self, feature: str, values: Values) -> tuple[Values, Values]:
        """
        Per student (rows) and step (columns): the recorded value that many percentile points
        further, and what it costs. NaN and infinity where there is nowhere to go.
        """
        direction, weight = self.actions[feature]
        place = self.place(feature, values)
        goal = np.clip(place[:, None] + direction * np.array(STEPS) / 100, *REACH)
        own = self.sorted[feature]
        at = np.clip(np.ceil(np.nan_to_num(goal) * len(own)).astype(int) - 1, 0, len(own) - 1)
        target = own[at]
        with np.errstate(invalid="ignore"):
            moves = direction * (target - values[:, None]) > 1e-9
        cost = (
            100
            * weight
            * np.abs(self.place(feature, target.ravel()).reshape(target.shape) - place[:, None])
        )
        # Two steps can end at the same value: the first one stands for both
        repeated = np.zeros_like(moves)
        repeated[:, 1:] = target[:, 1:] == target[:, :-1]
        moves &= ~repeated
        return np.where(moves, target, np.nan), np.where(moves, cost, np.inf)


# ── Knock-on effects ──────────────────────────────────────────────────────────


class CausalModel:
    """
    What a change to one habit does to the others. The graph is the simulator's (which habit
    affects which); the strengths are linear and estimated on the training students. Each
    student keeps whatever else makes them who they are.
    """

    def __init__(self, X: pd.DataFrame, graph: Mapping[str, Sequence[str]] | None = None):
        if graph is None:
            graph = {
                n.name: [p for p in n.parents if p in FEATURE_COLUMNS]
                for n in NODES
                if n.name in FEATURE_COLUMNS
            }
        self.columns = list(X.columns)
        self.links: list[tuple[int, list[int], Values, float, float]] = []
        for node, parents in graph.items():  # in causal order
            known = [p for p in parents if p in self.columns]
            if node not in self.columns or not known:
                continue
            rows = X[[node, *known]].dropna().to_numpy(float)
            design = np.column_stack([rows[:, 1:], np.ones(len(rows))])
            slope = np.linalg.lstsq(design, rows[:, 0], rcond=None)[0][:-1]
            at = [self.columns.index(p) for p in known]
            self.links.append(
                (self.columns.index(node), at, slope, rows[:, 0].min(), rows[:, 0].max())
            )

    def follow(self, before: Values, after: Values) -> Values:
        """``after`` with everything the changes cause; a changed value stays as it is set."""
        out = after.copy()
        same = ~(np.abs(after - before) > 1e-12)  # also where not recorded
        for node, parents, slope, low, high in self.links:
            moved = np.nan_to_num(out[:, parents] - before[:, parents]) @ slope
            free = same[:, node] & (np.abs(moved) > 1e-12)
            own = before[free, node]
            out[free, node] = np.clip(
                own + moved[free], np.minimum(low, own), np.maximum(high, own)
            )
        return out


# ── Plausible profiles ────────────────────────────────────────────────────────


class Neighbourhood:
    """How far a profile is from real students, against how far they are from each other."""

    def __init__(self, X: pd.DataFrame, k: int = 5, share: float = 0.95):
        from scipy.spatial import cKDTree

        self.center = X.median().to_numpy(float)
        self.scale = np.maximum(X.std().to_numpy(float), 1e-9)
        self.k = k
        points = self._scaled(X.to_numpy(float))
        self.tree = cKDTree(points)
        own = self.tree.query(points, k=min(k + 1, len(points)))[0][:, -1]
        self.limit = float(np.quantile(own, share))

    def _scaled(self, values: Values) -> Values:
        filled = np.where(np.isnan(values), self.center, values)
        return (filled - self.center) / self.scale

    def distance(self, values: Values) -> Values:
        k = min(self.k, self.tree.n)
        return np.asarray(self.tree.query(self._scaled(values), k=k)[0]).reshape(len(values), -1)[
            :, -1
        ]


# ── The search ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Advice:
    """One option for one student."""

    changes: dict[str, float]  # habit → the value to reach
    effort: float
    plausible: bool


def _plans(n_actions: int) -> Values:
    """Every combination: one row each, a step per action (0: leave it alone)."""
    rows = []
    for size in range(1, MAX_CHANGES + 1):
        for chosen in combinations(range(n_actions), size):
            for steps in product(range(1, len(STEPS) + 1), repeat=size):
                row = np.zeros(n_actions, dtype=int)
                row[list(chosen)] = steps
                rows.append(row)
    return np.array(rows)


class RecourseFinder:
    """
    The least effort that satisfies a condition, for every student.

    ``works`` answers, for a table of profiles, which of them would do: usually whether the
    model puts them on track (``above``), or whether most of its refits do (``most_agree``).
    ``causal`` lets the changes have their knock-on effects before it is asked.
    """

    def __init__(
        self,
        train: pd.DataFrame,
        effort: Effort | None = None,
        causal: CausalModel | None = None,
        near: Neighbourhood | None = None,
    ):
        self.columns = list(train.columns)
        self.effort = effort or Effort(train)
        self.causal = causal
        self.near = near or Neighbourhood(train)
        self.actions = list(self.effort.actions)
        self.at = [self.columns.index(f) for f in self.actions]
        self.plans = _plans(len(self.actions))

    def _candidates(self, x: Values) -> tuple[Values, Values, Values]:
        """All plans for one student that are possible: profiles as edited, effort, plan rows."""
        n = len(self.actions)
        values, cost = np.empty((n, len(STEPS) + 1)), np.zeros((n, len(STEPS) + 1))
        for i, f in enumerate(self.actions):
            values[i, 0] = x[self.at[i]]
            target, price = self.effort.targets(f, x[[self.at[i]]])
            values[i, 1:], cost[i, 1:] = target[0], price[0]
        total = cost[np.arange(n), self.plans].sum(axis=1)
        possible = np.flatnonzero(np.isfinite(total))
        order = possible[np.argsort(total[possible], kind="stable")]
        edited = np.repeat(x[None], len(order), axis=0)
        edited[:, self.at] = values[np.arange(n), self.plans[order]]
        return edited, total[order], order

    def find(self, X: pd.DataFrame, works: Works, options: int = 1) -> list[list[Advice]]:
        """
        Up to ``options`` pieces of advice per student. The first is the plausible one with the
        least effort, or the one with the least effort if none is plausible; each next one is
        chosen the same way among those that avoid the main changes before it. An implausible
        one can therefore be cheaper than those before it. An empty list: no combination works.
        """
        found: list[list[Advice]] = []
        base = X.to_numpy(float)
        limits = np.maximum(self.near.distance(base), self.near.limit) if len(X) else []
        chunk = 64
        for start in range(0, len(X), chunk):
            tables = [self._candidates(x) for x in base[start : start + chunk]]
            sizes = [len(t[0]) for t in tables]
            edited = np.concatenate([t[0] for t in tables])
            before = np.repeat(base[start : start + chunk], sizes, axis=0)
            after = edited if self.causal is None else self.causal.follow(before, edited)
            good = np.asarray(works(pd.DataFrame(after, columns=self.columns)), dtype=bool)
            ends = np.cumsum([0, *sizes])
            for i, (profiles, cost, order) in enumerate(tables):
                part = slice(ends[i], ends[i + 1])
                found.append(
                    self._pick(
                        base[start + i], profiles, after[part], cost, self.plans[order],
                        good[part], float(limits[start + i]), options,
                    )
                )  # fmt: skip
        return found

    def _pick(
        self,
        x: Values,
        edited: Values,
        after: Values,
        cost: Values,
        plans: Values,
        good: Values,
        limit: float,
        options: int,
    ) -> list[Advice]:
        out: list[Advice] = []
        left = good.copy()
        for _ in range(options):
            rows = np.flatnonzero(left)
            if not len(rows):
                break
            near = self.near.distance(after[rows[:CHECKED]]) <= limit + 1e-9
            row = rows[int(np.argmax(near))]  # the cheapest plausible one, else the cheapest
            used = np.flatnonzero(plans[row])
            changes = {self.actions[i]: float(edited[row, self.at[i]]) for i in used}
            out.append(Advice(changes, float(cost[row]), bool(near.any())))
            each = [
                self.effort.actions[self.actions[i]][1]
                * abs(
                    self.effort.place(self.actions[i], edited[[row], self.at[i]])[0]
                    - self.effort.place(self.actions[i], x[[self.at[i]]])[0]
                )
                for i in used
            ]
            left &= plans[:, used[int(np.argmax(each))]] == 0  # the next one goes another way
        return out


def above(score: Callable[[pd.DataFrame], Values], threshold: float) -> Works:
    """Works when the model's score reaches its threshold."""
    return lambda frame: score(frame) >= threshold


def most_agree(
    scores: Sequence[Callable[[pd.DataFrame], Values]],
    thresholds: Sequence[float],
    share: float = AGREEMENT,
) -> Works:
    """Works when it does for the first model and for ``share`` of all of them."""

    def works(frame: pd.DataFrame) -> Values:
        good = np.asarray(scores[0](frame) >= thresholds[0])
        rows = np.flatnonzero(good)  # the others need only look at these
        if len(rows):
            part = frame.iloc[rows]
            votes = [s(part) >= t for s, t in zip(scores[1:], thresholds[1:], strict=True)]
            good[rows] = np.vstack([np.ones(len(rows), dtype=bool), *votes]).mean(axis=0) >= share
        return good

    return works


def apply_advice(X: pd.DataFrame, advice: Sequence[Sequence[Advice]]) -> pd.DataFrame:
    """The students after following the first option; those without one stay as they are."""
    out = X.astype(float).copy()
    for i, options in enumerate(advice):
        for f, value in options[0].changes.items() if options else ():
            out.iat[i, list(out.columns).index(f)] = value
    return out


def support(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The students after the institution has done its part, and which support each one gets.
    A value that was not recorded says nothing about need, so it leads to no support.
    """
    out, given = X.astype(float).copy(), pd.DataFrame(index=X.index)
    for key, action in INSTITUTION_ACTIONS.items():
        values = out[action.feature].to_numpy(float)
        with np.errstate(invalid="ignore"):
            needs = action.needed(values)
        out[action.feature] = np.where(needs, action.result(values), values)
        given[key] = needs
    return out, given
