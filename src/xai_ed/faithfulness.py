"""
faithfulness.py — Checks on explanations that need no ground truth.

On real students nobody knows the true reasons, so ``xai_ed.groundtruth`` cannot be used.
What can still be asked of an explanation:

Does it describe the model? (*faithfulness*)
    ``removal_scores``: take away the reasons in the order the explanation ranks them. The
    prediction should move faster than when they are taken away in any other order
    (deletion), and come back faster when they are put back in that order (insertion).
    ``sensitivity_n``: does the sum of any few attributions match what happens to the
    prediction when those features are taken away together? (Ancona et al., 2018)

Does it hold still? (*stability*)
    ``refit_agreement``: would a model trained on other students give this student the same
    reasons? The refits should each see a random half of the training students, without
    duplicates: that varies about as much as whole new classes do. Drawing with replacement
    does not work here, because copies of one student end up on both sides of the internal
    validation splits that some models use to decide when to stop.
    ``nudge``: would a student who is almost the same get the same reasons?

Does it point at real information? (*remove and retrain*, after ROAR, Hooker et al., 2019)
    ``feature_sets``: the sets of features to drop before training again. Without the
    features a model calls important, a new model should predict worse than without others.

"Taken away" always means *replaced by the values of other students and averaged over*,
which is what "unknown" means to an interventional SHAP value.

None of these says whether an explanation is *right*. The first group compares it with the
model, which may be wrong; the second would give full marks to one list handed to everyone.
So they are warning signs, not proof.

Several columns can stand for one reason (the seven course columns of OULAD). ``Reasons``
adds up their attributions and takes them away together, since no student is in no course.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .agreement import rank_agreement, sign_agreement, top_k_jaccard

Score = Callable[[pd.DataFrame], np.ndarray]  # one number per row, e.g. log-odds of mastery

CHUNK_ROWS = 200_000  # rows scored at once: keeps memory flat


# ── Columns and reasons ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reasons:
    """What an explanation can name: single columns, or columns that belong together."""

    names: tuple[str, ...]
    owner: np.ndarray  # the reason each column belongs to

    @classmethod
    def of(cls, columns: Sequence[str], joint: Mapping[str, Sequence[str]] | None = None):
        """``joint`` maps a reason's name to its columns; every other column is its own."""
        parent = {c: name for name, group in (joint or {}).items() for c in group}
        owners = [parent.get(c, c) for c in columns]
        names = tuple(dict.fromkeys(owners))
        return cls(names, np.array([names.index(o) for o in owners], dtype=int))

    def __len__(self) -> int:
        return len(self.names)

    def columns(self, reason: int) -> np.ndarray:
        """Positions of the columns behind one reason."""
        return np.flatnonzero(self.owner == reason)

    def add_up(self, attributions: np.ndarray) -> np.ndarray:
        """(students × columns) attributions to (students × reasons)."""
        out = np.zeros((len(attributions), len(self)))
        for column, reason in enumerate(self.owner):
            out[:, reason] += attributions[:, column]
        return out


# ── Taking reasons away ───────────────────────────────────────────────────────


def output_without(
    score: Score,
    X: pd.DataFrame,
    background: pd.DataFrame,
    away: np.ndarray,
    reasons: Reasons,
) -> np.ndarray:
    """
    The model's output for every student with some reasons taken away.

    ``away`` is a (students × cases × reasons) mask. The columns of the reasons taken away
    get the values of each background student in turn, together, and the outputs are
    averaged. Returns (students × cases).
    """
    n, cases, _ = away.shape
    x, bg = X.to_numpy(float), background.to_numpy(float)
    gone = away[:, :, reasons.owner].reshape(n * cases, -1)
    student = np.repeat(np.arange(n), cases)
    out = np.empty(n * cases)
    step = max(1, CHUNK_ROWS // len(bg))
    for start in range(0, n * cases, step):
        part = slice(start, start + step)
        mixed = np.where(gone[part][:, None, :], bg[None], x[student[part]][:, None, :])
        rows = pd.DataFrame(mixed.reshape(-1, x.shape[1]), columns=X.columns)
        out[part] = np.asarray(score(rows), dtype=float).reshape(-1, len(bg)).mean(axis=1)
    return out.reshape(n, cases)


def _along(order: np.ndarray) -> np.ndarray:
    """Masks with the first 1, 2, … m−1 reasons of each (students × m) ``order`` taken away."""
    n, m = order.shape
    position = np.empty_like(order)
    np.put_along_axis(position, order, np.arange(m)[None].repeat(n, 0), axis=1)
    return position[:, None, :] < np.arange(1, m)[None, :, None]


def _best_order(
    output: Callable[[np.ndarray], np.ndarray], toward: np.ndarray, m: int, insert: bool
) -> np.ndarray:
    """
    For every student, the order found by always taking (or putting back) next whatever
    moves the output most. Optimal for an additive model, and a strong yardstick otherwise.
    """
    n = len(toward)
    chosen = np.zeros((n, m), dtype=bool)
    order = np.empty((n, m), dtype=int)
    for place in range(m):
        left = np.argsort(chosen, axis=1, kind="stable")[:, : m - place]  # those not chosen yet
        trial = chosen[:, None, :] | np.eye(m, dtype=bool)[left]
        found = toward[:, None] * output(~trial if insert else trial)
        best = (found if insert else -found).argmax(axis=1)
        order[:, place] = left[np.arange(n), best]
        chosen[np.arange(n), order[:, place]] = True
    return order


def removal_scores(
    score: Score,
    X: pd.DataFrame,
    background: pd.DataFrame,
    attributions: np.ndarray,
    reasons: Reasons,
    rng: np.random.Generator,
    random_orders: int = 10,
) -> dict[str, np.ndarray]:
    """
    Deletion and insertion, per student, for (students × reasons) attributions.

    The prediction starts at the student's own output and ends at the average output once
    everything is taken away. The path between is summed up by its area. Returned are, for
    ``deletion`` and ``insertion``, the areas under four orders: ``explained`` (reasons for
    the prediction first, reasons against it last), ``best`` (greedy search), ``random``
    (mean of ``random_orders``) and ``one_list`` (the same importance order for every
    student). ``relative_faithfulness`` turns them into one number.
    """
    n, m = attributions.shape
    everything = np.ones((n, 1, m), dtype=bool)

    def output(away: np.ndarray) -> np.ndarray:
        return output_without(score, X, background, away, reasons)

    start, end = output(~everything)[:, 0], output(everything)[:, 0]
    toward = np.where(start >= end, 1.0, -1.0)
    usual = np.abs(attributions).mean(axis=0)
    orders = {
        "explained": np.argsort(-toward[:, None] * attributions, axis=1, kind="stable"),
        "one_list": np.argsort(-usual, kind="stable")[None].repeat(n, 0),
    }
    shuffled = [rng.permuted(np.arange(m)[None].repeat(n, 0), axis=1) for _ in range(random_orders)]
    out: dict[str, np.ndarray] = {}
    for kind in ("deletion", "insertion"):
        insert = kind == "insertion"

        def area(order: np.ndarray, insert: bool = insert) -> np.ndarray:
            away = _along(order)
            path = output(~away if insert else away)
            origin = end if insert else start
            moved = toward[:, None] * (path - origin[:, None])
            return (moved if insert else -moved).mean(axis=1)

        best = _best_order(output, toward, m, insert)
        for name, order in {**orders, "best": best}.items():
            out[f"{kind}_{name}"] = area(order)
        out[f"{kind}_random"] = np.mean([area(o) for o in shuffled], axis=0)
    return out


def relative_faithfulness(
    areas: Mapping[str, np.ndarray], kind: str, order: str, weights: np.ndarray | None = None
) -> np.ndarray:
    """
    Where ``order`` falls between a random order (0) and the best one (1), over all students
    together, so that those whose prediction hardly moves do not count for more than they
    should. ``weights`` is a (resamples × students) matrix, by default one row of ones.
    """
    low = areas[f"{kind}_random"]
    w = np.ones((1, len(low))) if weights is None else weights
    room = w @ (areas[f"{kind}_best"] - low)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(room > 1e-12, (w @ (areas[f"{kind}_{order}"] - low)) / room, np.nan)


def sensitivity_n(
    score: Score,
    X: pd.DataFrame,
    background: pd.DataFrame,
    attributions: np.ndarray,
    reasons: Reasons,
    rng: np.random.Generator,
    subsets: int = 20,
) -> np.ndarray:
    """
    Pearson correlation, per student, between the sum of the attributions of n reasons and
    the change in output when those n are taken away together. It is computed for n at a
    quarter, half and three quarters of the reasons, ``subsets`` random draws each, and
    averaged. Exactly 1 for a model without interactions and its exact SHAP values.
    """
    n, m = attributions.shape
    sizes = sorted({max(1, min(m - 1, round(m * share))) for share in (0.25, 0.5, 0.75)})
    start = np.asarray(score(X), dtype=float)
    found = []
    for size in sizes:
        rank = rng.random((n, subsets, m)).argsort(axis=2)
        away = rank < size
        change = start[:, None] - output_without(score, X, background, away, reasons)
        claimed = (away * attributions[:, None, :]).sum(axis=2)
        found.append(_correlation(claimed, change))
    values = np.array(found)
    known = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        return np.where(known, values, 0.0).sum(axis=0) / known.sum(axis=0)


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of ``a`` with the same row of ``b`` (NaN if constant)."""
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    size = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(size > 1e-12, (a * b).sum(axis=1) / size, np.nan)


# ── Holding still ─────────────────────────────────────────────────────────────


def main_reason(attributions: np.ndarray) -> np.ndarray:
    """The reason with the largest attribution, per student."""
    return np.abs(attributions).argmax(axis=1)


def refit_agreement(refits: Sequence[np.ndarray], k: int) -> dict[str, np.ndarray]:
    """
    How alike the same students' explanations are across refitted models, per student,
    averaged over every pair of refits.

        rank_agreement    Kendall's τ between the two rankings of the reasons
        top_k_jaccard     reasons in both top k over reasons in either
        sign_agreement    of one's top k, the share that push the same way in the other
        same_main_reason  how often the two name the same most important reason
    """
    if len(refits) < 2:
        raise ValueError("Agreement between refits needs at least two of them")
    found: dict[str, list[np.ndarray]] = {
        name: [] for name in ("rank_agreement", "top_k_jaccard", "sign_agreement")
    }
    found["same_main_reason"] = []
    for a, b in combinations(refits, 2):
        found["rank_agreement"].append(rank_agreement(a, b))
        found["top_k_jaccard"].append(top_k_jaccard(a, b, k))
        # not symmetric: it asks about the first one's top k
        found["sign_agreement"].append((sign_agreement(a, b, k) + sign_agreement(b, a, k)) / 2)
        found["same_main_reason"].append((main_reason(a) == main_reason(b)).astype(float))
    return {name: np.mean(values, axis=0) for name, values in found.items()}


def like_everyone(attributions: np.ndarray) -> np.ndarray:
    """
    Kendall's τ between each student's ranking of the reasons and the average ranking. Near
    1, everyone is told the same thing: stable, and not about them.
    """
    usual = np.abs(attributions).mean(axis=0)[None].repeat(len(attributions), 0)
    return rank_agreement(attributions, usual)


def nudge(
    X: pd.DataFrame, reference: pd.DataFrame, rng: np.random.Generator, width: float = 0.05
) -> pd.DataFrame:
    """
    Students almost like those in ``X``: every value moves to one held by a reference
    student at most ``width`` of the ranking away, so it stays a possible value. Yes/no
    answers and missing values stay as they are: neither has a value next to it.
    """
    out = {}
    for column in X.columns:
        known = np.sort(reference[column].dropna().to_numpy(float))
        x = X[column].to_numpy(float).copy()
        there = np.isfinite(x)
        if there.any() and len(np.unique(known)) > 2:
            low = np.searchsorted(known, x[there], side="left")
            high = np.searchsorted(known, x[there], side="right")
            # a value that many students share has a range of ranks; start from its middle
            rank = (low + high) / 2 + rng.uniform(-width, width, there.sum()) * len(known)
            x[there] = known[np.clip(rank.astype(int), 0, len(known) - 1)]
        out[column] = x
    return pd.DataFrame(out, index=X.index)


# ── Remove and retrain ────────────────────────────────────────────────────────


def feature_sets(
    attributions: np.ndarray, size: int, rng: np.random.Generator, random_sets: int
) -> dict[str, list[np.ndarray]]:
    """
    Which reasons to drop before training again: the ``size`` most important over all
    students (``top``), the least important (``bottom``), and random sets of that size.
    """
    m = attributions.shape[1]
    if not 1 <= size < m:
        raise ValueError(f"size must be between 1 and {m - 1}, not {size}")
    order = np.argsort(-np.abs(attributions).mean(axis=0), kind="stable")
    return {
        "top": [np.sort(order[:size])],
        "bottom": [np.sort(order[-size:])],
        "random": [np.sort(rng.choice(m, size, replace=False)) for _ in range(random_sets)],
    }
