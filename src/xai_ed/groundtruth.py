"""
groundtruth.py — A benchmark that knows the right answer.

On real students nobody knows why a student is at risk, so an explanation can be plausible
and wrong. The simulator (``xai_ed.simulator``) knows: it returns each feature's true effect
for every student, and what would have happened had they followed a piece of advice. This
module scores any model, any explanation method and any recommendation against that, and
depends on nothing else in the pipeline::

    from xai_ed.groundtruth import make_course, score_explanations

    course = make_course(n_train=1800, n_test=600, seed=0)
    model.fit(course.X_train, course.y_train)
    attributions = my_explainer(model, course.X_test)          # (students × features)
    score_explanations(attributions, course.truth())

Three questions:

``score_explanations``
    Do the explanations name the features that truly matter to each student, in the right
    order and direction? The truth is the exact Shapley value of the true log-odds.
``score_recommendations``
    When a student follows the advice, how much does their *true* P(mastery) rise, against
    what the model promised, the best possible advice of the same size, and random advice?
``interaction_strengths``
    Which pairs of features does a model treat as interacting? The truth has one pair.

A low score mixes two errors: the model learned something false, or the explanation
misreports what it learned. An additive glass box with exact SHAP values has only the first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from .agreement import (
    mean_intervals,
    rank_agreement,
    sign_agreement,
    top_k_precision,
    weighted_intervals,
)
from .config import FEATURE_COLUMNS, TARGET_COLUMN, TRUE_P_COLUMN
from .counterfactual import CounterfactualConfig, greedy_search, step
from .simulator import (
    SCENARIOS,
    TRUE_TERMS,
    sample,
    sample_after,
    true_effects,
    true_logit,
    true_p_mastery,
)

BACKGROUND_SIZE = 200  # training students that "feature unknown" is averaged over
MIN_REAL_GAIN = 0.01  # advice that adds less than a point to the true P(mastery) did nothing
RANDOM_DRAWS = 20  # random advice is averaged over this many draws per student

TRUE_PAIRS = tuple(t.features for t in TRUE_TERMS if len(t.features) == 2)
# Features with no direct effect: any credit an explanation gives them is false
NULL_FEATURES = tuple(f for f in FEATURE_COLUMNS if not any(f in t.features for t in TRUE_TERMS))


# ── A simulated course with its truth ─────────────────────────────────────────


@dataclass(frozen=True)
class Course:
    """Simulated students, split into training and test, and everything true about them."""

    cohort: pd.DataFrame  # sample(len(cohort), seed, scenario)
    train: np.ndarray  # row positions in the cohort
    test: np.ndarray
    seed: int
    scenario: str
    background: pd.DataFrame  # the training students that explanations are relative to

    @property
    def X_train(self) -> pd.DataFrame:
        return self.cohort.iloc[self.train][FEATURE_COLUMNS]

    @property
    def y_train(self) -> pd.Series:
        return self.cohort.iloc[self.train][TARGET_COLUMN]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.cohort.iloc[self.test][FEATURE_COLUMNS]

    @property
    def y_test(self) -> pd.Series:
        return self.cohort.iloc[self.test][TARGET_COLUMN]

    @property
    def p_true(self) -> np.ndarray:
        """Each test student's true P(mastery)."""
        return self.cohort.iloc[self.test][TRUE_P_COLUMN].to_numpy(float)

    def truth(self) -> pd.DataFrame:
        """Each feature's true effect for every test student, in log-odds of mastery."""
        return true_effects(self.X_test, self.background)[0]

    def outcome(self, edited: pd.DataFrame) -> pd.DataFrame:
        """
        The true P(mastery) of the test students after changes to their features.

        ``edited`` has a row per test student (same order) with the features as changed.
        Columns: ``as_edited``, with every other feature held where it was, as a
        counterfactual assumes; and ``with_knock_on``, when everything the changes cause
        responds too (more practice also raises the quiz score).
        """
        X = self.X_test
        if len(edited) != len(X):
            raise ValueError(f"expected {len(X)} test students, got {len(edited)}")
        noise = SCENARIOS[self.scenario].label_noise
        new, old = edited[FEATURE_COLUMNS].to_numpy(float), X.to_numpy(float)
        edits = pd.DataFrame(
            np.where(new != old, new, np.nan), columns=FEATURE_COLUMNS, index=self.test
        )
        edits = edits.dropna(axis=1, how="all")
        after = sample_after(len(self.cohort), self.seed, edits, self.scenario)
        return pd.DataFrame(
            {
                "as_edited": true_p_mastery(edited, noise),
                "with_knock_on": after[TRUE_P_COLUMN].to_numpy(float)[self.test],
            },
            index=X.index,
        )


def make_course(
    n_train: int = 1800, n_test: int = 600, seed: int = 0, scenario: str = "baseline"
) -> Course:
    """A fresh simulated course: the same arguments always give the same students."""
    cohort = sample(n_train + n_test, seed, scenario)
    train = np.arange(n_train)
    return Course(
        cohort=cohort,
        train=train,
        test=np.arange(n_train, n_train + n_test),
        seed=seed,
        scenario=scenario,
        background=default_background(cohort.iloc[train][FEATURE_COLUMNS], seed),
    )


def default_background(X_train: pd.DataFrame, seed: int, size: int = BACKGROUND_SIZE):
    return X_train.sample(n=min(size, len(X_train)), random_state=seed)


# ── Explanations ──────────────────────────────────────────────────────────────


def score_explanations(
    attributions: Any,
    truth: pd.DataFrame,
    k: int = 3,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Score (students × features) attributions, columns in the order of ``truth``.

    ``local``: means over students, with bootstrap intervals over students.
        rank_correlation   Kendall's τ between the explanation's ranking of the features
                           and the true one (1 = the same, 0 = unrelated)
        top_k_precision    how many of the k truly most important features it names in its
                           own top k, over k
        right_direction    of the features it names, the share that truly push that way
        wrong_reason       the share of students given at least one reason, among the top k,
                           that truly pushes the other way or has no effect at all
    ``same_for_everyone``: the rank correlation and precision a single list would get, by
        giving every student the method's average importances. An explanation that does not
        beat it says nothing particular about the student.
    ``global``: the same two scores for the average importances, and ``credit_to_null``, the
        share of all credit given to features that truly have no direct effect.
    """
    phi, true = np.asarray(attributions, dtype=float), truth.to_numpy(float)
    everyone = np.broadcast_to(np.abs(phi).mean(axis=0), phi.shape)
    return {
        "n_students": len(phi),
        "local": mean_intervals(local_scores(phi, true, k), n_boot, level, seed),
        "same_for_everyone": {
            "rank_correlation": float(np.nanmean(rank_agreement(everyone, true))),
            "top_k_precision": float(top_k_precision(everyone, true, k).mean()),
        },
        "global": _global_scores(phi, true, list(truth.columns), k, n_boot, level, seed),
    }


def local_scores(phi: np.ndarray, true: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """The four local measures of ``score_explanations``, per student."""
    right = sign_agreement(phi, true, k)
    return {
        "rank_correlation": rank_agreement(phi, true),
        "top_k_precision": top_k_precision(phi, true, k),
        "right_direction": right,
        "wrong_reason": np.where(np.isnan(right), np.nan, right < 1.0),
    }


def _global_scores(
    phi: np.ndarray,
    true: np.ndarray,
    names: list[str],
    k: int,
    n_boot: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    null = np.array([n in NULL_FEATURES for n in names])

    def measures(weights: np.ndarray) -> dict[str, np.ndarray]:
        size, true_size = weights @ np.abs(phi), weights @ np.abs(true)
        return {
            "rank_correlation": rank_agreement(size, true_size),
            "top_k_precision": top_k_precision(size, true_size, k),
            "credit_to_null": size[:, null].sum(axis=1) / size.sum(axis=1),
        }

    return weighted_intervals(measures, len(phi), n_boot, level, seed)


# ── Recommendations ───────────────────────────────────────────────────────────


def recommendation_outcomes(
    course: Course,
    edited: pd.DataFrame,
    before: np.ndarray,
    after: np.ndarray,
    steps: np.ndarray,
    cfg: CounterfactualConfig | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """
    What each piece of advice was worth, per test student, in P(mastery).

    ``edited`` holds the test students' features after following the advice; ``before`` and
    ``after`` are what the model predicts for them; ``steps`` is how many steps of
    ``CounterfactualConfig.step_sizes`` the advice takes. Columns:

        promised        the rise the model predicts
        true_gain       the rise in the true P(mastery), other features held where they were
        knock_on_gain   the same when what the changes cause responds too
        best_gain       the rise from the best advice of as many steps, which only someone
                        who knows the true model could give
        random_gain     the rise from as many steps chosen at random (averaged over draws)
    """
    cfg = cfg or CounterfactualConfig()
    X = course.X_test
    noise = SCENARIOS[course.scenario].label_noise

    def true_p(values: pd.DataFrame) -> np.ndarray:
        return true_p_mastery(values, noise)

    outcome = course.outcome(edited)
    start = true_p(X)
    best = greedy_search(true_p, X, cfg, budget=steps)
    return pd.DataFrame(
        {
            "steps": np.asarray(steps, dtype=int),
            "p_before": before,
            "p_after": after,
            "true_before": start,
            "true_after": outcome["as_edited"].to_numpy(),
            "knock_on_after": outcome["with_knock_on"].to_numpy(),
            "promised": np.asarray(after) - np.asarray(before),
            "true_gain": outcome["as_edited"].to_numpy() - start,
            "knock_on_gain": outcome["with_knock_on"].to_numpy() - start,
            "best_gain": best.after - start,
            "random_gain": _random_advice(true_p, X, np.asarray(steps, dtype=int), cfg, seed)
            - start,
        },
        index=X.index,
    )


def _random_advice(
    true_p: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    steps: np.ndarray,
    cfg: CounterfactualConfig,
    seed: int,
) -> np.ndarray:
    """The true P(mastery) after ``steps`` steps on features drawn at random, averaged."""
    rng = np.random.default_rng(seed)
    features = list(cfg.step_sizes)
    total = np.zeros(len(X))
    for _ in range(RANDOM_DRAWS):
        x = X.astype(float)
        for i in range(int(steps.max(initial=0))):
            pick = rng.integers(len(features), size=len(x))
            for j, f in enumerate(features):
                move = (steps > i) & (pick == j)
                x[f] = np.where(move, step(x[f].to_numpy(), f, cfg), x[f])
        total += true_p(x)
    return total / RANDOM_DRAWS


def score_recommendations(
    outcomes: pd.DataFrame,
    threshold: float,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Summary of ``recommendation_outcomes`` over the flagged students (those the model puts
    below ``threshold``) with bootstrap intervals.

    advised            share of flagged students the search found any advice for
    reaches_threshold  share whom the advice takes to on track, says the model

    and, over the students who were advised:

    promised, true_gain, knock_on_gain, best_gain, random_gain   mean rises in P(mastery)
    delivered            true_gain / promised: the share of the promise that is real
    delivered_knock_on   the same, counting what the changes cause in turn
    share_of_best        true_gain / best_gain
    no_real_gain         share whose true P(mastery) rises by less than one point
    truly_on_track       of those the model then calls on track, the share whose true
                         P(mastery) is at the threshold or above
    """
    flagged = outcomes[outcomes["p_before"] < threshold]
    advised = flagged["steps"].to_numpy() > 0
    reached = (flagged["p_after"] >= threshold).to_numpy()
    if not advised.any():
        return {"n_flagged": len(flagged), "n_advised": 0, "metrics": {}}
    gains = ["promised", "true_gain", "knock_on_gain", "best_gain", "random_gain"]
    values = flagged[gains].to_numpy(float)
    nothing = (flagged["true_gain"] < MIN_REAL_GAIN).to_numpy()
    truly = (flagged["true_after"] >= threshold).to_numpy()

    def measures(w: np.ndarray) -> dict[str, np.ndarray]:
        n, n_advised, n_reached = w.sum(axis=1), w @ advised, w @ reached
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = {
                g: (w @ (v * advised)) / n_advised for g, v in zip(gains, values.T, strict=True)
            }
            return {
                "advised": n_advised / n,
                "reaches_threshold": n_reached / n,
                **mean,
                "delivered": mean["true_gain"] / mean["promised"],
                "delivered_knock_on": mean["knock_on_gain"] / mean["promised"],
                "share_of_best": mean["true_gain"] / mean["best_gain"],
                "no_real_gain": (w @ (nothing & advised)) / n_advised,
                "truly_on_track": (w @ (truly & reached)) / n_reached,
            }

    return {
        "n_flagged": len(flagged),
        "n_advised": int(advised.sum()),
        "n_reached": int(reached.sum()),
        **weighted_intervals(measures, len(flagged), n_boot, level, seed),
    }


# ── Interactions ──────────────────────────────────────────────────────────────


def interaction_strengths(
    output: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    background: pd.DataFrame,
    chunk_rows: int = 200_000,
) -> pd.DataFrame:
    """
    How strongly ``output`` (a model's log-odds) makes each pair of features interact.

    For a pair (a, b) and a student, the interaction is what knowing both adds beyond
    knowing each: v(ab) − v(a) − v(b) + v(∅), where v(S) is the mean output over the
    background students with the features in S set to the student's values. The strength is
    its root mean square over the students in X. It is zero for every pair of a model that
    adds its features up, whatever the shape of each feature's effect.
    Returns one row per pair, strongest first: ``feature_a``, ``feature_b``, ``strength``
    and ``share`` of the sum of strengths (0 when nothing interacts).
    """
    columns = list(X.columns)
    x, bg = X.to_numpy(float), background[columns].to_numpy(float)
    n, m, d = len(x), len(bg), len(columns)

    def value(known: tuple[int, ...]) -> np.ndarray:
        out = np.empty(n)
        rows = max(1, chunk_rows // m)
        for s in range(0, n, rows):
            part = x[s : s + rows]
            Z = np.repeat(bg[None], len(part), axis=0)
            for j in known:
                Z[:, :, j] = part[:, j][:, None]
            frame = pd.DataFrame(Z.reshape(-1, d), columns=columns)
            out[s : s + rows] = np.asarray(output(frame)).reshape(len(part), m).mean(axis=1)
        return out

    nothing = float(np.mean(output(background[columns])))
    alone = [value((j,)) for j in range(d)]
    rows = []
    for a, b in combinations(range(d), 2):
        extra = value((a, b)) - alone[a] - alone[b] + nothing
        strength = float(np.sqrt(np.mean(extra**2)))
        # Sums of thousands of terms leave rounding noise where the true answer is zero
        rows.append((columns[a], columns[b], strength if strength > 1e-9 else 0.0))
    out = pd.DataFrame(rows, columns=["feature_a", "feature_b", "strength"])
    total = out["strength"].sum()
    out["share"] = out["strength"] / total if total > 0 else 0.0
    return out.sort_values("strength", ascending=False, kind="stable", ignore_index=True)


def score_interactions(strengths: pd.DataFrame, top: int = 3) -> dict[str, Any]:
    """
    Where the true pair stands among a model's interactions: its rank (None when the model
    has none, or gives it exactly zero), its share of their total strength, and the
    model's ``top`` strongest pairs.
    """
    ((a, b),) = TRUE_PAIRS
    is_true = [{r.feature_a, r.feature_b} == {a, b} for r in strengths.itertuples()]
    at = is_true.index(True)
    row = strengths.iloc[at]
    present = strengths[strengths["strength"] > 0]
    return {
        "n_pairs": len(present),
        "true_pair_rank": at + 1 if row["strength"] > 0 else None,
        "true_pair_strength": float(row["strength"]),
        "true_pair_share": float(row["share"]),
        "strongest": [
            {
                "features": [r["feature_a"], r["feature_b"]],
                "strength": float(r["strength"]),
                "share": float(r["share"]),
            }
            for r in present.head(top).to_dict("records")
        ],
    }


def true_interaction_strength(X: pd.DataFrame, background: pd.DataFrame) -> dict[str, Any]:
    """The simulator's own interactions, measured the same way: one pair, all the strength."""
    return score_interactions(interaction_strengths(true_logit, X, background))
