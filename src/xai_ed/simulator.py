"""
simulator.py — Simulator 2.0: students drawn from a structural causal model.

Every variable is generated from its causal parents only, in the order of an explicit
graph (``NODES``): an equation is handed its declared parents and nothing else. The
mastery label depends on the ten recorded features through a known function
(``TRUE_TERMS``), so the simulator returns what real data never can: each student's
true P(mastery), and each feature's true contribution to it (``true_effects``).

Causal graph (parents → child)::

    ses_index, first_gen                 → stress_index, prereq_mastery
    ses_index                            → device_reliability
    ses_index, stress_index              → study_time_min, attendance_rate
    device_reliability, study_time_min,
        prereq_mastery                   → practice_completion_rate
    prereq_mastery, first_gen            → hint_usage_rate
    practice_completion_rate, first_gen  → quiz_attempts
    device_reliability, stress_index     → days_since_last_activity
    prereq_mastery, practice_completion_rate,
        study_time_min, hint_usage_rate  → avg_quiz_score
    nine of the ten features             → mastery

Two variables are deliberate test cases for explanations and fairness:

- ``device_reliability`` has **no direct effect** on mastery. It matters only through
  practice completion and inactivity, so its true contribution is exactly zero.
- ``gender`` affects nothing. Any gap a model shows between genders is the model's.

Measurement window: the features summarize weeks 1–6 of a 12-week course and mastery
is the end-of-course result. Unobserved causes of the outcome (motivation, luck) are
folded into the Bernoulli draw of the label, and a small share of recorded labels is
flipped (label noise), so even the true probability cannot predict every student.
The weeks themselves are in ``weekly.py``: records for each week that add up exactly to
these features, from which the features known at an earlier week are rebuilt.

Each node draws its noise from its own random stream, and draws whose distribution
depends on the parents use the inverse CDF of a fixed uniform. A scenario that
intervenes on one node therefore leaves every other student and every non-descendant
untouched: with the same seed, ``device_loan`` is the ``baseline`` cohort with devices
lent, and the two datasets give each student's causal effect of the loan.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .config import FEATURE_COLUMNS

ScenarioName = Literal["baseline", "new_cohort", "device_loan"]
Values = dict[str, np.ndarray]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ── Scenarios ─────────────────────────────────────────────────────────────────


def _lend_devices(value: np.ndarray, values: Values) -> np.ndarray:
    """do(device_reliability := max(device_reliability, 0.9)) for the bottom SES third."""
    return np.where(values["ses_index"] < 1 / 3, np.maximum(value, 0.9), value)


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    ses_beta: tuple[float, float] = (2.0, 2.0)
    first_gen_rate: float = 0.35
    label_noise: float = 0.03
    # node → function(value from its equation, values so far) → value after the intervention
    interventions: Mapping[str, Callable[[np.ndarray, Values], np.ndarray]] = field(
        default_factory=dict
    )


SCENARIOS: dict[str, Scenario] = {
    "baseline": Scenario("baseline", "The reference cohort."),
    "new_cohort": Scenario(
        "new_cohort",
        "Distribution shift: a poorer cohort (SES ~ Beta(1.6, 2.4), mean 0.40) with more "
        "first-generation students (50%). Every causal mechanism is unchanged; only the "
        "mix of students moves.",
        ses_beta=(1.6, 2.4),
        first_gen_rate=0.50,
    ),
    "device_loan": Scenario(
        "device_loan",
        "Policy change: students in the bottom SES third are lent a reliable device "
        "(device reliability at least 0.9). The effect flows through practice completion "
        "and activity to mastery; everything else is the baseline cohort.",
        interventions={"device_reliability": _lend_devices},
    ),
}


# ── Structural equations ──────────────────────────────────────────────────────
# Each takes (parents, rng, n, scenario). Shifts are centred near the population
# means, so the marginal distributions stay close to the first simulator's.

Equation = Callable[[Values, np.random.Generator, int, Scenario], np.ndarray]


def _gender(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return rng.integers(0, 3, size=n)  # 0 = female, 1 = male, 2 = non-binary


def _ses(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return rng.beta(*sc.ses_beta, size=n)


def _first_gen(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (rng.random(n) < sc.first_gen_rate).astype(int)


def _stress(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return rng.beta(2.0, 2.2, n) + 0.14 * (0.5 - pa["ses_index"]) + 0.05 * pa["first_gen"]


def _prereq(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.beta(2.5, 2.0, n)
        - 0.09 * pa["first_gen"] * rng.uniform(0.5, 1.5, n)
        + 0.08 * (pa["ses_index"] - 0.5)
    )


def _device(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return rng.beta(5.0, 1.8, n) - 0.4 * np.maximum(0.0, 0.5 - pa["ses_index"])


def _study(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.normal(225.0, 100.0, n)
        + 120.0 * (pa["ses_index"] - 0.5)
        - 160.0 * (pa["stress_index"] - 0.48)
    )


def _attendance(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.beta(4.0, 1.6, n) + 0.14 * (pa["ses_index"] - 0.5) - 0.12 * (pa["stress_index"] - 0.48)
    )


def _practice(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.beta(2.2, 1.8, n)
        + 0.35 * (pa["device_reliability"] - 0.72)
        + 0.0005 * (pa["study_time_min"] - 225.0)
        + 0.15 * (pa["prereq_mastery"] - 0.55)
    )


def _hints(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.beta(1.7, 3.0, n)
        + 0.06 * pa["first_gen"] * rng.uniform(0.5, 1.5, n)
        + 0.3 * (0.55 - pa["prereq_mastery"])
    )


def _attempts(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    # Inverse CDF of a fixed uniform: a change in practice moves each student's count
    # monotonically instead of reshuffling everyone's draws.
    lam = 1.8 + 4.5 * np.clip(pa["practice_completion_rate"], 0.0, 1.0)
    count = poisson.ppf(rng.random(n), lam)
    return count - pa["first_gen"] * (rng.random(n) < 0.4)


def _inactivity(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.gamma(2.2, 2.0, n)
        + 10.0 * np.maximum(0.0, 0.7 - pa["device_reliability"])
        + 4.0 * np.maximum(0.0, pa["stress_index"] - 0.5)
    )


def _quiz(pa: Values, rng: np.random.Generator, n: int, sc: Scenario) -> np.ndarray:
    return (
        rng.normal(0.0, 10.0, n)
        + 42.0
        + 28.0 * pa["prereq_mastery"]
        + 14.0 * pa["practice_completion_rate"]
        + 5.0 * np.log1p(pa["study_time_min"] / 60.0)
        - 14.0 * np.maximum(0.0, pa["hint_usage_rate"] - 0.4)
    )


# ── The true outcome model ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Term:
    """One part of the true log-odds of mastery: a main effect or a pairwise interaction."""

    features: tuple[str, ...]
    fn: Callable[..., np.ndarray]
    description: str


TRUE_TERMS: tuple[Term, ...] = (
    Term(
        ("study_time_min",),
        lambda s: 0.9 * np.log1p(s / 60.0),
        "Diminishing returns: the first hours of study matter most",
    ),
    Term(("avg_quiz_score",), lambda q: 0.045 * q, "Linear"),
    Term(
        ("prereq_mastery",),
        lambda m: 0.8 * m - 6.0 * np.maximum(0.0, 0.4 - m),
        "Threshold: prerequisite mastery below 0.4 is much harder to overcome",
    ),
    Term(
        ("practice_completion_rate", "prereq_mastery"),
        lambda p, m: 2.6 * p * m,
        "Interaction: practice pays off more on solid prerequisites",
    ),
    Term(("attendance_rate",), lambda a: 1.6 * a, "Linear"),
    Term(
        ("days_since_last_activity",),
        lambda d: -0.05 * d - 0.004 * d**2,
        "Accelerating: each extra day away costs more than the last",
    ),
    Term(
        ("stress_index",),
        lambda s: -6.0 * (s - 0.45) ** 2,
        "Inverted U: moderate stress is harmless, high stress hurts",
    ),
    Term(
        ("hint_usage_rate",),
        lambda h: -2.5 * np.maximum(0.0, h - 0.45),
        "Only heavy dependence on hints hurts",
    ),
    Term(("quiz_attempts",), lambda k: 0.12 * np.log1p(k), "Diminishing returns"),
)
# Sets the baseline mastery rate to about 76%, as in the first simulator.
INTERCEPT = -3.9

OUTCOME_PARENTS = tuple(dict.fromkeys(f for t in TRUE_TERMS for f in t.features))


def _features(X: pd.DataFrame | Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {f: np.asarray(X[f], dtype=float) for f in OUTCOME_PARENTS}


def true_logit(X: pd.DataFrame | Mapping[str, Any]) -> np.ndarray:
    """True log-odds of mastery before label noise, from the ten recorded features."""
    x = _features(X)
    z = np.full(len(next(iter(x.values()))), INTERCEPT)
    for term in TRUE_TERMS:
        z = z + term.fn(*(x[f] for f in term.features))
    return z


def true_p_mastery(
    X: pd.DataFrame | Mapping[str, Any], label_noise: float = SCENARIOS["baseline"].label_noise
) -> np.ndarray:
    """
    The probability that a student's *recorded* label is mastery: the Bayes-optimal
    prediction, which no model can beat on average.
    """
    return label_noise + (1.0 - 2.0 * label_noise) * _sigmoid(true_logit(X))


def true_effects(X: pd.DataFrame, background: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Each feature's exact interventional SHAP value for the true log-odds (before label
    noise), relative to ``background``, and the base value (the background's mean
    log-odds). For every student, base + the row sum equals ``true_logit``.

    The true model has only main effects and pairwise interactions, so the Shapley
    values have a closed form: a main effect g(x) contributes g(x) − E[g]; an
    interaction h(a, b) is split between a and b as the two-player Shapley value.
    ``device_reliability`` has no term, so its effect is exactly zero.
    """
    x, b = _features(X), _features(background)
    phi = {f: np.zeros(len(X)) for f in FEATURE_COLUMNS}
    for term in TRUE_TERMS:
        if len(term.features) == 1:
            (f,) = term.features
            phi[f] += term.fn(x[f]) - term.fn(b[f]).mean()
        elif len(term.features) == 2:
            fa, fb = term.features
            v_none = term.fn(b[fa], b[fb]).mean()
            v_a = term.fn(x[fa][:, None], b[fb][None, :]).mean(axis=1)  # a known
            v_b = term.fn(b[fa][None, :], x[fb][:, None]).mean(axis=1)  # b known
            v_ab = term.fn(x[fa], x[fb])
            phi[fa] += 0.5 * ((v_a - v_none) + (v_ab - v_b))
            phi[fb] += 0.5 * ((v_b - v_none) + (v_ab - v_a))
        else:  # pragma: no cover - guarded by the tests
            raise NotImplementedError("true terms have one or two features")
    index = X.index if isinstance(X, pd.DataFrame) else None
    return pd.DataFrame(phi, index=index), float(true_logit(background).mean())


# ── The graph and sampling ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Node:
    name: str
    parents: tuple[str, ...]
    equation: Equation
    bounds: tuple[float, float] | None = None
    decimals: int | None = None  # recorded precision; None keeps integers as they are


NODES: tuple[Node, ...] = (
    Node("gender", (), _gender),
    Node("ses_index", (), _ses, (0.0, 1.0), 3),
    Node("first_gen", (), _first_gen),
    Node("stress_index", ("ses_index", "first_gen"), _stress, (0.0, 1.0), 3),
    Node("prereq_mastery", ("ses_index", "first_gen"), _prereq, (0.0, 1.0), 3),
    Node("device_reliability", ("ses_index",), _device, (0.0, 1.0), 3),
    Node("study_time_min", ("ses_index", "stress_index"), _study, (0.0, 900.0), 1),
    Node("attendance_rate", ("ses_index", "stress_index"), _attendance, (0.0, 1.0), 3),
    Node(
        "practice_completion_rate",
        ("device_reliability", "study_time_min", "prereq_mastery"),
        _practice,
        (0.0, 1.0),
        3,
    ),
    Node("hint_usage_rate", ("prereq_mastery", "first_gen"), _hints, (0.0, 1.0), 3),
    Node("quiz_attempts", ("practice_completion_rate", "first_gen"), _attempts, (0.0, 25.0), None),
    Node(
        "days_since_last_activity",
        ("device_reliability", "stress_index"),
        _inactivity,
        (0.0, 30.0),
        1,
    ),
    Node(
        "avg_quiz_score",
        ("prereq_mastery", "practice_completion_rate", "study_time_min", "hint_usage_rate"),
        _quiz,
        (0.0, 100.0),
        1,
    ),
)


def sample(n: int, seed: int, scenario: Scenario | str = "baseline") -> pd.DataFrame:
    """
    ``n`` students from the causal graph under ``scenario``: demographics, the ten
    features, the recorded ``mastery`` label and ``true_p_mastery``.

    Features are rounded to their recorded precision as they are generated, so the
    label and the truth depend on exactly the values a model sees.
    """
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    streams = np.random.SeedSequence(seed).spawn(len(NODES) + 1)
    values: Values = {}
    for node, stream in zip(NODES, streams, strict=False):
        parents = {p: values[p] for p in node.parents}
        value = np.asarray(node.equation(parents, np.random.default_rng(stream), n, sc))
        if node.bounds is not None:
            value = np.clip(value, *node.bounds)
        if node.name in sc.interventions:
            value = sc.interventions[node.name](value, values)
        if node.decimals is not None:
            value = np.round(value, node.decimals)
        values[node.name] = value

    p_true = true_p_mastery(values, sc.label_noise)
    u = np.random.default_rng(streams[-1]).random(n)
    mastery = (u < p_true).astype(int)

    return pd.DataFrame(
        {
            **{f: values[f] for f in FEATURE_COLUMNS},
            "mastery": mastery,
            "gender": values["gender"].astype(int),
            "ses_index": values["ses_index"],
            "first_gen": values["first_gen"].astype(int),
            "true_p_mastery": np.round(p_true, 6),
        }
    ).astype({"quiz_attempts": int})


def sample_after(
    n: int, seed: int, edits: pd.DataFrame, scenario: Scenario | str = "baseline"
) -> pd.DataFrame:
    """
    The cohort ``sample(n, seed, scenario)`` returns, had some students behaved differently:
    each student's own counterfactual under do(feature := value).

    ``edits`` is indexed by row position in the cohort, one column per feature changed,
    NaN where a student keeps their own value. Everything a change causes responds to it
    (more practice also raises the quiz score) while each student keeps their own luck,
    because every node draws the same noise as before. An edited feature stays at the value
    it is given, whatever its causes do; students without edits are unchanged.
    """
    unknown = set(edits.columns) - {node.name for node in NODES}
    if unknown:
        raise ValueError(f"not simulated: {sorted(unknown)}")
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    interventions = dict(sc.interventions)
    for name in edits.columns:
        target = np.full(n, np.nan)
        target[edits.index.to_numpy(int)] = edits[name].to_numpy(float)
        interventions[name] = _set_values(target, sc.interventions.get(name))
    return sample(n, seed, replace(sc, interventions=interventions))


def _set_values(
    target: np.ndarray, first: Callable[[np.ndarray, Values], np.ndarray] | None
) -> Callable[[np.ndarray, Values], np.ndarray]:
    """An intervention that sets the values given and keeps the rest (after ``first``)."""

    def intervene(value: np.ndarray, values: Values) -> np.ndarray:
        own = value if first is None else first(value, values)
        return np.where(np.isnan(target), own, target)

    return intervene
