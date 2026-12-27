"""
missingness.py — records that go missing not at random, with the mechanism known.

In a real course three records go missing, each more often for the students it would show
to be struggling:

=================  ====================================  ====================================
Record             Features                              More likely missing when
=================  ====================================  ====================================
Enrolment survey   ``stress_index``,                     stress is high (the value itself),
                   ``device_reliability``                SES is low
Placement check    ``prereq_mastery``                    prerequisite mastery is low (the
                                                         value itself), first generation
Weekly quiz        one week of ``avg_quiz_score``        that week's score would be low (the
                                                         value itself), study time is low
=================  ====================================  ====================================

Each mechanism depends on the value that goes missing, so the observed data alone cannot
recover it: the records are missing not at random (Rubin, 1976). Activity logs (study time,
practice, attempts, hints, inactivity) and attendance are recorded automatically and never
go missing.

A skipped quiz removes one week's score. ``avg_quiz_score`` is then the mean of the quizzes
taken, which flatters a student who skips the weeks they would do badly, and it is missing
only when no quiz was taken by the prediction week.

Each mechanism is a fixed function of the values (standardized with the baseline cohort's
scales), so a more stressed cohort has more missing surveys. The draws use a random stream
of their own: the complete records are unchanged, and ``apply_missingness`` returns copies,
so the complete records stay available to measure what the missing ones cost.

Nobody can tell from real records how strongly a gap depends on the value that is missing.
``strength`` turns that up or down and leaves the share of missing records where it is, to see
which conclusions depend on it: 0 for not at all (gaps still follow SES, first generation and
study time), 1 for the mechanism above, 2 for twice as strongly.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import FEATURE_COLUMNS, ID_COLUMN, MISSING_RECORDS
from .data_gen import DatasetScenario, generate_student_dataset
from .simulator import NODES
from .weekly import WINDOW_WEEKS, features_at_week, weekly_records

__all__ = [
    "MAY_BE_MISSING",
    "MissingData",
    "apply_missingness",
    "missing_probabilities",
    "missing_records",
    "simulate_records",
]

MissingData = Literal["none", "mnar"]

SURVEY_FEATURES = ("stress_index", "device_reliability")
PLACEMENT_FEATURES = ("prereq_mastery",)
QUIZ_FEATURE = "avg_quiz_score"
QUIZ_COLUMN = "quiz_score"  # the weekly record behind avg_quiz_score
MAY_BE_MISSING = [*SURVEY_FEATURES, *PLACEMENT_FEATURES, QUIZ_FEATURE]
assert set(MAY_BE_MISSING) == set(MISSING_RECORDS)


# Log-odds of a missing record: intercept + Σ slope × (value - center) / scale.
# Centers and scales are the baseline cohort's (seed 42), fixed so that the mechanism is
# the same function in every scenario.
SURVEY = {"intercept": -2.2, "stress_index": (0.50, 0.22, 1.1), "ses_index": (0.50, 0.22, -0.5)}
PLACEMENT = {"intercept": -2.5, "prereq_mastery": (0.52, 0.22, -1.1), "first_gen": (0.0, 1.0, 0.5)}
QUIZ = {"intercept": -2.4, QUIZ_COLUMN: (70.0, 15.0, -1.1), "study_time_min": (220.0, 120.0, -0.5)}

OWN_VALUE = ("stress_index", "prereq_mastery", QUIZ_COLUMN)  # what the missing record would say

_STREAM = len(NODES) + 2  # after the simulator's nodes and the weekly records


def _logit(mechanism: dict, frame: pd.DataFrame, strength: float = 1.0) -> np.ndarray:
    z = np.full(len(frame), float(mechanism["intercept"]))
    for col, spec in mechanism.items():
        if col == "intercept":
            continue
        center, scale, slope = spec
        if col in OWN_VALUE:
            slope *= strength
        z += slope * (frame[col].to_numpy(float) - center) / scale
    return z


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _probability(mechanism: dict, frame: pd.DataFrame, strength: float) -> np.ndarray:
    p = _sigmoid(_logit(mechanism, frame))
    if strength == 1.0:
        return p
    # As many records missing as before, only for other students
    z, share = _logit(mechanism, frame, strength), p.mean()
    return _sigmoid(z + brentq(lambda shift: _sigmoid(z + shift).mean() - share, -30.0, 30.0))


def missing_probabilities(
    students: pd.DataFrame, weekly: pd.DataFrame, strength: float = 1.0
) -> dict[str, np.ndarray]:
    """
    P(record missing): ``survey`` and ``placement`` per student, ``quiz`` per weekly row.
    ``strength`` multiplies how much each depends on the value that goes missing.
    """
    return {
        "survey": _probability(SURVEY, students, strength),
        "placement": _probability(PLACEMENT, students, strength),
        "quiz": _probability(QUIZ, weekly, strength),
    }


def apply_missingness(
    students: pd.DataFrame, weekly: pd.DataFrame, seed: int, strength: float = 1.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The records an institution would hold: copies of ``students`` (the simulator's
    complete week-6 features) and ``weekly`` with the missing values set to NaN. The
    returned student features are rebuilt from the observed weeks, so
    ``avg_quiz_score`` is the mean of the quizzes taken.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(_STREAM + 1)[_STREAM])
    p = missing_probabilities(students, weekly, strength)
    # One uniform per record, drawn in a fixed order, so each mechanism has its own draws
    u_survey = rng.uniform(size=len(students))
    u_placement = rng.uniform(size=len(students))
    u_quiz = rng.uniform(size=len(weekly))

    observed = students.copy()
    observed.loc[u_survey < p["survey"], list(SURVEY_FEATURES)] = np.nan
    observed.loc[u_placement < p["placement"], list(PLACEMENT_FEATURES)] = np.nan
    weekly_observed = weekly.copy()
    weekly_observed.loc[u_quiz < p["quiz"], QUIZ_COLUMN] = np.nan
    return features_at_week(observed, weekly_observed, WINDOW_WEEKS), weekly_observed


def simulate_records(
    n: int,
    seed: int,
    scenario: DatasetScenario = "baseline",
    week: int = WINDOW_WEEKS,
    missing_data: MissingData = "none",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    The students and weekly records the settings describe: features as recorded by the
    end of ``week``, with records missing when ``missing_data="mnar"``. The legacy
    simulator has no weekly records (``None``) and no missing data.
    """
    df = generate_student_dataset(n=n, seed=seed, scenario=scenario)
    if scenario == "legacy":
        if missing_data != "none":
            raise ValueError("the legacy simulator has no weekly records to go missing")
        return df, None
    weekly = weekly_records(df, seed)
    if missing_data == "mnar":
        df, weekly = apply_missingness(df, weekly, seed)
    elif missing_data != "none":
        raise ValueError(f"Unknown missing_data: {missing_data!r}")
    return features_at_week(df, weekly, week), weekly


def missing_records(X: pd.DataFrame) -> pd.Series:
    """Per student, the records missing from ``X`` (``"enrolment survey, placement check"``)."""
    cols = [f for f in FEATURE_COLUMNS if f in X.columns]
    missing = X[cols].isna()

    def records(row: pd.Series) -> str:
        names = dict.fromkeys(MISSING_RECORDS.get(f, f) for f in cols if row[f])
        return ", ".join(names)

    index = X[ID_COLUMN] if ID_COLUMN in X.columns else X.index
    return pd.Series([records(r) for _, r in missing.iterrows()], index=index, dtype=str)
