"""
weekly.py — Week-by-week student records, and what is known at a given week.

The simulator's ten features summarize the measurement window, weeks 1–6 of a 12-week
course, and the outcome is the end-of-course result. This module spreads each student's
window over the six weeks it summarizes, so a model can be built at the end of any week
*k* from what has been recorded by then (the **prediction week**).

How a student's weeks are drawn
-------------------------------
Each student has an engagement trend shared by their behaviours: some start strong and
fade, others warm up. Stress makes a fade more likely (a stressed student's early weeks
look better than their window as a whole). On top of the trend each week has its own
noise. The weekly values are then constrained so that the window reproduces the student's
recorded features **exactly**: at week 6 every feature equals the simulator's, so the
outcome model, the true P(mastery) and every earlier result are unchanged.

========================  =====================================  ======================
Feature                   Each week records                      Known at week k
========================  =====================================  ======================
study_time_min            minutes studied that week              mean of weeks 1..k
practice_completion_rate  share of that week's practice done     mean of weeks 1..k
avg_quiz_score            that week's quiz score                 mean of weeks 1..k
hint_usage_rate           share of that week's problems hinted   mean of weeks 1..k
attendance_rate           share of that week's sessions          mean of weeks 1..k
quiz_attempts             quiz attempts that week                total of weeks 1..k
days_since_last_activity  days since last activity, end of week  its value at week k
prereq_mastery            placement test before week 1           always
stress_index              survey at enrolment                    always
device_reliability        survey at enrolment                    always
========================  =====================================  ======================

Activity is a renewal process run backwards: a student's last activity in the window falls
``days_since_last_activity`` days before the end of week 6, and the gaps before it are
fairly regular (gamma, shape 4). The feature is a trait of the student, so the mean gap is
the one at which the days since last activity, at a random moment, average the student's
feature: a student who disappears at the end was already sporadic. The days since last
activity at the end of each week follow from the activity times. Two limits are real:
nobody can be inactive for more than 7 days at the end of week 1, and a student last active
``d`` > 7 days before the end of week 6 was inactive for exactly ``d - 7`` days at the end
of week 5.

Before week 6 a model sees less than the outcome depends on, so the true P(mastery) is
an oracle that knows the whole window: the best possible model at week 6, an upper bound
earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COURSE_WEEKS, FEATURE_COLUMNS, ID_COLUMN, WINDOW_WEEKS
from .simulator import NODES

__all__ = ["COURSE_WEEKS", "WINDOW_WEEKS", "features_at_week", "weekly_records"]

DAYS_PER_WEEK = 7

# Weekly behaviours: feature → (weekly column, spread of a week around the window mean in
# the feature's units, direction of the engagement trend, bounds, the feature's decimals).
# Weekly values keep one more decimal than the feature, so their mean rounds back to it.
MEAN_FEATURES: dict[str, tuple[str, float, float, tuple[float, float], int]] = {
    "study_time_min": ("study_time_min", 55.0, 1.0, (0.0, 900.0), 1),
    "practice_completion_rate": ("practice_completion_rate", 0.12, 1.0, (0.0, 1.0), 3),
    "avg_quiz_score": ("quiz_score", 8.0, 1.0, (0.0, 100.0), 1),
    "hint_usage_rate": ("hint_usage_rate", 0.08, -1.0, (0.0, 1.0), 3),
    "attendance_rate": ("attendance_rate", 0.10, 1.0, (0.0, 1.0), 3),
}
COUNT_FEATURES = {"quiz_attempts": "quiz_attempts"}
STATE_FEATURES = {"days_since_last_activity": "days_since_last_activity"}
STATIC_FEATURES = ["prereq_mastery", "stress_index", "device_reliability"]
WEEKLY_COLUMNS = [
    ID_COLUMN,
    "week",
    *(col for col, *_ in MEAN_FEATURES.values()),
    *COUNT_FEATURES.values(),
    *STATE_FEATURES.values(),
]

# The weekly draws use their own stream, after the simulator's, so they never change it
_STREAM = len(NODES) + 1


def _within_bounds(mean: np.ndarray, dev: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """
    ``mean + c * dev`` with ``dev`` centred per student and the largest ``c`` in [0, 1]
    that keeps every week inside [lo, hi]: the window mean is kept exactly.
    """
    dev = dev - dev.mean(axis=1, keepdims=True)
    room_up = np.divide((hi - mean)[:, None], dev, out=np.full_like(dev, np.inf), where=dev > 1e-12)
    room_down = np.divide(
        (lo - mean)[:, None], dev, out=np.full_like(dev, np.inf), where=dev < -1e-12
    )
    c = np.minimum(1.0, np.minimum(room_up.min(axis=1), room_down.min(axis=1)))
    return mean[:, None] + c[:, None] * dev


GAP_SHAPE = 4.0  # regularity of the gaps between a student's activities
# Days since last activity at a random moment, as a share of the mean gap: a random moment
# falls in a gap picked by its length (mean (1 + 1/shape) × the mean gap), halfway on average
AGE_PER_GAP = (1.0 + 1.0 / GAP_SHAPE) / 2.0
MIN_GAP = 0.5  # days: at most two activities a day on average


def _activity(days_last: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Days since last activity at the end of each week, ending at ``days_last`` in week 6."""
    n = len(days_last)
    end = WINDOW_WEEKS * DAYS_PER_WEEK
    last = end - days_last  # the window's last activity, in days from the start
    mean_gap = np.maximum(days_last / AGE_PER_GAP, MIN_GAP)
    n_gaps = int(np.ceil(2 * end / mean_gap.min())) + 1
    gaps = rng.gamma(GAP_SHAPE, mean_gap[:, None] / GAP_SHAPE, (n, n_gaps))
    earlier = last[:, None] - np.cumsum(gaps, axis=1)
    times = np.concatenate([last[:, None], np.where(earlier >= 0.0, earlier, np.nan)], axis=1)
    out = np.empty((n, WINDOW_WEEKS))
    for k in range(1, WINDOW_WEEKS + 1):
        t = k * DAYS_PER_WEEK
        latest = np.where(times <= t, times, -np.inf).max(axis=1)
        # no activity yet: the days since the course started
        out[:, k - 1] = np.minimum(np.where(np.isfinite(latest), t - latest, t), 30.0)
    out[:, -1] = days_last  # exact at the end of the window
    return out


def weekly_records(students: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Weeks 1–6 for every student of ``generate_student_dataset(n, seed, scenario)``, one
    row per student and week (``WEEKLY_COLUMNS``). The window means, total quiz attempts
    and the final days since last activity reproduce the student's features.
    """
    n = len(students)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(_STREAM + 1)[_STREAM])
    weeks = np.arange(1, WINDOW_WEEKS + 1)
    t = np.linspace(-1.0, 1.0, WINDOW_WEEKS)  # week 1 → -1, week 6 → 1
    stress = students["stress_index"].to_numpy(float)
    trend = rng.normal(0.0, 0.8, n) - 2.0 * (stress - 0.48)  # < 0: fading engagement

    cols: dict[str, np.ndarray] = {
        ID_COLUMN: np.repeat(students[ID_COLUMN].to_numpy(), WINDOW_WEEKS),
        "week": np.tile(weeks, n),
    }
    for feature, (col, spread, direction, (lo, hi), decimals) in MEAN_FEATURES.items():
        noise = rng.normal(0.0, 0.6, (n, WINDOW_WEEKS))
        dev = spread * (direction * trend[:, None] * t[None, :] + noise)
        mean = students[feature].to_numpy(float)
        values = np.clip(_within_bounds(mean, dev, lo, hi), lo, hi)
        cols[col] = (np.round(values, decimals + 1) + 0.0).ravel()  # + 0.0: no "-0.0"

    for feature, col in COUNT_FEATURES.items():
        weights = np.exp(0.35 * trend[:, None] * t[None, :])
        total = students[feature].to_numpy(int)
        cols[col] = rng.multinomial(total, weights / weights.sum(axis=1, keepdims=True)).ravel()

    for feature, col in STATE_FEATURES.items():
        days = _activity(students[feature].to_numpy(float), rng)
        cols[col] = (np.round(days, 1) + 0.0).ravel()

    return pd.DataFrame(cols, columns=WEEKLY_COLUMNS)


def features_at_week(students: pd.DataFrame, weekly: pd.DataFrame, week: int) -> pd.DataFrame:
    """
    ``students`` with each behavioural feature replaced by what was recorded by the end of
    ``week``. Everything else (IDs, the label, demographics, the true P(mastery)) is kept.
    At ``week = 6`` the features are the simulator's own.
    """
    if not 1 <= week <= WINDOW_WEEKS:
        raise ValueError(f"week must be between 1 and {WINDOW_WEEKS}, got {week}")
    seen = weekly[weekly["week"] <= week].groupby(ID_COLUMN, sort=False)
    out = students.copy()
    ids = out[ID_COLUMN]
    for feature, (col, _, _, _, decimals) in MEAN_FEATURES.items():
        out[feature] = np.round(ids.map(seen[col].mean()).to_numpy(float), decimals)
    for feature, col in COUNT_FEATURES.items():
        out[feature] = ids.map(seen[col].sum()).to_numpy(int)
    at_k = weekly[weekly["week"] == week].set_index(ID_COLUMN)
    for feature, col in STATE_FEATURES.items():
        out[feature] = ids.map(at_k[col]).to_numpy(float)
    assert set(FEATURE_COLUMNS) == {
        *MEAN_FEATURES,
        *COUNT_FEATURES,
        *STATE_FEATURES,
        *STATIC_FEATURES,
    }
    return out
