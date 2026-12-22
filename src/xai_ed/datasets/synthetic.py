"""
synthetic.py — The simulated students of the main pipeline, as a dataset.

Its results on the leaderboard are the main pipeline's own (``metrics.json`` and
``fairness.json``): the models are not trained a second time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import FEATURE_COLUMNS, ID_COLUMN, MISSING_RECORDS, TARGET_COLUMN
from ..data_loader import load_frame
from .base import DatasetAdapter, DatasetSpec, Demographic, Feature, PredictionPoint

GENDER = {0: "female", 1: "male", 2: "non-binary"}
YES_NO = {0: "no", 1: "yes"}

_FEATURES: dict[str, tuple[str, str, float, float | None]] = {
    "study_time_min": ("Study time", "minutes studied per week", 0, None),
    "practice_completion_rate": ("Practice completed", "share of practice done", 0, 1),
    "avg_quiz_score": ("Average quiz score", "mean of the weekly quizzes", 0, 100),
    "quiz_attempts": ("Quiz attempts", "attempts so far", 0, None),
    "hint_usage_rate": ("Hints used", "share of problems solved with a hint", 0, 1),
    "attendance_rate": ("Attendance", "share of sessions attended", 0, 1),
    "days_since_last_activity": ("Days since last activity", "at the prediction week", 0, None),
    "stress_index": ("Stress", "enrolment survey, 0 to 1", 0, 1),
    "prereq_mastery": ("Prerequisite knowledge", "placement check, 0 to 1", 0, 1),
    "device_reliability": ("Device reliability", "enrolment survey, 0 to 1", 0, 1),
}

SPEC = DatasetSpec(
    key="synthetic",
    title="Simulated course",
    summary="Students drawn from the project's causal simulator, whose true risk is known.",
    at_risk="did not reach mastery by the end of the course",
    features=tuple(
        Feature(name, *_FEATURES[name], nullable=name in MISSING_RECORDS)
        for name in FEATURE_COLUMNS
    ),
    demographics=(
        Demographic("gender", "Gender", tuple(GENDER.values())),
        Demographic("ses_index", "Socioeconomic status"),
        Demographic("first_gen", "First-generation student", tuple(YES_NO.values())),
    ),
    points=(PredictionPoint("window", "End of the measurement window", tuple(FEATURE_COLUMNS)),),
    evaluation="pipeline",
)


def read(folder: Path) -> dict[str, pd.DataFrame]:
    df = load_frame(folder / "student_data.csv")
    out = df[[ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    out["gender"] = df["gender"].map(GENDER)
    out["ses_index"] = df["ses_index"]
    out["first_gen"] = df["first_gen"].map(YES_NO)
    return {"window": out}


ADAPTER = DatasetAdapter(SPEC, read)
