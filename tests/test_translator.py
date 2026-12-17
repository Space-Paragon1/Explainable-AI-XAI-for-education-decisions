"""
test_translator.py — Student wording, instructor reports and risk tiers.
"""

import re

import numpy as np
import pytest

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.translator import (
    STRUCTURAL_RESPONSES,
    risk_tier,
    summarize_for_instructor,
    summarize_shap_to_text,
)

FEATURE_VALUES = dict.fromkeys(FEATURE_COLUMNS, 0.5)

# Words that blame or label a student, or name a circumstance they don't control
FORBIDDEN_IN_STUDENT_TEXT = [
    "stress",
    "device",
    "internet",
    "wifi",
    "reliab",
    "fail",
    "lazy",
    "poor",
    "bad",
    "weak",
    "fault",
    "struggl",
    "at risk",
    "at-risk",
    "risk",
]


def shap_vector(**overrides):
    values = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    values.update(overrides)
    return [values[f] for f in FEATURE_COLUMNS]


def random_shap(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.5, size=len(FEATURE_COLUMNS)).tolist()


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("prob", [0.15, 0.6, 0.95])
def test_student_text_is_safe(seed, prob):
    text = summarize_shap_to_text(
        FEATURE_COLUMNS, FEATURE_VALUES, random_shap(seed), prob, threshold=0.8
    )
    lowered = text.lower()
    for word in FORBIDDEN_IN_STUDENT_TEXT:
        assert word not in lowered, f"{word!r} in: {text}"
    assert not re.search(r"\d", text), f"number in: {text}"


def test_structural_factors_are_never_suggested_to_students():
    sv = shap_vector(stress_index=-3.0, device_reliability=-2.0, study_time_min=-0.2)
    text = summarize_shap_to_text(FEATURE_COLUMNS, FEATURE_VALUES, sv, 0.2, threshold=0.8)
    assert "stress" not in text.lower()
    assert "device" not in text.lower()
    assert "extra study session" in text  # the actionable factor is still there


def test_student_framing_follows_the_threshold():
    sv = shap_vector(study_time_min=-0.5, attendance_rate=0.4)
    flagged = summarize_shap_to_text(FEATURE_COLUMNS, FEATURE_VALUES, sv, 0.7, threshold=0.8)
    on_track = summarize_shap_to_text(FEATURE_COLUMNS, FEATURE_VALUES, sv, 0.85, threshold=0.8)
    assert "building toward mastery" in flagged
    assert "on track" in on_track.lower()
    for text in (flagged, on_track):
        assert "What's working for you" in text
        assert "not a judgement about you" in text


def test_instructor_report_routes_structural_factors():
    sv = shap_vector(stress_index=-1.2, device_reliability=-0.8, avg_quiz_score=0.3)
    report = summarize_for_instructor(
        FEATURE_COLUMNS, FEATURE_VALUES, sv, 0.3, model_name="rf", threshold=0.8
    )
    assert "Structural factors" in report
    for feat in STRUCTURAL_FEATURES:
        assert STRUCTURAL_RESPONSES[feat] in report
    assert "High risk" in report
    assert "flagged below 0.800" in report


def test_instructor_report_without_structural_factors():
    sv = shap_vector(stress_index=0.2, study_time_min=-0.4)
    report = summarize_for_instructor(
        FEATURE_COLUMNS, FEATURE_VALUES, sv, 0.9, model_name="logreg", threshold=0.8
    )
    assert "None of them lowers this estimate" in report
    assert "On track" in report


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.8])
def test_risk_tier_agrees_with_the_flag(threshold):
    for p in np.linspace(0.0, 1.0, 101):
        tier = risk_tier(p, threshold)
        flagged = p < threshold
        assert (tier != "On track") == flagged
        if flagged:
            assert tier == ("High risk" if p < 0.5 else "Elevated risk")
