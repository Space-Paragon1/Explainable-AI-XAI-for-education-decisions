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


def test_values_and_rules_in_words():
    from xai_ed.rules import Condition, Rule
    from xai_ed.translator import describe_rule, describe_value

    assert describe_value("attendance_rate", 0.724) == "72%"
    assert describe_value("avg_quiz_score", 70.4) == "70/100"
    assert describe_value("study_time_min", 180.2) == "180 min/wk"
    assert describe_value("stress_index", 0.4) == "0.40"
    assert describe_value("stress_index", float("nan")) == "not recorded"
    conditions = (
        Condition("attendance_rate", "at most", 0.6),
        Condition("avg_quiz_score", "not recorded", float("nan")),
        Condition("quiz_attempts", "more than", 3),
    )
    rule = Rule(conditions, True, 0.97, 0.95, 0.1, 60, True)
    assert describe_rule(rule) == (
        "attendance at most 60%, average quiz score not recorded and quiz attempts above 3 attempts"
    )


def test_the_instructor_report_marks_uncertain_factors():
    from types import SimpleNamespace

    values = shap_vector(attendance_rate=-0.8, avg_quiz_score=0.3)
    margin = np.array(shap_vector(attendance_rate=0.2, avg_quiz_score=0.5))
    confidence = SimpleNamespace(margin=margin, same_main_reason=0.75, n_refits=20, level=0.95)
    text = summarize_for_instructor(
        FEATURE_COLUMNS, FEATURE_VALUES, values, 0.4, "rf", threshold=0.8, confidence=confidence
    )
    assert "same main factor in 15 of 20 models" in text
    lines = {line.split(".")[0].strip(): line for line in text.splitlines() if "SHAP=" in line}
    assert "±0.2000  (lowers the estimate)" in lines["1"]
    assert "±0.5000  (raises the estimate; uncertain)" in lines["2"]
