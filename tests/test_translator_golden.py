"""
test_translator_golden.py — Golden-file tests for student and instructor wording.

The exact text shown to students and instructors is pinned in tests/golden/. A
change to the wording fails here until it is reviewed and accepted with

    pytest tests/test_translator_golden.py --update-golden

and the updated golden files are committed with the change.
"""

from pathlib import Path

import pytest

from xai_ed.config import FEATURE_COLUMNS
from xai_ed.translator import summarize_for_instructor, summarize_shap_to_text

GOLDEN_DIR = Path(__file__).parent / "golden"
THRESHOLD = 0.80

VALUES = {
    "study_time_min": 140.0,
    "practice_completion_rate": 0.35,
    "avg_quiz_score": 58.0,
    "quiz_attempts": 3.0,
    "hint_usage_rate": 0.55,
    "attendance_rate": 0.62,
    "days_since_last_activity": 9.0,
    "stress_index": 0.81,
    "prereq_mastery": 0.41,
    "device_reliability": 0.45,
}

CASES = {
    # Strong student: every behaviour helps
    "on_track": {
        "values": {
            **VALUES,
            "study_time_min": 420.0,
            "avg_quiz_score": 88.0,
            "attendance_rate": 0.95,
            "practice_completion_rate": 0.9,
            "stress_index": 0.2,
            "device_reliability": 0.95,
        },
        "shap": [0.42, 0.35, 0.61, 0.05, 0.08, 0.30, 0.12, 0.04, 0.22, 0.03],
        "prob": 0.94,
    },
    # Flagged, but more likely than not to master (elevated risk)
    "elevated_risk": {
        "values": VALUES,
        "shap": [-0.21, -0.18, 0.25, 0.02, -0.06, -0.14, -0.09, -0.11, 0.10, -0.05],
        "prob": 0.68,
    },
    # High risk, with structural factors (stress, device) among the largest
    "high_risk_structural": {
        "values": VALUES,
        "shap": [-0.35, -0.41, -0.52, -0.03, -0.12, -0.30, -0.25, -0.48, -0.33, -0.44],
        "prob": 0.27,
    },
}

COUNTERFACTUAL = {
    "base_prob": 0.27,
    "status": "flipped",
    "edits": {"practice_completion_rate": 0.6, "attendance_rate": 0.8, "study_time_min": 240.0},
    "new_prob": 0.81,
    "delta_prob": 0.54,
    "steps_taken": 14,
    "threshold": THRESHOLD,
}


def _check(name, text, update):
    path = GOLDEN_DIR / f"{name}.txt"
    if update or not path.exists():
        path.write_text(text + "\n", encoding="utf-8")
        if not update:
            pytest.fail(
                f"Golden file {path.name} was missing and has been created; review and commit it."
            )
        return
    expected = path.read_text(encoding="utf-8").rstrip("\n")
    assert text == expected, (
        f"Wording changed for {name}. If intended, run with --update-golden and commit "
        f"tests/golden/{name}.txt."
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_student_text_matches_golden(case, update_golden):
    c = CASES[case]
    text = summarize_shap_to_text(
        FEATURE_COLUMNS, c["values"], c["shap"], c["prob"], threshold=THRESHOLD
    )
    _check(f"student_{case}", text, update_golden)


@pytest.mark.parametrize("case", sorted(CASES))
def test_instructor_text_matches_golden(case, update_golden):
    c = CASES[case]
    cf = COUNTERFACTUAL if case == "high_risk_structural" else None
    text = summarize_for_instructor(
        FEATURE_COLUMNS,
        c["values"],
        c["shap"],
        c["prob"],
        model_name="rf",
        counterfactual=cf,
        threshold=THRESHOLD,
    )
    _check(f"instructor_{case}", text, update_golden)
