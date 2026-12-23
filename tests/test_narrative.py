"""
test_narrative.py — The template is always faithful, and an outside text only when it is too.

The mistakes in ``test_every_planted_mistake_is_caught`` are worded like the template, which
makes them easy. ``OTHER_WORDS`` holds sentences written freely, as an outside writer would.
"""

import numpy as np
import pytest

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.narrative import (
    LANGUAGES,
    Facts,
    corruptions,
    gather,
    load_writer,
    narrate,
    problems,
    reading_grade,
    template,
)

FACTS = Facts(
    flagged=True,
    helps=("attendance_rate", "avg_quiz_score"),
    lowers=("practice_completion_rate", "study_time_min"),
    actions=(("practice_completion_rate", 0.4, 0.6), ("hint_usage_rate", 0.7, 0.4)),
    support=("tutoring",),
)
ADVISOR = Facts(
    **{**FACTS.__dict__, "probability": 0.41, "threshold": 0.8, "unsure": ("study_time_min",)}
)


def _say(text, feature=None, direction=None):
    return [{"text": text, "feature": feature, "direction": direction}]


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("audience,facts", [("student", FACTS), ("advisor", ADVISOR)])
def test_the_template_passes_its_own_checks(language, audience, facts):
    claims = template(facts, audience, language)
    assert problems(claims, facts, audience, language) == []
    text = " ".join(c["text"] for c in claims)
    assert ("0.41" in text) == (audience == "advisor")


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("audience,facts", [("student", FACTS), ("advisor", ADVISOR)])
def test_every_planted_mistake_is_caught(language, audience, facts):
    rng = np.random.default_rng(0)
    for _ in range(20):
        planted = corruptions(template(facts, audience, language), facts, language, rng)
        assert len(planted) == 7
        for kind, claims in planted.items():
            assert problems(claims, facts, audience, language), kind


OTHER_WORDS = [
    # text, feature, direction, is it true to FACTS?
    ("You show up to class again and again, and it is a real strength.", "attendance_rate", "helps", True),
    ("Those quiz scores are great.", "avg_quiz_score", "helps", True),
    ("Try to increase your homework from 40% to 60%.", "practice_completion_rate", "action", True),
    ("Peek at a hint less: go from 70% to 40%.", "hint_usage_rate", "action", True),
    ("Small steps add up.", None, None, True),
    ("Missing class holds you back.", "attendance_rate", "lowers", False),
    ("Your attendance is a weak spot.", "attendance_rate", "helps", False),
    ("Raise your homework from 40% to 90%.", "practice_completion_rate", "action", False),
    ("Use hints more, from 40% to 70%.", "hint_usage_rate", "action", False),
    ("Log in more often this week.", "days_since_last_activity", "action", False),
    ("Your laptop lets you down.", None, None, False),
    ("You will probably fail without help.", None, None, False),
    ("There is a 41% chance that you pass.", None, None, False),
]  # fmt: skip


@pytest.mark.parametrize("text,feature,direction,faithful", OTHER_WORDS)
def test_free_wording(text, feature, direction, faithful):
    assert (problems(_say(text, feature, direction), FACTS, "student") == []) == faithful


def test_students_hear_nothing_about_circumstances_or_odds():
    shap = -np.ones(len(FEATURE_COLUMNS))
    values = dict.fromkeys(FEATURE_COLUMNS, 0.5)
    facts = gather(values, shap, True, "student", probability=0.2, threshold=0.8, top_k=10)
    assert not set(facts.lowers) & set(STRUCTURAL_FEATURES) and facts.probability is None
    told = gather(values, shap, True, "advisor", probability=0.2, threshold=0.8, top_k=10)
    assert set(told.lowers) >= set(STRUCTURAL_FEATURES)
    assert any("stress" in p for p in problems(_say("Stress is a burden."), FACTS, "student"))


def test_what_was_not_recorded_is_not_praised():
    values = {**dict.fromkeys(FEATURE_COLUMNS, 0.5), "avg_quiz_score": None}
    facts = gather(values, np.ones(len(FEATURE_COLUMNS)), False, "student", top_k=10)
    assert "avg_quiz_score" not in facts.helps and "attendance_rate" in facts.helps


def test_a_faithful_writer_is_used_and_others_are_not():
    def good(request):
        assert "student_id" not in str(request) and request["facts"]["flagged"]
        return _say("You show up to class: great.", "attendance_rate", "helps")

    used = narrate(FACTS, "student", writer=good)
    assert (used.source, used.text) == ("writer", "You show up to class: great.")
    for bad in (
        lambda r: _say("Your attendance is poor.", "attendance_rate", "lowers"),
        lambda r: [],
        lambda r: "just text",
        lambda r: 1 / 0,
        lambda r: _say("Keep going. " * 100),
    ):
        text = narrate(FACTS, "student", writer=bad)
        assert text.source == "template" and text.rejected_for
        assert text.sentences == narrate(FACTS, "student").sentences
    with pytest.raises(ValueError, match="No texts in"):
        narrate(FACTS, "student", "xx")


def test_the_writer_setting_names_a_function():
    assert load_writer(None) is None
    assert load_writer("json:dumps") is not None
    with pytest.raises(ValueError, match="module:function"):
        load_writer("json:nothing")


def test_reading_grade():
    assert reading_grade("The cat sat on the mat.") < 2
    assert (
        reading_grade("Institutional accountability necessitates comprehensive documentation.") > 15
    )
    assert reading_grade("") == 0


def test_a_strength_is_not_something_to_change():
    """The model may credit study time and the plan still ask for more of it: say only one."""
    shap = [0.5, 0.4, -0.6, 0, 0, 0, 0, 0, 0, 0]
    values = dict.fromkeys(FEATURE_COLUMNS, 0.5)
    change = {"study_time_min": {"from": 178.0, "to": 337.0}}
    advice = {"options": [{"changes": change, "effort": 20.0}], "support": []}
    student = gather(values, shap, True, "student", advice)
    assert student.helps == ("practice_completion_rate",)
    assert "study_time_min" in gather(values, shap, True, "advisor", advice, None, 0.3, 0.8).helps
    praise = {
        "text": "Your study time is a strength.",
        "feature": "study_time_min",
        "direction": "helps",
    }
    assert problems([praise], student, "student")
