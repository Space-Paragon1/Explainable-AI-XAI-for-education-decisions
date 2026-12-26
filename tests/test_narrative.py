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
    gaps,
    gather,
    load_writer,
    narrate,
    problems,
    reading_grade,
    request_for,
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
    ("Your attendance is very high.", "attendance_rate", "helps", False),
    ("Your attendance and your quiz scores help you.", "attendance_rate", "helps", False),
    ("Your laptop lets you down.", None, None, False),
    ("You will probably fail without help.", None, None, False),
    ("There is a 41% chance that you pass.", None, None, False),
]  # fmt: skip


@pytest.mark.parametrize(
    "text, true",
    [
        ("The estimate is lower because of their stress.", True),
        ("Because of their stress, the estimate is lower.", True),
        ("L'estimation est plus basse en raison de : stress.", True),
        # A real model wrote this, though the facts do not say how high the stress is
        ("The student's stress level is lower, which contributes to a reduced estimate.", False),
        ("The estimate is lower because their stress is low.", False),
        ("Lower stress levels pull the estimate down.", False),
        ("Su estrés es más bajo, y la estimación baja.", False),
        ("Leur stress est faible, et l'estimation baisse.", False),
        ("Their stress lowers the estimate, despite conflicting models.", True),
    ],
)
def test_only_the_estimate_is_called_low_or_high(text, true):
    facts = Facts(flagged=True, helps=(), lowers=("stress_index",), actions=(), support=())
    found = problems(_say(text, "stress_index", "lowers"), facts, "advisor")
    assert found == (
        [] if true else ["sentence 1: says how high stress_index is, which no fact does"]
    )


@pytest.mark.parametrize(
    "text, feature, true",
    [
        # Two real models wrote these about the same student; only one can be right
        ("Try using hints less often.", "hint_usage_rate", True),
        ("Try using hints more often.", "hint_usage_rate", False),
        ("Focus more on your use of hints.", "hint_usage_rate", True),  # neither more nor less
        ("Increase your study time.", "study_time_min", True),
        ("Try fewer practice quizzes.", "quiz_attempts", False),
        ("Usa las pistas más a menudo.", "hint_usage_rate", False),
        ("Utilisez les indices moins souvent.", "hint_usage_rate", True),
    ],
)
def test_advice_without_a_step_still_points_the_right_way(text, feature, true):
    facts = Facts(flagged=False, helps=(), lowers=(feature,), actions=(), support=())
    wrong = f"sentence 1: the change to {feature} goes the other way"
    assert (wrong not in problems(_say(text, feature, "action"), facts, "student")) == true


def test_the_writer_is_told_which_way_hints_go():
    def rules(lowers):
        facts = Facts(flagged=False, helps=(), lowers=lowers, actions=(), support=())
        return " ".join(request_for(facts, "student", "en")["rules"])

    assert "Fewer hints" in rules(("hint_usage_rate",))
    assert "hints" not in rules(("attendance_rate",))


@pytest.mark.parametrize(
    "language, own_way", [("en", "on your own"), ("es", "por tu cuenta"), ("fr", "par vous-même")]
)
def test_the_step_on_hints_cannot_be_read_as_use_more(language, own_way):
    facts = Facts(flagged=False, helps=(), lowers=("hint_usage_rate",), actions=(), support=())
    claims = template(facts, "student", language)
    step = next(c["text"] for c in claims if c["direction"] == "action")
    assert own_way in step
    assert problems(claims, facts, "student", language) == []


def test_how_often_is_not_a_fact_either():
    facts = Facts(flagged=False, helps=(), lowers=("quiz_attempts",), actions=(), support=())
    for text, true in [
        ("Their practice quizzes lower the estimate.", True),
        ("Frequent practice quizzes lower the estimate.", False),  # they were few
    ]:
        assert (problems(_say(text, "quiz_attempts", "lowers"), facts, "advisor") == []) == true


def test_a_strength_is_not_called_mastered():
    facts = Facts(flagged=False, helps=("prereq_mastery",), lowers=(), actions=(), support=())
    for text, true in [
        ("Your grasp of the earlier topics is a strength.", True),
        ("You have already mastered the earlier topics.", False),
    ]:
        assert (problems(_say(text, "prereq_mastery", "helps"), facts, "student") == []) == true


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


FREE = [
    *_say("You show up to class: great.", "attendance_rate", "helps"),
    *_say("Try to do more homework: go from 40% to 60%.", "practice_completion_rate", "action"),
    *_say("Peek at a hint less: go from 70% to 40%.", "hint_usage_rate", "action"),
    *_say("Would tutoring help? Your school has it."),
]


def test_a_faithful_writer_is_used_and_others_are_not():
    def good(request):
        assert "student_id" not in str(request) and request["facts"]["flagged"]
        return FREE

    used, usual = narrate(FACTS, "student", writer=good), narrate(FACTS, "student").sentences
    assert used.source == "writer" and used.sentences[1:-1] == tuple(c["text"] for c in FREE)
    # That a student is flagged, and that this is an estimate, is never reworded
    assert (used.sentences[0], used.sentences[-1]) == (usual[0], usual[-1])
    for bad in (
        lambda r: _say("Your attendance is poor.", "attendance_rate", "lowers"),
        lambda r: [],
        lambda r: "just text",
        lambda r: 1 / 0,
        lambda r: _say("Keep going. " * 100),
        lambda r: [{"text": 3}],
        lambda r: [{"feature": "attendance_rate", "direction": "helps"}],
        lambda r: FREE[:-1],
    ):
        text = narrate(FACTS, "student", writer=bad)
        assert text.source == "template" and text.rejected_for
        assert text.sentences == narrate(FACTS, "student").sentences
    with pytest.raises(ValueError, match="No texts in"):
        narrate(FACTS, "student", "xx")


def test_a_writer_may_correct_itself_once():
    asked = []

    def slip(request):
        asked.append(request)
        return FREE if "problems" in request else FREE[1:3]

    text = narrate(FACTS, "student", writer=slip)
    assert text.source == "writer" and not text.rejected_for
    assert text.drafts == (tuple(c["text"] for c in FREE[1:3]),)
    assert asked[1]["problems"] == ["leaves out the offer of tutoring"]
    assert asked[1]["previous"] == FREE[1:3] and "problems" not in asked[0]
    never = narrate(FACTS, "student", writer=lambda r: FREE[1:3])
    assert never.source == "template" and len(never.drafts) == 2


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("audience,facts", [("student", FACTS), ("advisor", ADVISOR)])
def test_the_template_leaves_nothing_out(language, audience, facts):
    everything = Facts(
        **{**facts.__dict__, "support": ("device_loan", "tutoring", "flexible_schedule")}
    )
    claims = template(everything, audience, language)
    assert problems(claims, everything, audience, language) == []
    middle = claims[1:-1] if audience == "student" else claims[1:]
    assert gaps(middle, everything, audience) == []
    for i, claim in enumerate(middle):
        # What helps may be left out; the rest is owed to the reader
        assert bool(gaps(middle[:i] + middle[i + 1 :], everything, audience)) == (
            claim["direction"] != "helps"
        )


def test_what_a_writer_leaves_out_or_adds():
    def said(*claims, facts=FACTS, audience="student"):
        return gaps([c for x in claims for c in x], facts, audience)

    assert said(FREE, _say("You will surely get an A.")) == [
        "sentence 5: about neither a factor nor the support on offer"
    ]
    no_plan = Facts(**{**FACTS.__dict__, "actions": (), "support": ()})
    assert said(FREE[:1], facts=no_plan) == ["names no next step"]
    # An advisor must hear the doubt
    lowers = ("practice_completion_rate", "study_time_min")
    flat = [_say(f"Lower because of {f}.", f, "lowers") for f in lowers]
    doubt = Facts(**{**ADVISOR.__dict__, "actions": (), "support": ()})
    assert said(*flat, facts=doubt, audience="advisor") == [
        "does not say that the models disagree about study_time_min"
    ]
    # Help that the university does not have
    assert problems(_say("Ask for a loan laptop."), FACTS, "student")
    assert problems(_say("Ask for an extension."), FACTS, "student")
    assert not problems(_say("Ask for tutoring."), FACTS, "student")
    assert not problems(_say("Habla con tu tutor."), no_plan, "student", "es")  # their advisor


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
