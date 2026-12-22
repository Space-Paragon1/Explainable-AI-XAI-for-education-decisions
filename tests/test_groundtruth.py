"""
test_groundtruth.py — The benchmark that knows the right answer, checked against cases
where the right score is known too.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS
from xai_ed.counterfactual import CONTROLLABLE, CounterfactualConfig, greedy_search
from xai_ed.groundtruth import (
    NULL_FEATURES,
    TRUE_PAIRS,
    interaction_strengths,
    make_course,
    recommendation_outcomes,
    score_explanations,
    score_interactions,
    score_recommendations,
    true_interaction_strength,
)
from xai_ed.simulator import true_logit, true_p_mastery

THRESHOLD = 0.5


@pytest.fixture(scope="module")
def course():
    return make_course(n_train=300, n_test=200, seed=3)


@pytest.fixture(scope="module")
def truth(course):
    return course.truth()


# ── The course ────────────────────────────────────────────────────────────────


def test_a_course_is_reproducible_and_its_truth_adds_up(course, truth):
    again = make_course(n_train=300, n_test=200, seed=3)
    pd.testing.assert_frame_equal(again.X_train, course.X_train)
    pd.testing.assert_frame_equal(again.truth(), truth)
    assert not set(course.X_train.index) & set(course.X_test.index)
    assert list(truth.columns) == FEATURE_COLUMNS
    base = true_logit(course.background).mean()
    np.testing.assert_allclose(base + truth.sum(axis=1), true_logit(course.X_test), atol=1e-9)


def test_outcome_without_a_change_is_the_present(course):
    after = course.outcome(course.X_test)
    np.testing.assert_allclose(after["as_edited"], course.p_true, atol=1e-6)
    np.testing.assert_allclose(after["with_knock_on"], course.p_true, atol=1e-6)
    with pytest.raises(ValueError, match="expected 200 test students"):
        course.outcome(course.X_test.iloc[:5])


def test_knock_on_effects_reach_only_the_students_who_change(course):
    edited = course.X_test.astype(float)
    changed = np.arange(200) < 50
    edited.loc[changed, "practice_completion_rate"] = 1.0
    after = course.outcome(edited)
    np.testing.assert_allclose(after["with_knock_on"][~changed], course.p_true[~changed])
    # more practice also raises the quiz score, so the whole effect is the larger one
    direct = after["as_edited"].to_numpy() - course.p_true
    whole = after["with_knock_on"].to_numpy() - course.p_true
    assert whole[changed].mean() > direct[changed].mean() > 0


# ── Explanations ──────────────────────────────────────────────────────────────


def test_the_truth_scores_full_marks(truth):
    scores = score_explanations(truth, truth, n_boot=100)
    assert scores["local"]["metrics"] == pytest.approx(
        {
            "rank_correlation": 1.0,
            "top_k_precision": 1.0,
            "right_direction": 1.0,
            "wrong_reason": 0.0,
        }
    )
    assert scores["global"]["metrics"] == pytest.approx(
        {"rank_correlation": 1.0, "top_k_precision": 1.0, "credit_to_null": 0.0}
    )
    assert scores["same_for_everyone"]["rank_correlation"] < 0.8, "students differ"


def test_the_unit_does_not_matter_but_the_direction_does(truth):
    halved = score_explanations(truth / 2, truth, n_boot=0)["local"]["metrics"]
    assert halved["rank_correlation"] == 1.0 and halved["wrong_reason"] == 0.0
    flipped = score_explanations(-truth, truth, n_boot=0)["local"]["metrics"]
    assert flipped["rank_correlation"] == 1.0
    assert flipped["right_direction"] == 0.0 and flipped["wrong_reason"] == 1.0


def test_noise_scores_nothing(truth):
    noise = np.random.default_rng(0).normal(size=truth.shape)
    scores = score_explanations(noise, truth, k=3, n_boot=0)
    assert abs(scores["local"]["metrics"]["rank_correlation"]) < 0.06
    assert scores["local"]["metrics"]["top_k_precision"] == pytest.approx(0.3, abs=0.06)
    assert scores["local"]["metrics"]["wrong_reason"] > 0.7
    share = len(NULL_FEATURES) / len(FEATURE_COLUMNS)
    assert scores["global"]["metrics"]["credit_to_null"] == pytest.approx(share, abs=0.02)


def test_one_list_for_everyone_does_not_beat_itself(truth):
    """The baseline is what an explanation that ignores the student gets."""
    average = np.broadcast_to(truth.abs().mean().to_numpy(), truth.shape)
    scores = score_explanations(average, truth, n_boot=0)
    same = scores["same_for_everyone"]
    assert scores["local"]["metrics"]["rank_correlation"] == pytest.approx(same["rank_correlation"])
    assert scores["local"]["metrics"]["top_k_precision"] == pytest.approx(same["top_k_precision"])


# ── Recommendations ───────────────────────────────────────────────────────────


def _outcomes(course, score, **kwargs):
    found = greedy_search(score, course.X_test, CounterfactualConfig(), THRESHOLD)
    return recommendation_outcomes(
        course, found.edited, found.before, found.after, found.steps, **kwargs
    )


def test_advice_from_the_true_model_keeps_its_promise(course):
    outcomes = _outcomes(course, true_p_mastery)
    np.testing.assert_allclose(outcomes["true_gain"], outcomes["promised"], atol=1e-9)
    np.testing.assert_allclose(outcomes["best_gain"], outcomes["promised"], atol=1e-9)
    scores = score_recommendations(outcomes, THRESHOLD, n_boot=100)
    m = scores["metrics"]
    assert m["delivered"] == pytest.approx(1.0) and m["share_of_best"] == pytest.approx(1.0)
    assert m["truly_on_track"] == 1.0 and m["no_real_gain"] < 0.05
    assert m["random_gain"] < m["true_gain"]
    assert 0 < scores["n_advised"] <= scores["n_flagged"] < 200


def test_advice_on_a_feature_without_effect_delivers_nothing(course):
    """Promising a great deal for a change that truly does nothing."""
    useless = "device_reliability"
    assert useless in NULL_FEATURES and useless not in CONTROLLABLE
    x = course.X_test
    edited = x.astype(float).assign(**{useless: 1.0})
    steps = np.ones(len(x), dtype=int)
    outcomes = recommendation_outcomes(
        course, edited, np.full(len(x), 0.2), np.full(len(x), 0.9), steps
    )
    m = score_recommendations(outcomes, THRESHOLD, n_boot=0)["metrics"]
    assert m["promised"] == pytest.approx(0.7) and m["true_gain"] == pytest.approx(0.0)
    assert m["delivered"] == pytest.approx(0.0) and m["no_real_gain"] == 1.0


def test_students_without_advice_are_not_averaged_in(course):
    outcomes = _outcomes(course, true_p_mastery)
    none = outcomes.assign(steps=0)
    assert score_recommendations(none, THRESHOLD)["metrics"] == {}
    flagged = outcomes[outcomes["p_before"] < THRESHOLD]
    advised = flagged[flagged["steps"] > 0]
    m = score_recommendations(outcomes, THRESHOLD, n_boot=0)["metrics"]
    assert m["advised"] == pytest.approx(len(advised) / len(flagged))
    assert m["promised"] == pytest.approx(advised["promised"].mean())


# ── Interactions ──────────────────────────────────────────────────────────────


def test_the_true_model_has_one_interaction(course):
    found = true_interaction_strength(course.X_test.iloc[:50], course.background.iloc[:40])
    assert found["n_pairs"] == 1 and found["true_pair_rank"] == 1
    assert found["true_pair_share"] == pytest.approx(1.0)
    assert set(found["strongest"][0]["features"]) == set(TRUE_PAIRS[0])


def test_a_sum_of_curves_has_none_and_a_probability_scale_makes_them(course):
    X, bg = course.X_test.iloc[:50], course.background.iloc[:40]

    def curves(frame):
        z = frame.to_numpy(float)
        return np.sin(z[:, 0]) + z[:, 1] ** 2 - np.log1p(np.abs(z[:, 2]))

    nothing = score_interactions(interaction_strengths(curves, X, bg))
    assert nothing["n_pairs"] == 0 and nothing["true_pair_rank"] is None
    assert nothing["true_pair_share"] == 0.0 and nothing["strongest"] == []
    # why the log-odds are asked for: the probability bends every sum into interactions
    assert (interaction_strengths(true_p_mastery, X, bg)["strength"] > 0).sum() > 30


def test_the_size_of_a_known_interaction(course):
    """For x·y the interaction is (x − mean x)(y − mean y), up to the background's covariance."""
    X, bg = course.X_test.iloc[:60], course.background.iloc[:40]
    a, b = "attendance_rate", "prereq_mastery"
    found = interaction_strengths(lambda f: (f[a] * f[b]).to_numpy(), X, bg, chunk_rows=500)
    top = found.iloc[0]
    assert {top["feature_a"], top["feature_b"]} == {a, b} and top["share"] == 1.0
    cov = (bg[a] * bg[b]).mean() - bg[a].mean() * bg[b].mean()
    expected = (X[a] - bg[a].mean()) * (X[b] - bg[b].mean()) + cov
    assert top["strength"] == pytest.approx(np.sqrt((expected**2).mean()))


# ── The guide ─────────────────────────────────────────────────────────────────


def test_the_example_in_the_docs_works(capsys):
    text = (Path(__file__).resolve().parents[1] / "docs" / "explanation-benchmark.md").read_text()
    code = text.split("```python\n")[1].split("```")[0]
    exec(compile(code, "docs/explanation-benchmark.md", "exec"), {})
    shown = text.split("```text\n")[1].split("```")[0]
    assert capsys.readouterr().out.strip() == shown.strip()
