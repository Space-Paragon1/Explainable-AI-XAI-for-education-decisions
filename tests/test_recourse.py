"""
test_recourse.py — Least-effort advice on cases where the best plan can be worked out by hand.
"""

import numpy as np
import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.data_gen import generate_student_dataset
from xai_ed.recourse import (
    INSTITUTION_ACTIONS,
    MAX_CHANGES,
    STEPS,
    STUDENT_ACTIONS,
    CausalModel,
    Effort,
    Neighbourhood,
    RecourseFinder,
    above,
    apply_advice,
    most_agree,
    support,
)
from xai_ed.simulator import sample, sample_after, true_logit


@pytest.fixture(scope="module")
def train():
    return generate_student_dataset(n=1200, seed=5)[FEATURE_COLUMNS].astype(float)


@pytest.fixture(scope="module")
def students(train):
    X = generate_student_dataset(n=400, seed=6)[FEATURE_COLUMNS].astype(float)
    return X[true_logit(X) < 0.5].iloc[:40]


# ── Effort ────────────────────────────────────────────────────────────────────


def test_effort_is_places_in_the_class():
    X = pd.DataFrame({"study_time_min": np.arange(100.0), "prereq_mastery": np.arange(100.0) / 100})
    effort = Effort(X)
    before = pd.DataFrame({"study_time_min": [20.0], "prereq_mastery": [0.2]})
    more = before.assign(study_time_min=50.0)
    assert effort.of(before, more)[0] == pytest.approx(30)
    assert effort.of(before, before.assign(prereq_mastery=0.5))[0] == pytest.approx(60)  # double
    assert effort.of(before, before)[0] == 0


def test_targets_are_recorded_values_within_reach(train):
    effort = Effort(train)
    x = train["quiz_attempts"].to_numpy(float)[:50]
    target, cost = effort.targets("quiz_attempts", x)
    real = np.isfinite(cost)
    assert np.isin(target[real], train["quiz_attempts"]).all()
    assert (target[real] > np.repeat(x[:, None], len(STEPS), axis=1)[real]).all()
    top = np.array([train["study_time_min"].max()])
    assert not np.isfinite(effort.targets("study_time_min", top)[1]).any()  # nowhere to go
    down, _ = effort.targets("hint_usage_rate", np.array([0.9]))
    assert np.nanmax(down) < 0.9


def test_a_gap_cannot_be_changed(train):
    _, cost = Effort(train).targets("prereq_mastery", np.array([np.nan]))
    assert not np.isfinite(cost).any()


# ── The search ────────────────────────────────────────────────────────────────


def _brute_force(finder, x, works):
    """The least effort by trying the plans one at a time."""
    best = np.inf
    options = [
        [
            (None, 0.0),
            *zip(*(v[0] for v in finder.effort.targets(f, np.array([x[f]]))), strict=True),
        ]
        for f in finder.actions
    ]
    for plan in np.ndindex(*(len(o) for o in options)):
        if not 1 <= np.count_nonzero(plan) <= MAX_CHANGES:
            continue
        cost = sum(options[i][k][1] for i, k in enumerate(plan))
        if cost >= best:
            continue
        row = x.copy()
        for i, k in enumerate(plan):
            if k:
                row[finder.actions[i]] = options[i][k][0]
        if works(pd.DataFrame([row]))[0]:
            best = cost
    return best


def test_finds_the_least_effort_there_is(train, students):
    finder = RecourseFinder(train, near=_everywhere(train))
    works = above(true_logit, 0.5)
    for i in (0, 1):
        advice = finder.find(students.iloc[[i]], works)[0]
        best = _brute_force(finder, students.iloc[i], works)
        assert (advice[0].effort if advice else np.inf) == pytest.approx(best)


def _everywhere(train):
    near = Neighbourhood(train)
    near.limit = np.inf
    return near


def test_advice_works_and_asks_only_what_a_student_can_do(train, students):
    works = above(true_logit, 0.5)
    advice = RecourseFinder(train).find(students, works, options=3)
    assert np.mean([bool(a) for a in advice]) > 0.7
    edited = apply_advice(students, advice)
    found = np.array([bool(a) for a in advice])
    assert works(edited[found]).all()
    pd.testing.assert_frame_equal(edited[~found], students[~found])
    for options, (_, x) in zip(advice, students.iterrows(), strict=True):
        assert [o.effort for o in options] == sorted(o.effort for o in options)
        for option in options:
            assert 1 <= len(option.changes) <= MAX_CHANGES
            assert not set(option.changes) & set(STRUCTURAL_FEATURES)
            for f, value in option.changes.items():
                assert STUDENT_ACTIONS[f][0] * (value - x[f]) > 0


def test_every_option_goes_another_way(train, students):
    advice = RecourseFinder(train).find(students, above(true_logit, 0.5), options=3)
    several = [a for a in advice if len(a) > 1]
    assert several
    for options in several:
        assert len({frozenset(o.changes) for o in options}) == len(options)
        efforts = [o.effort for o in options if o.plausible]
        assert efforts == sorted(efforts)
        assert options[0].plausible or options[0].effort == min(o.effort for o in options)


def test_no_plan_when_none_works(train, students):
    assert RecourseFinder(train).find(students.iloc[:3], above(true_logit, 1e6)) == [[], [], []]
    assert RecourseFinder(train).find(students.iloc[:0], above(true_logit, 0.0)) == []


def test_agreement_is_never_cheaper(train, students):
    stricter = lambda frame: true_logit(frame) - 0.3  # noqa: E731
    finder = RecourseFinder(train)
    one = finder.find(students, above(true_logit, 0.5))
    all_ = finder.find(students, most_agree([true_logit, stricter, stricter], [0.5] * 3, share=1.0))
    for a, b in zip(one, all_, strict=True):
        if b and a[0].plausible and b[0].plausible:
            assert b[0].effort >= a[0].effort - 1e-9


# ── Knock-on effects ──────────────────────────────────────────────────────────


def test_knock_on_effects_follow_the_graph(train):
    causal = CausalModel(train)
    before = train.iloc[:5].to_numpy(float)
    after = before.copy()
    at = {f: i for i, f in enumerate(train.columns)}
    after[:, at["practice_completion_rate"]] = 0.95
    out = causal.follow(before, after)
    assert (out[:, at["avg_quiz_score"]] >= before[:, at["avg_quiz_score"]]).all()
    assert (out[:, at["practice_completion_rate"]] == 0.95).all()
    for f in ("study_time_min", "attendance_rate", "stress_index", "prereq_mastery"):
        np.testing.assert_array_equal(out[:, at[f]], before[:, at[f]])  # causes, not effects
    np.testing.assert_array_equal(causal.follow(before, before), before)


def test_estimated_knock_on_effects_match_the_simulator():
    cohort = sample(1500, 8)
    X = cohort[FEATURE_COLUMNS].astype(float)
    causal = CausalModel(X)
    rows = np.flatnonzero(X["practice_completion_rate"].between(0.2, 0.6))[:200]
    edits = pd.DataFrame({"practice_completion_rate": 0.8}, index=rows)
    truth = sample_after(1500, 8, edits)[FEATURE_COLUMNS].astype(float).iloc[rows]
    edited = X.iloc[rows].assign(practice_completion_rate=0.8)
    guess = pd.DataFrame(
        causal.follow(X.iloc[rows].to_numpy(float), edited.to_numpy(float)), columns=X.columns
    )
    true_rise = (truth["avg_quiz_score"] - X.iloc[rows]["avg_quiz_score"]).mean()
    rise = guess["avg_quiz_score"].mean() - X.iloc[rows]["avg_quiz_score"].mean()
    assert rise == pytest.approx(true_rise, rel=0.2)


def test_a_gap_stays_a_gap(train):
    causal = CausalModel(train)
    before = train.iloc[:1].to_numpy(float)
    before[0, train.columns.get_loc("avg_quiz_score")] = np.nan
    after = before.copy()
    after[0, train.columns.get_loc("study_time_min")] += 100
    assert np.isnan(causal.follow(before, after)[0, train.columns.get_loc("avg_quiz_score")])


# ── Plausible profiles, and the institution's part ────────────────────────────


def test_real_students_are_plausible_and_impossible_ones_are_not(train):
    near = Neighbourhood(train)
    assert (near.distance(train.to_numpy(float)) <= near.limit).mean() > 0.9
    odd = train.iloc[:1].assign(study_time_min=900.0, attendance_rate=0.0, stress_index=1.0)
    assert near.distance(odd.to_numpy(float))[0] > near.limit


def test_support_goes_by_need_and_never_asks_the_student(train):
    helped, given = support(train)
    device = train["device_reliability"] < 0.5
    assert (given["device_loan"] == device).all()
    assert (helped.loc[device, "device_reliability"] >= 0.9).all()
    changed = helped.ne(train).any()
    assert set(changed.index[changed]) == {a.feature for a in INSTITUTION_ACTIONS.values()}
    untouched = ~given.any(axis=1)
    pd.testing.assert_frame_equal(helped[untouched], train[untouched])
    unknown = train.iloc[:1].assign(stress_index=np.nan)
    assert not support(unknown)[1]["flexible_schedule"].any()
