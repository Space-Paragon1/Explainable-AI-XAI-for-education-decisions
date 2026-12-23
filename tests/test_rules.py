"""
test_rules.py — Rules, the imitating tree and similar students on cases with known answers.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.data_gen import generate_student_dataset
from xai_ed.rules import (
    ALIKE_ON,
    BEHAVIOURS,
    MIN_FITTING,
    MIN_GROUP,
    Rule,
    RuleFinder,
    fidelity,
    follow_similar,
    similar_students,
    surrogate_tree,
    tree_splits,
)


@pytest.fixture(scope="module")
def course():
    df = generate_student_dataset(n=900, seed=3)
    return df[FEATURE_COLUMNS], df["mastery"].astype(int)


def test_finds_the_rule_the_model_uses(course):
    X, _ = course
    low = X["attendance_rate"] <= X["attendance_rate"].quantile(0.25, interpolation="nearest")
    finder = RuleFinder(X, low)
    rule = finder.find(X[low].iloc[0], True)
    assert rule.found and rule.precision == 1.0
    assert {c.feature for c in rule.conditions} == {"attendance_rate"}
    assert rule.coverage == pytest.approx(low.mean(), abs=0.01)
    assert rule.holds(X[low].iloc[[0]]).all()


def test_two_facts_when_one_is_not_enough(course):
    X, _ = course
    both = (X["attendance_rate"] <= X["attendance_rate"].median()) & (
        X["study_time_min"] <= X["study_time_min"].median()
    )
    rule = RuleFinder(X, both).find(X[both].iloc[0], True)
    assert rule.found
    assert {c.feature for c in rule.conditions} == {"attendance_rate", "study_time_min"}


def test_a_coin_flip_has_no_rule(course):
    X, _ = course
    flips = np.random.default_rng(0).random(len(X)) < 0.5
    finder = RuleFinder(X, flips)
    rules = [finder.find(X.iloc[i], bool(flips[i])) for i in range(15)]
    assert not any(r.found for r in rules)
    assert all(r.n_fitting >= MIN_FITTING and r.precision_lower < 0.95 for r in rules)


def test_says_when_too_few_students_fit():
    few = Rule(
        (), True, precision=1.0, precision_lower=0.9, coverage=0.02, n_fitting=20, found=False
    )
    assert few.too_few_fit
    assert not replace(few, precision=0.8).too_few_fit  # the model itself is not consistent
    assert not replace(few, found=True).too_few_fit


def test_the_rule_applies_to_its_student(course):
    X, _ = course
    score = X["attendance_rate"] + X["prereq_mastery"] - X["stress_index"]
    flagged = score < score.median()
    finder = RuleFinder(X, flagged)
    for i in range(20):
        rule = finder.find(X.iloc[i], bool(flagged.iloc[i]))
        fits = rule.holds(X)
        assert fits[i] and fits.sum() == rule.n_fitting
        assert (flagged[fits] == rule.flagged).mean() == pytest.approx(rule.precision)


def test_a_gap_can_be_the_reason(course):
    X = course[0].copy()
    gap = np.arange(len(X)) % 5 == 0
    X.loc[gap, "avg_quiz_score"] = np.nan
    rule = RuleFinder(X, gap).find(X.iloc[0], True)
    assert rule.found
    assert [(c.feature, c.kind) for c in rule.conditions] == [("avg_quiz_score", "not recorded")]


def test_a_tree_imitates_a_tree(course):
    X, _ = course
    z = np.where(X["attendance_rate"] <= 0.7, -1.0, np.where(X["stress_index"] <= 0.5, 2.0, 0.5))
    tree = surrogate_tree(X.iloc[:600], z[:600], leaves=4)
    fit = fidelity(tree, X.iloc[600:], z[600:], threshold=0.0)
    assert fit["variance_explained"] > 0.95 and fit["same_decision"] > 0.98
    assert 0.5 <= fit["same_decision_baseline"] < fit["same_decision"]
    splits = tree_splits(tree)
    assert {splits["feature"], splits["no"].get("feature")} == {"attendance_rate", "stress_index"}

    def leaves(node):
        return [node] if "score" in node else leaves(node["yes"]) + leaves(node["no"])

    assert sum(leaf["share"] for leaf in leaves(splits)) == pytest.approx(1)


def test_similar_students_are_alike_in_what_they_cannot_change(course):
    X, y = course
    assert set(STRUCTURAL_FEATURES) <= set(ALIKE_ON)
    assert not set(ALIKE_ON) & set(BEHAVIOURS)
    row = X.iloc[0]
    found = similar_students(X, y, row)
    assert min(found.n_succeeded, found.n_others) >= MIN_GROUP
    assert set(found.habits["feature"]) == set(BEHAVIOURS)
    assert found.habits["gap"].is_monotonic_decreasing


def test_only_what_sets_the_successful_apart_stands_out():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(rng.uniform(0, 1, (n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = (X["attendance_rate"] > 0.5).astype(int)
    row = X.iloc[0].copy()
    row[list(BEHAVIOURS)] = [0.0 if better > 0 else 1.0 for better in BEHAVIOURS.values()]
    habits = similar_students(X, y, row).habits.set_index("feature")
    assert habits.loc["attendance_rate", "stands_out"]
    assert habits["gap"].min() > 0  # the student is behind everywhere, but it matters once
    assert habits["stands_out"].sum() <= 3
    row["attendance_rate"] = 1.0  # already better than those who succeeded
    assert (
        not similar_students(X, y, row)
        .habits.set_index("feature")
        .loc["attendance_rate", "stands_out"]
    )


def test_too_few_students_to_hide_among():
    X = pd.DataFrame(np.ones((30, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="each outcome"):
        similar_students(X, [1] * 25 + [0] * 5, X.iloc[0])


def test_following_the_example_changes_only_what_stands_out(course):
    X, y = course
    found = [similar_students(X, y, X.iloc[i]) for i in range(10)]
    after = follow_similar(X.iloc[:10], found, top=2)
    for i, s in enumerate(found):
        changed = after.columns[(after.iloc[i] != X.iloc[i].astype(float)).to_numpy()]
        assert set(changed) <= set(s.habits.loc[s.habits["stands_out"], "feature"].head(2))


def test_the_example_in_the_docs_runs(capsys):
    text = (Path(__file__).resolve().parents[1] / "docs" / "explanation-methods.md").read_text()
    code = text.split("```python\n")[1].split("```")[0]
    exec(compile(code, "docs/explanation-methods.md", "exec"), {})
    printed = capsys.readouterr().out
    assert "Practice: firm for 1.0" in printed and "Shoe size: firm for 0.0" in printed
