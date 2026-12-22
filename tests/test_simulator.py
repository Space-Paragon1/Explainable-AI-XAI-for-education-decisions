"""
test_simulator.py — Simulator 2.0: the causal graph, the true outcome model, the exact
true effects and the scenarios.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from xai_ed import simulator as sim
from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN, TRUE_P_COLUMN
from xai_ed.data_gen import SCENARIO_NAMES, generate_student_dataset
from xai_ed.settings import Settings

# ── The graph ─────────────────────────────────────────────────────────────────


def _descendants(name: str) -> set[str]:
    children = {n.name: {c.name for c in sim.NODES if n.name in c.parents} for n in sim.NODES}
    out: set[str] = set()
    stack = [name]
    while stack:
        for child in children[stack.pop()]:
            if child not in out:
                out.add(child)
                stack.append(child)
    return out


def test_nodes_are_listed_in_topological_order():
    seen: set[str] = set()
    for node in sim.NODES:
        assert node.name not in seen, f"{node.name} listed twice"
        assert set(node.parents) <= seen, f"{node.name} comes before a parent"
        seen.add(node.name)
    assert set(FEATURE_COLUMNS) <= seen


def test_outcome_depends_on_features_only_and_not_on_device_reliability():
    assert set(sim.OUTCOME_PARENTS) <= set(FEATURE_COLUMNS)
    assert "device_reliability" not in sim.OUTCOME_PARENTS
    # ...but device reliability does reach the outcome, through its descendants
    assert _descendants("device_reliability") & set(sim.OUTCOME_PARENTS)


def test_gender_affects_nothing():
    assert not _descendants("gender")
    assert "gender" not in sim.OUTCOME_PARENTS


def test_equations_see_only_their_parents():
    """An equation that read an undeclared variable would raise KeyError here."""
    rng = np.random.default_rng(0)
    values: dict[str, np.ndarray] = {}
    for node in sim.NODES:
        parents = {p: values[p] for p in node.parents}
        values[node.name] = np.asarray(node.equation(parents, rng, 50, sim.SCENARIOS["baseline"]))
        assert values[node.name].shape == (50,)


# ── Samples ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scenario", list(sim.SCENARIOS))
def test_sample_columns_bounds_and_precision(scenario):
    df = sim.sample(2000, 3, scenario)
    assert list(df.columns[: len(FEATURE_COLUMNS)]) == FEATURE_COLUMNS
    assert {TARGET_COLUMN, "gender", "ses_index", "first_gen", TRUE_P_COLUMN} <= set(df.columns)
    for node in sim.NODES:
        if node.bounds is not None:
            lo, hi = node.bounds
            assert df[node.name].between(lo, hi).all(), node.name
        if node.decimals is not None:
            assert np.allclose(df[node.name], df[node.name].round(node.decimals)), node.name
    assert df["quiz_attempts"].dtype.kind == "i"
    assert set(df[TARGET_COLUMN].unique()) <= {0, 1}
    assert not df.isna().any().any()


def test_true_probability_is_a_function_of_the_recorded_features():
    df = sim.sample(3000, 5)
    recomputed = sim.true_p_mastery(df[FEATURE_COLUMNS])
    np.testing.assert_allclose(df[TRUE_P_COLUMN], recomputed, atol=5e-7)


def test_label_noise_bounds_the_true_probability():
    eps = sim.SCENARIOS["baseline"].label_noise
    p = sim.sample(5000, 6)[TRUE_P_COLUMN]
    assert p.min() >= eps - 1e-6 and p.max() <= 1 - eps + 1e-6


def test_labels_are_drawn_from_the_true_probability():
    """Binned by true P, the share of students with a mastery label matches it."""
    df = sim.sample(60_000, 7)
    bins = pd.cut(df[TRUE_P_COLUMN], np.linspace(0, 1, 11))
    grouped = df.groupby(bins, observed=True).agg(
        p=(TRUE_P_COLUMN, "mean"), rate=(TARGET_COLUMN, "mean"), n=(TARGET_COLUMN, "size")
    )
    grouped = grouped[grouped["n"] >= 500]
    se = np.sqrt(grouped["p"] * (1 - grouped["p"]) / grouped["n"])
    assert (np.abs(grouped["rate"] - grouped["p"]) < 4 * se + 1e-3).all(), grouped


def test_baseline_cohort_matches_the_first_simulator_in_shape():
    df = sim.sample(20_000, 8)
    assert 0.74 <= df[TARGET_COLUMN].mean() <= 0.79
    low = df[df["ses_index"] < 1 / 3][TARGET_COLUMN].mean()
    high = df[df["ses_index"] > 2 / 3][TARGET_COLUMN].mean()
    assert high - low > 0.05
    gap = (
        df[df["first_gen"] == 0][TARGET_COLUMN].mean()
        - df[df["first_gen"] == 1][TARGET_COLUMN].mean()
    )
    assert gap > 0.03


def test_same_seed_same_students_different_seed_different_students():
    assert sim.sample(300, 11).equals(sim.sample(300, 11))
    assert not sim.sample(300, 11).equals(sim.sample(300, 12))


# ── True effects ──────────────────────────────────────────────────────────────


def _brute_force_shapley(x: pd.Series, background: pd.DataFrame) -> np.ndarray:
    """Interventional Shapley values of the true logit by enumerating all coalitions."""
    m = len(FEATURE_COLUMNS)
    cache: dict[tuple[int, ...], float] = {}

    def value(coalition: tuple[int, ...]) -> float:
        if coalition not in cache:
            rows = background.copy()
            for j in coalition:
                rows[FEATURE_COLUMNS[j]] = x[FEATURE_COLUMNS[j]]
            cache[coalition] = float(sim.true_logit(rows).mean())
        return cache[coalition]

    phi = np.zeros(m)
    for j in range(m):
        others = [k for k in range(m) if k != j]
        for r in range(m):
            weight = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
            for s in itertools.combinations(others, r):
                phi[j] += weight * (value(tuple(sorted((*s, j)))) - value(s))
    return phi


def test_true_effects_equal_brute_force_shapley_values():
    df = sim.sample(200, 13)[FEATURE_COLUMNS]
    students, background = df.iloc[:3], df.iloc[50:70]
    phi, _ = sim.true_effects(students, background)
    for i in range(len(students)):
        expected = _brute_force_shapley(students.iloc[i], background)
        np.testing.assert_allclose(phi.iloc[i].to_numpy(), expected, atol=1e-10)


def test_true_effects_add_up_and_device_reliability_has_none():
    df = sim.sample(1500, 14)[FEATURE_COLUMNS]
    phi, base = sim.true_effects(df.iloc[:500], df.iloc[500:])
    assert list(phi.columns) == FEATURE_COLUMNS
    assert phi.index.equals(df.index[:500])
    np.testing.assert_allclose(phi.sum(axis=1) + base, sim.true_logit(df.iloc[:500]), atol=1e-10)
    assert (phi["device_reliability"] == 0).all()
    for f in sim.OUTCOME_PARENTS:
        assert phi[f].abs().max() > 0, f


def test_true_effects_follow_the_designed_shapes():
    """Below the prerequisite hinge, a 0.1 gain is worth far more than above it."""
    background = sim.sample(400, 15)[FEATURE_COLUMNS]
    probe = pd.concat([background.iloc[[0]]] * 4, ignore_index=True)
    probe["prereq_mastery"] = [0.2, 0.3, 0.7, 0.8]
    phi, _ = sim.true_effects(probe, background)
    low_gain = phi["prereq_mastery"][1] - phi["prereq_mastery"][0]
    high_gain = phi["prereq_mastery"][3] - phi["prereq_mastery"][2]
    assert low_gain > 3 * high_gain > 0

    probe = pd.concat([background.iloc[[0]]] * 3, ignore_index=True)
    probe["stress_index"] = [0.1, 0.45, 0.9]
    phi, _ = sim.true_effects(probe, background)
    s = phi["stress_index"]
    assert s[1] > s[0] and s[1] > s[2]  # inverted U


# ── Scenarios ─────────────────────────────────────────────────────────────────


def test_device_loan_changes_only_low_ses_students_and_descendants():
    base, loan = sim.sample(4000, 21, "baseline"), sim.sample(4000, 21, "device_loan")
    low = base["ses_index"] < 1 / 3
    differs = (base != loan).any(axis=1)
    assert not differs[~low].any()
    assert differs[low].any()
    changed = {c for c in base.columns if (base[c] != loan[c]).any()}
    affected = {"device_reliability", TARGET_COLUMN, TRUE_P_COLUMN} | _descendants(
        "device_reliability"
    )
    assert changed <= affected
    assert loan.loc[low, "device_reliability"].min() >= 0.9


def test_device_loan_never_hurts_anyone():
    """Every path from device reliability to mastery is non-decreasing, and labels are
    drawn with the same uniform, so no student's label goes from mastery to at-risk."""
    base, loan = sim.sample(4000, 22, "baseline"), sim.sample(4000, 22, "device_loan")
    assert (loan[TRUE_P_COLUMN] >= base[TRUE_P_COLUMN] - 1e-12).all()
    assert not ((base[TARGET_COLUMN] == 1) & (loan[TARGET_COLUMN] == 0)).any()
    low = base["ses_index"] < 1 / 3
    assert (loan[TRUE_P_COLUMN] - base[TRUE_P_COLUMN])[low].mean() > 0.01


def test_new_cohort_shifts_the_students_not_the_mechanism():
    base, new = sim.sample(20_000, 23, "baseline"), sim.sample(20_000, 23, "new_cohort")
    assert new["ses_index"].mean() < base["ses_index"].mean() - 0.05
    assert new["first_gen"].mean() > base["first_gen"].mean() + 0.1
    assert new[TARGET_COLUMN].mean() < base[TARGET_COLUMN].mean()
    # P(mastery | features) is the same function in both cohorts
    np.testing.assert_allclose(
        new[TRUE_P_COLUMN], sim.true_p_mastery(new[FEATURE_COLUMNS]), atol=5e-7
    )


# ── Wiring ────────────────────────────────────────────────────────────────────


def test_generator_scenarios_and_ids():
    assert set(SCENARIO_NAMES) == {*sim.SCENARIOS, "legacy"}
    for scenario in SCENARIO_NAMES:
        df = generate_student_dataset(50, 1, scenario)
        assert df["student_id"].is_unique
        assert (TRUE_P_COLUMN in df.columns) == (scenario != "legacy")
    with pytest.raises(ValueError, match="Unknown scenario"):
        generate_student_dataset(50, 1, "utopia")  # type: ignore[arg-type]


def test_settings_validate_the_scenario(monkeypatch):
    monkeypatch.setenv("XAI_ED_SCENARIO", "new_cohort")
    assert Settings().scenario == "new_cohort"
    with pytest.raises(ValidationError):
        Settings(scenario="utopia")  # type: ignore[arg-type]


# ── The same student, had they behaved differently ────────────────────────────


def test_a_change_moves_what_it_causes_and_nothing_else():
    before = sim.sample(200, seed=4)
    edits = pd.DataFrame({"practice_completion_rate": [0.95, 0.9]}, index=[3, 50])
    after = sim.sample_after(200, 4, edits)
    others = np.setdiff1d(np.arange(200), [3, 50])
    pd.testing.assert_frame_equal(after.iloc[others], before.iloc[others])
    assert after["practice_completion_rate"].iloc[[3, 50]].tolist() == [0.95, 0.9]
    upstream = ["ses_index", "device_reliability", "prereq_mastery"]
    pd.testing.assert_frame_equal(after[upstream], before[upstream])
    assert (after["avg_quiz_score"].iloc[[3, 50]] > before["avg_quiz_score"].iloc[[3, 50]]).all()


def test_an_edited_feature_keeps_its_value_whatever_its_causes_do():
    edits = pd.DataFrame({"practice_completion_rate": [0.95], "avg_quiz_score": [40.0]}, index=[3])
    assert sim.sample_after(50, 4, edits)["avg_quiz_score"].iloc[3] == 40.0


def test_no_change_gives_the_same_cohort_in_every_scenario():
    nothing = pd.DataFrame({"attendance_rate": [np.nan]}, index=[0])
    for scenario in ("baseline", "device_loan"):
        pd.testing.assert_frame_equal(
            sim.sample_after(80, 1, nothing, scenario), sim.sample(80, 1, scenario)
        )


def test_only_simulated_features_can_be_changed():
    with pytest.raises(ValueError, match="not simulated"):
        sim.sample_after(10, 0, pd.DataFrame({"shoe_size": [40]}, index=[0]))
