"""
test_data_gen.py — Tests for synthetic dataset generation with equity gaps, in every
scenario of the simulator and in the first (legacy) simulator.
"""

import hashlib

import pytest

from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.data_gen import SCENARIO_NAMES, generate_student_dataset

every_scenario = pytest.mark.parametrize("scenario", SCENARIO_NAMES)


@every_scenario
def test_output_shape(scenario):
    df = generate_student_dataset(n=500, seed=1, scenario=scenario)
    assert len(df) == 500
    assert TARGET_COLUMN in df.columns
    for col in FEATURE_COLUMNS:
        assert col in df.columns, f"Missing feature column: {col}"


@every_scenario
def test_demographic_columns_present(scenario):
    df = generate_student_dataset(n=100, seed=1, scenario=scenario)
    for col in ["gender", "ses_index", "first_gen"]:
        assert col in df.columns


@every_scenario
def test_feature_ranges(scenario):
    df = generate_student_dataset(n=500, seed=1, scenario=scenario)
    assert df["study_time_min"].between(0, 900).all()
    assert df["practice_completion_rate"].between(0, 1).all()
    assert df["avg_quiz_score"].between(0, 100).all()
    assert df["quiz_attempts"].between(0, 25).all()
    assert df["hint_usage_rate"].between(0, 1).all()
    assert df["attendance_rate"].between(0, 1).all()
    assert df["days_since_last_activity"].between(0, 30).all()
    assert df["stress_index"].between(0, 1).all()
    assert df["prereq_mastery"].between(0, 1).all()
    assert df["device_reliability"].between(0, 1).all()


@every_scenario
def test_target_is_binary(scenario):
    df = generate_student_dataset(n=200, seed=1, scenario=scenario)
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})


@every_scenario
def test_mastery_rate_reasonable(scenario):
    df = generate_student_dataset(n=1000, seed=42, scenario=scenario)
    rate = df[TARGET_COLUMN].mean()
    # Overall mastery rate should be between 70% and 90%
    assert 0.70 <= rate <= 0.90, f"Mastery rate out of expected range: {rate:.3f}"


@every_scenario
def test_ses_equity_gap(scenario):
    """Low-SES students should have a lower mastery rate than high-SES students."""
    df = generate_student_dataset(n=1500, seed=42, scenario=scenario)
    low_ses_rate = df[df["ses_index"] < 0.33][TARGET_COLUMN].mean()
    high_ses_rate = df[df["ses_index"] > 0.67][TARGET_COLUMN].mean()
    assert low_ses_rate < high_ses_rate, (
        f"Expected SES equity gap: low={low_ses_rate:.3f} should be < high={high_ses_rate:.3f}"
    )


@every_scenario
def test_first_gen_equity_gap(scenario):
    """First-generation students should have a lower mastery rate on average."""
    df = generate_student_dataset(n=1500, seed=42, scenario=scenario)
    first_gen_rate = df[df["first_gen"] == 1][TARGET_COLUMN].mean()
    cont_rate = df[df["first_gen"] == 0][TARGET_COLUMN].mean()
    assert first_gen_rate < cont_rate, (
        f"Expected first-gen gap: {first_gen_rate:.3f} should be < {cont_rate:.3f}"
    )


@every_scenario
def test_ses_affects_study_time(scenario):
    """Low-SES students should have lower average study time."""
    df = generate_student_dataset(n=1500, seed=42, scenario=scenario)
    low_ses_study = df[df["ses_index"] < 0.33]["study_time_min"].mean()
    high_ses_study = df[df["ses_index"] > 0.67]["study_time_min"].mean()
    assert low_ses_study < high_ses_study


@every_scenario
def test_reproducibility(scenario):
    df1 = generate_student_dataset(n=100, seed=99, scenario=scenario)
    df2 = generate_student_dataset(n=100, seed=99, scenario=scenario)
    assert df1.equals(df2)


@every_scenario
def test_different_seeds_differ(scenario):
    df1 = generate_student_dataset(n=100, seed=1, scenario=scenario)
    df2 = generate_student_dataset(n=100, seed=2, scenario=scenario)
    assert not df1.equals(df2)


def test_legacy_scenario_reproduces_the_first_simulator():
    """The dataset committed before Simulator 2.0, byte for byte."""
    csv = generate_student_dataset(n=3000, seed=42, scenario="legacy").to_csv(index=False)
    assert hashlib.md5(csv.encode()).hexdigest() == "136e44edb77df51ff0047e23a31e728f"
