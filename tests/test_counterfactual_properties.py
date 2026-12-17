"""
test_counterfactual_properties.py — Property-based tests (Hypothesis) for counterfactuals.

For any student the greedy search may be handed, the suggested edits must:
* stay inside each feature's bounds and move only in the allowed direction,
* touch only controllable behaviours (never stress or device reliability),
* never lower the calibrated probability of mastery,
* be consistent: applying the edits reproduces ``new_prob``, and the status
  agrees with the threshold.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES, TARGET_COLUMN
from xai_ed.counterfactual import CONTROLLABLE, CounterfactualConfig, generate_counterfactual
from xai_ed.data_gen import generate_student_dataset
from xai_ed.decision import decision_threshold
from xai_ed.settings import Settings
from xai_ed.train_model import build_calibrated_model

# The same ranges the REST API accepts (app.StudentFeatures)
RANGES = {
    "study_time_min": (0.0, 900.0),
    "practice_completion_rate": (0.0, 1.0),
    "avg_quiz_score": (0.0, 100.0),
    "quiz_attempts": (0, 25),
    "hint_usage_rate": (0.0, 1.0),
    "attendance_rate": (0.0, 1.0),
    "days_since_last_activity": (0.0, 30.0),
    "stress_index": (0.0, 1.0),
    "prereq_mastery": (0.0, 1.0),
    "device_reliability": (0.0, 1.0),
}
CFG = CounterfactualConfig()
PROPERTY_SETTINGS = settings(
    max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _feature(name):
    lo, hi = RANGES[name]
    if isinstance(lo, int):
        return st.integers(lo, hi).map(float)
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


students = st.fixed_dictionaries({f: _feature(f) for f in FEATURE_COLUMNS}).map(
    lambda d: pd.Series(d, dtype=float)[FEATURE_COLUMNS]
)


# A small single-threaded forest: the greedy search calls predict_proba thousands of times
FAST = Settings(hyperparameters={"rf": {"n_estimators": 60, "n_jobs": 1}})


@pytest.fixture(scope="module", params=["logreg", "rf"])
def model(request):
    df = generate_student_dataset(n=600, seed=5)
    return build_calibrated_model(request.param, settings=FAST).fit(
        df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)
    )


def _proba(model, row):
    return float(model.predict_proba(pd.DataFrame([row]))[:, 1][0])


@PROPERTY_SETTINGS
@given(x=students)
def test_edits_are_bounded_directional_and_controllable(model, x):
    cf = generate_counterfactual(model, x)
    for feature, value in cf["edits"].items():
        assert feature in CONTROLLABLE
        assert feature not in STRUCTURAL_FEATURES
        lo, hi = CFG.bounds[feature]
        assert lo - 1e-9 <= value <= hi + 1e-9
        if CFG.step_sizes[feature] > 0:
            assert value >= x[feature] - 1e-4  # edits are rounded to 4 decimals
        else:
            assert value <= x[feature] + 1e-4


@PROPERTY_SETTINGS
@given(x=students)
def test_probability_never_decreases_and_steps_are_capped(model, x):
    cf = generate_counterfactual(model, x)
    assert cf["new_prob"] >= cf["base_prob"] - 1e-9
    assert np.isclose(cf["delta_prob"], cf["new_prob"] - cf["base_prob"], atol=2e-4)
    assert 0 <= cf["steps_taken"] <= CFG.max_steps
    assert len(cf["edits"]) <= cf["steps_taken"]


@PROPERTY_SETTINGS
@given(x=students)
def test_status_agrees_with_threshold_and_edits_reproduce_new_prob(model, x):
    cf = generate_counterfactual(model, x)
    threshold = decision_threshold(model)
    base = _proba(model, x)

    if cf["status"] == "already_on_track":
        assert base >= threshold
        assert cf["edits"] == {} and cf["steps_taken"] == 0
        return

    assert base < threshold
    edited = x.copy()
    for feature, value in cf["edits"].items():
        edited[feature] = value
    p_edited = _proba(model, edited)
    # The edits are exactly the values that were scored; new_prob is rounded to 4 decimals
    assert abs(p_edited - cf["new_prob"]) <= 5e-5 + 1e-12
    if cf["status"] == "flipped":
        assert p_edited >= threshold
    else:
        assert cf["status"] == "not_flipped"
        assert cf["new_prob"] < threshold


@PROPERTY_SETTINGS
@given(x=students)
def test_unedited_features_are_untouched(model, x):
    cf = generate_counterfactual(model, x)
    untouched = set(FEATURE_COLUMNS) - set(cf["edits"])
    assert set(STRUCTURAL_FEATURES) <= untouched
