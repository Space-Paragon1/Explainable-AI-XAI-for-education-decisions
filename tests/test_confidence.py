"""
test_confidence.py — Ranges around explanations: known answers, the store, and its test.
"""

import numpy as np
import pandas as pd
import pytest

from xai_ed.confidence import (
    _pooled,
    build_confidence_stores,
    confidence_store_path,
    is_firm,
    load_confidence_store,
    lookup_confidence,
    measure_confidence,
    range_validity,
    score_ranges,
)
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.settings import Settings


def test_the_spread_over_halves_is_the_standard_error_of_a_mean():
    """For a mean, the delete-half jackknife must recover σ/√n."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    halves = np.array([rng.permutation(x)[:500].mean() for _ in range(4000)])
    refits = halves[:, None, None]
    c = measure_confidence(np.array([[x.mean()]]), refits, level=0.95, top_k=1)
    expected = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert c.margin[0, 0] == pytest.approx(expected, rel=0.05)


def test_shares_of_refits_that_agree():
    phi = np.array([[3.0, -2.0, 0.5]])
    refits = np.array(
        [[[3.0, -1.0, 0.1]], [[1.0, -2.0, -0.1]], [[2.0, 1.0, 0.2]], [[5.0, -4.0, 0]]]
    )
    c = measure_confidence(phi, refits, level=0.9, top_k=2)
    assert c.same_direction.tolist() == [[1.0, 0.75, 0.5]]
    assert c.main_reason.tolist() == [[1.0, 1.0, 0.0]]
    assert c.same_main_reason.tolist() == [0.75]  # the second refit puts the second first


def test_a_model_that_never_changes_is_certain():
    phi = np.array([[1.0, -0.5]])
    c = measure_confidence(phi, np.stack([phi] * 5), level=0.95, top_k=1)
    assert np.all(c.margin == 0) and np.all(is_firm(phi, c.margin))
    assert c.same_main_reason.tolist() == [1.0]


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="two refits"):
        measure_confidence(np.ones((1, 2)), np.ones((1, 1, 2)), 0.95, 1)
    with pytest.raises(ValueError, match="do not match"):
        measure_confidence(np.ones((1, 2)), np.ones((3, 1, 3)), 0.95, 1)


def test_score_ranges_on_known_cases():
    truth = np.array([[2.0, -1.0, 0.0]])
    phi = np.array([[2.0, 1.0, 0.1]])
    new = np.stack([phi - 0.1, phi + 0.1])
    scores = score_ranges(phi, np.array([[0.5, 0.5, 0.5]]), new, truth, top_k=2)
    assert scores["holds_average"] == 1.0
    assert scores["holds_truth"] == pytest.approx(2 / 3)  # the second is 2 away
    assert scores["firm_reasons"] == 1.0
    assert scores["wrong_if_firm"] == 0.5
    assert np.isnan(scores["wrong_if_uncertain"])
    assert (scores["n_if_firm"], scores["n_if_uncertain"]) == (2, 0)


def test_shares_over_courses_count_every_case_once():
    runs = [
        {"wrong_if_firm": 0.0, "n_if_firm": 300, "holds_average": 0.9},
        {"wrong_if_firm": 0.4, "n_if_firm": 100, "holds_average": 0.7},
        {"wrong_if_firm": float("nan"), "n_if_firm": 0, "holds_average": 0.8},
    ]
    assert _pooled(runs, "wrong_if_firm") == {
        "mean": pytest.approx(0.1),
        "lowest": 0,
        "highest": 0.4,
    }
    assert _pooled(runs, "holds_average")["mean"] == pytest.approx(0.8)
    few = [{"wrong_if_firm": 0.5, "n_if_firm": 4}]
    assert _pooled(few, "wrong_if_firm") is None, "four cases say nothing"


def test_stores_hold_every_test_student(pipeline_run):
    level = pipeline_run.settings.ci_level
    for name in pipeline_run.models:
        store = load_confidence_store(
            confidence_store_path(pipeline_run.paths.explanations_dir, name)
        )
        assert store is not None and (store["level"] == level).all()
        margins = store[[f"{f}|margin" for f in FEATURE_COLUMNS]].to_numpy()
        assert np.isfinite(margins).all() and (margins >= 0).all()
        assert store["same_main_reason"].between(0, 1).all()


def test_a_row_is_only_used_for_the_same_model_and_features(pipeline_run):
    from xai_ed.service import XaiService

    service = XaiService(pipeline_run.settings)
    X = service.require_data().X_test
    sid, row = X.index[0], X.iloc[[0]]
    name = pipeline_run.models[0]
    found = service.student_confidence(name, sid, row)
    assert found is not None and found.margin.shape == (len(FEATURE_COLUMNS),)
    edited = row.assign(study_time_min=row["study_time_min"] + 200)
    assert service.student_confidence(name, sid, edited) is None
    assert service.student_confidence(name, "nobody", row) is None
    assert lookup_confidence(None, sid, 0.0, FEATURE_COLUMNS) is None


def test_ranges_hold_what_they_promise_on_simulated_courses():
    """A stable model's ranges must hold most averages over new classes."""
    cfg = Settings(confidence_refits=8, confidence_courses=2, workers=1)
    result = range_validity(["logreg"], cfg, (900, 200))
    scores = result["models"]["logreg"]
    assert result["n_courses"] == 2 and result["n_new_classes"] == 8
    assert scores["holds_average"]["mean"] > 0.75
    assert scores["holds_truth"]["mean"] < scores["holds_average"]["mean"]
    assert (
        range_validity(["logreg"], cfg.model_copy(update={"confidence_courses": 0}), (9, 9)) is None
    )


def test_the_stage_can_be_switched_off(pipeline_run, tmp_path):
    from xai_ed.pipeline import stage_confidence

    cfg = Settings(outputs_dir=tmp_path, run_confidence=False)
    stale = confidence_store_path(cfg.explanations_dir, "rf")
    stale.parent.mkdir(parents=True)
    pd.DataFrame({"student_id": []}).to_parquet(stale)
    assert stage_confidence(cfg) is None
    assert not stale.exists()


def test_ranges_do_not_depend_on_the_number_of_workers(pipeline_run):
    from xai_ed.service import XaiService

    service = XaiService(pipeline_run.settings)
    data = service.require_data()
    models = {"logreg": service.model("logreg").pipeline}
    args = (models, data.X_train, data.y_train, data.X_test.iloc[:20])
    base = {"confidence_refits": 3, "missing_data": "mnar"}
    one = build_confidence_stores(*args, Settings(**base, workers=1))["logreg"]
    two = build_confidence_stores(*args, Settings(**base, workers=2))["logreg"]
    pd.testing.assert_frame_equal(one, two)
