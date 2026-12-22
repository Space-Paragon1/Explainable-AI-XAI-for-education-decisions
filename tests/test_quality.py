"""
test_quality.py — The explanation quality stage (``xai_ed.quality``) on a small run.
"""

import json

import numpy as np
import pytest

from xai_ed import cli
from xai_ed.config import GLASS_BOX_MODELS
from xai_ed.pipeline import _report_quality, stage_quality
from xai_ed.quality import COURSE_METRICS, plot_quality
from xai_ed.service import XaiService
from xai_ed.settings import Settings

PROBABILITIES = {"top_k_precision", "right_direction", "wrong_reason", "advised", "no_real_gain"}


@pytest.fixture(scope="module")
def result(quality_run):
    return quality_run.result


def _walk(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def test_every_model_is_scored_on_every_question(result, quality_run):
    assert set(result["models"]) == set(quality_run.models)
    assert result["evaluation"]["courses"]["seeds"] == [8, 9], "never the pipeline's own seed"
    for name, m in result["models"].items():
        assert m["glass_box"] == (name in GLASS_BOX_MODELS)
        assert set(m["methods"]["scores"]) >= {"shap", "lime"}
        assert ("shap_interventional" in m["methods"]["scores"]) == (name == "rf")
        assert m["methods"]["n_students"] == quality_run.settings.lime_n
        for version in ("hand_set", "tuned"):
            courses = m["courses"][version]
            assert set(courses) <= {"selection_auc", *COURSE_METRICS}
            assert all(len(c["values"]) <= 2 for k, c in courses.items() if k != "selection_auc")
    floats = [v for v in _walk(result) if isinstance(v, float)]
    assert np.isfinite(floats).all(), "every number in the file is valid JSON"


def test_intervals_hold_their_estimate(result):
    for m in result["models"].values():
        for part in (m["explanations"]["local"], m["explanations"]["global"], m["recommendations"]):
            for metric, value in part["metrics"].items():
                low, high = part["confidence_intervals"][metric]
                assert low - 1e-9 <= value <= high + 1e-9, metric
                assert metric not in PROBABILITIES or 0 <= low <= high <= 1


def test_models_that_add_up_have_no_interactions(result):
    assert result["truth"]["interactions"]["n_pairs"] == 1
    for name in ("logreg", "scorecard"):
        assert result["models"][name]["interactions"]["n_pairs"] == 0
    assert result["models"]["rf"]["interactions"]["n_pairs"] > 10


def test_the_finalists_are_picked_on_prediction(result):
    for version, test in result["glass_vs_black"].items():
        auc = {
            n: m["courses"][version]["selection_auc"]["mean"] for n, m in result["models"].items()
        }
        glass = {n: a for n, a in auc.items() if n in GLASS_BOX_MODELS}
        assert test["glass_box"] == max(glass, key=glass.__getitem__)
        assert test["black_box"] == "rf"
        for t in test["tests"].values():
            assert t["lower"] <= t["difference"] <= t["upper"]
            assert t["p_value"] <= t["p_holm"] <= 1


def test_the_stage_is_reproducible_with_any_number_of_workers(quality_run):
    path = quality_run.settings.metrics_dir / "explanation_quality.json"
    before = path.read_bytes()
    stage_quality(quality_run.settings.model_copy(update={"workers": 2}))
    assert path.read_bytes() == before
    assert XaiService(quality_run.settings).explanation_quality() == json.loads(before)
    assert (quality_run.settings.outputs_dir / "figures" / "explanation_quality.png").exists()


@pytest.fixture
def copied(quality_run, tmp_path):
    """The same run in a folder of its own, for tests that change its files."""
    import shutil

    shutil.copytree(quality_run.settings.outputs_dir, tmp_path / "outputs")
    return quality_run.settings.model_copy(update={"outputs_dir": tmp_path / "outputs"})


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"run_quality": False}, "switched off"),
        ({"scenario": "legacy"}, "legacy simulator"),
        ({"prediction_week": 3}, "complete records of the whole window"),
        ({"missing_data": "mnar"}, "complete records of the whole window"),
        ({"data_seed": 99}, "regenerate the data"),
        ({"n_students": 500}, "regenerate the data"),
    ],
)
def test_without_a_known_truth_there_is_no_result(copied, change, reason, caplog):
    """An earlier result is removed: it would describe other data."""
    cfg = copied.model_copy(update=change)
    path = cfg.metrics_dir / "explanation_quality.json"
    assert path.exists()
    with caplog.at_level("INFO"):
        assert stage_quality(cfg) is None
    assert any(reason in getattr(r, "reason", "") for r in caplog.records)
    assert not path.exists()
    assert not (cfg.outputs_dir / "figures" / "explanation_quality.png").exists()
    assert XaiService(cfg).explanation_quality() == {}


def test_the_report_explains_the_result(result, quality_run):
    text = "\n".join(_report_quality(result))
    for heading in (
        "## Are the explanations right?",
        "### Hand-set hyperparameters",
        "### Tuned hyperparameters",
        "### SHAP or LIME?",
    ):
        assert heading in text
    rows = [line for line in text.splitlines() if line.startswith("| rf |")]
    assert len(rows) == 3, "a row per version, and one for SHAP or LIME"
    assert "logreg none" in text and "nan" not in text
    assert _report_quality({}) == []


def test_without_courses_only_the_test_students_are_scored(copied):
    cfg = copied.model_copy(update={"quality_cohorts": 0, "quality_models": ["logreg"]})
    result = stage_quality(cfg)
    assert list(result["models"]) == ["logreg"]
    assert set(result["models"]["logreg"]["courses"].values()) == {None}
    assert set(result["glass_vs_black"].values()) == {None}
    figure = cfg.outputs_dir / "figures" / "explanation_quality.png"
    assert not figure.exists() and plot_quality(result, figure) is None
    assert "### On the test students" in _report_quality(result)


def test_without_a_search_only_the_hand_set_models_are_run(copied):
    (copied.metrics_dir / "nested_cv.json").unlink()
    result = stage_quality(copied.model_copy(update={"quality_models": ["logreg", "scorecard"]}))
    assert result["evaluation"]["courses"]["hyperparameters"] == ["hand_set"]
    assert set(result["glass_vs_black"]) == {"hand_set"}
    assert result["glass_vs_black"]["hand_set"] is None, "there is no black box to compare with"


def test_the_command_line_sets_the_stage():
    args = cli.build_parser().parse_args(["quality", "--cohorts", "3", "--workers", "2"])
    cfg = cli.settings_from_args(args)
    assert cfg.quality_cohorts == 3 and cfg.workers == 2
    assert not cli.settings_from_args(
        cli.build_parser().parse_args(["run", "--skip-quality"])
    ).run_quality
    with pytest.raises(ValueError):
        Settings(quality_top_k=0)
