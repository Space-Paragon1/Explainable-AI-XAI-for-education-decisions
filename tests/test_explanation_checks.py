"""
test_explanation_checks.py — Explanations checked where nobody knows the truth.

The shared ``pipeline_run`` checks its simulated students and the made-up OULAD and UCI
students (``fake_datasets``), with records missing not at random.
"""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandera")

from xai_ed import cli
from xai_ed import explanation_checks as C
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.datasets import DatasetError, DatasetSpec, Feature, PredictionPoint
from xai_ed.groundtruth import make_course
from xai_ed.inference import delong_test
from xai_ed.pipeline import stage_checks
from xai_ed.service import XaiService
from xai_ed.settings import Settings


@pytest.fixture(scope="module")
def saved(pipeline_run):
    path = pipeline_run.settings.metrics_dir / "explanation_checks.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def real(pipeline_run):
    return C.benchmark_data(pipeline_run.settings)


# ── What is checked ───────────────────────────────────────────────────────────


def test_every_dataset_is_checked_on_students_the_models_never_saw(real):
    assert set(real) == {"oulad", "uci_student"}
    for data in real.values():
        for fold in data.folds:
            assert not set(fold.X_train.index) & set(fold.X_test.index)
            assert fold.X_train.index.equals(fold.y_train.index)
            assert fold.X_test.index.equals(fold.y_test.index)
    assert len(real["oulad"].folds) == 1
    folds = real["uci_student"].folds
    everyone = np.concatenate([f.X_test.index for f in folds])
    assert len(folds) == 2 and len(set(everyone)) == len(everyone), "each student once"


def test_the_courses_of_oulad_are_one_reason(real, saved):
    reasons = real["oulad"].reasons
    assert len(reasons.columns(reasons.names.index("Course"))) == 7
    shown = saved["datasets"]["oulad"]
    assert shown["n_reasons"] == len(reasons) == 22 - 7 + 1
    assert set(shown["labels"]) == set(shown["models"]["logreg"]["importance"])
    assert shown["labels"]["mean_mark"] == "Mean mark"


def test_columns_that_belong_together_are_declared_once():
    def spec(*features: Feature) -> DatasetSpec:
        names = tuple(f.name for f in features)
        point = (PredictionPoint("now", "Now", names),)
        return DatasetSpec("x", "X", "", "", features, (), point, "cross_validation")

    a, b = (Feature(n, n, "", part_of="Course") for n in ("maths", "art"))
    age = Feature("age", "Age", "")
    assert spec(a, b, age).joint(["maths", "art", "age"]) == {"Course": ("maths", "art")}
    assert spec(a, b, age).joint(["maths", "age"]) == {"Course": ("maths",)}
    assert spec(age).joint(["age"]) == {}
    with pytest.raises(DatasetError, match="itself a feature"):
        spec(a, b, Feature("Course", "Course", ""))


def test_refits_use_different_halves_without_duplicates():
    halves = [C.half_of(101, seed=1, number=i) for i in range(3)]
    assert all(len(h) == 50 == len(set(h)) for h in halves)
    assert not np.array_equal(halves[0], halves[1])
    assert np.array_equal(halves[2], C.half_of(101, seed=1, number=2))


# ── Results ───────────────────────────────────────────────────────────────────


def test_every_model_is_checked_on_every_dataset(saved, pipeline_run):
    assert set(saved["datasets"]) == {"synthetic", "oulad", "uci_student"}
    for data in saved["datasets"].values():
        assert set(data["models"]) == set(pipeline_run.models)
        assert 10 <= data["n_students"] <= 20
        for m in data["models"].values():
            for part in ("faithfulness", "stability"):
                values, ci = m[part]["metrics"], m[part]["confidence_intervals"]
                assert set(values) == set(ci)
                for k, v in values.items():
                    if np.isfinite(v):
                        assert -1 <= v <= 1 + 1e-9, k
                        assert ci[k][0] - 1e-9 <= v <= ci[k][1] + 1e-9, k
            assert sum(m["importance"].values()) == pytest.approx(1, abs=1e-4)
            shares = list(m["importance"].values())
            assert shares == sorted(shares, reverse=True)
            assert [r["dropped"] for r in m["retrained"]] == sorted(
                {round(data["n_reasons"] * s) for s in C.RETRAIN_SHARES}
            )


def test_an_additive_model_explains_itself_faithfully(saved):
    """Its SHAP values are exact, so this holds on every dataset, right or wrong."""
    for data in saved["datasets"].values():
        f = data["models"]["logreg"]["faithfulness"]["metrics"]
        assert min(f["deletion"], f["insertion"]) > 0.85
        assert f["sensitivity_n"] > 0.85
        assert f["deletion"] > f["deletion_one_list"]


def test_the_loss_without_the_top_reasons_is_the_one_delong_would_give():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    full, top, other = (y + rng.normal(0, s, 300) for s in (0.5, 2.0, 0.8))
    cfg = Settings(ci_level=0.9)
    sets = {"top": [[top]], "bottom": [[full]], "random": [[other]]}
    got = C._retrained([y], [full], sets, cfg)
    want = delong_test(y, other, top, 0.9)
    assert got["extra_loss"] == pytest.approx(want["difference"])
    assert got["extra_loss_ci"] == pytest.approx(
        [want["difference_lower"], want["difference_upper"]]
    )
    assert got["auc_full"] == got["auc_bottom"] > got["auc_random"] > got["auc_top"]
    # Two folds: the mean over them, and an interval that allows for shared students
    twice = C._retrained(
        [y, y[::-1]],
        [full, full[::-1]],
        {k: [v[0], [v[0][0][::-1]]] for k, v in sets.items()},
        cfg,
    )
    assert twice["extra_loss"] == pytest.approx(got["extra_loss"])


# ── What the checks are worth ─────────────────────────────────────────────────


def test_the_checks_are_compared_with_the_truth(saved, pipeline_run):
    v = saved["validity"]
    assert v["n_courses"] == 2 and v["hyperparameters"] == ["hand_set"]
    assert set(v["checks"]) == {*C.FAITHFUL, *C.STABLE, *C.NUDGED} == set(C.CHECK_LABELS)
    for check in v["checks"].values():
        assert not check or -1 <= check["mean"] <= 1
    models = v["models"]["hand_set"]
    assert set(models) == set(pipeline_run.models)
    assert all(0 <= m["wrong_reason"]["mean"] <= 1 for m in models.values())


def test_a_check_that_follows_the_truth_scores_one(monkeypatch):
    """Courses replaced by made-up results: 'deletion' follows the truth, 'insertion' opposes it."""
    truth = {"logreg": 0.9, "rf": 0.5, "scorecard": 0.2}

    def fake(name, seed, n_train, n_test, cfg):
        right = truth[name] + 0.01 * seed
        made = dict.fromkeys((*C.FAITHFUL, *C.STABLE, *C.NUDGED), 0.5)
        return made | {"right": right, "deletion": right / 2, "insertion": -right, "within": 0.3}

    monkeypatch.setattr(C, "_course_job", fake)
    cfg = Settings(workers=1)
    v = C.check_validity(list(truth), cfg, [1, 2, 3], 100, 50)
    assert v["checks"]["deletion"]["mean"] == pytest.approx(1)
    assert v["checks"]["insertion"]["mean"] == pytest.approx(-1)
    assert v["checks"]["sensitivity_n"] == {}, "a check that never varies ranks nothing"
    assert v["models"]["hand_set"]["rf"]["right"]["mean"] == pytest.approx(0.52)
    assert C.check_validity(list(truth), cfg, [], 100, 50) is None
    legacy = cfg.model_copy(update={"scenario": "legacy"})
    assert C.check_validity(list(truth), legacy, [1], 100, 50) is None
    tuned = {n: {} for n in truth}
    both = C.check_validity(list(truth), cfg, [1], 100, 50, tuned)
    assert both["hyperparameters"] == ["hand_set", "tuned"] and both["n_models_compared"] == 6
    assert "interval" not in both["checks"]["deletion"], "one course has no spread"


def test_students_with_stable_reasons_are_told_apart():
    """On one real course, the stable third is compared with the unstable third."""
    cfg = Settings(checks_refits=3, workers=1)
    found = C._course_job("logreg", 5, 600, 200, cfg)
    assert set(C.CHECK_LABELS) <= set(found)
    assert 0 <= found["wrong_reason_most_stable"] <= found["wrong_reason_least_stable"] <= 1
    assert found["within"] > 0
    course = make_course(600, 200, 5)
    assert list(course.X_test) == FEATURE_COLUMNS


# ── The stage ─────────────────────────────────────────────────────────────────


def test_checks_are_reproducible_with_any_number_of_workers(pipeline_run, tmp_path):
    before = (pipeline_run.settings.metrics_dir / "explanation_checks.json").read_bytes()
    import shutil

    shutil.copytree(pipeline_run.settings.outputs_dir, tmp_path / "outputs")
    cfg = pipeline_run.settings.model_copy(
        update={"outputs_dir": tmp_path / "outputs", "workers": 2}
    )
    path = cfg.metrics_dir / "explanation_checks.json"
    path.unlink()
    stage_checks(cfg)
    assert path.read_bytes() == before
    assert XaiService(cfg).explanation_checks() == json.loads(before)
    figure = cfg.outputs_dir / "figures" / "explanation_checks.png"
    assert figure.exists()
    assert stage_checks(cfg.model_copy(update={"run_checks": False})) is None
    assert not path.exists() and not figure.exists()


def test_datasets_that_are_not_here_are_left_out(pipeline_run, tmp_path, monkeypatch):
    called = {}

    def fake(cfg, datasets, course_size, tuned):
        called.update(datasets=datasets, course_size=course_size)
        raise RuntimeError("far enough")

    monkeypatch.setattr("xai_ed.pipeline.run_checks", fake)
    frame = pd.read_csv(pipeline_run.settings.dataset_path)
    frame.to_csv(tmp_path / "student_data.csv", index=False)
    args = ["checks", "--data-dir", str(tmp_path)]
    args += ["--outputs-dir", str(pipeline_run.settings.outputs_dir)]
    with pytest.raises(RuntimeError, match="far enough"):
        cli.main(args)
    assert list(called["datasets"]) == ["synthetic"]
    fold = called["datasets"]["synthetic"].folds[0]
    assert called["course_size"] == (len(fold.X_train), len(fold.X_test))


def test_the_report_says_what_was_checked_and_what_it_is_worth(saved, pipeline_run):
    report = (pipeline_run.settings.outputs_dir / "report.md").read_text()
    section = report.split("## Do the explanations hold up?")[1].split("\n## ")[0]
    for data in saved["datasets"].values():
        table = section.split(f"### {data['title']}, {data['point'].lower()}")[1]
        for name, m in data["models"].items():
            shown = f"{m['retrained'][0]['auc_full']:.3f}"
            assert f"\n| {name} | {shown} | " in table, (data["title"], name)
    worth = section.split("### What are these checks worth?")[1]
    assert all(f"| {label} | " in worth for label in C.CHECK_LABELS.values())


def test_the_command_line_sets_the_stage():
    parse = cli.build_parser().parse_args
    args = ["checks", "--datasets", "oulad", "--cohorts", "3", "--workers", "2"]
    cfg = cli.settings_from_args(parse(args))
    assert cfg.benchmark_datasets == ["oulad"]
    assert cfg.quality_cohorts == 3 and cfg.workers == 2
    assert not cli.settings_from_args(parse(["run", "--skip-checks"])).run_checks
