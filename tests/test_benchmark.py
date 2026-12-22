"""
test_benchmark.py — The models on public datasets, and the leaderboard over all of them.

The shared ``pipeline_run`` has made-up OULAD and UCI files in its data folder
(``fake_datasets``), so every design runs end to end without a download.
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandera")

from tests.fake_datasets import write_oulad, write_uci
from xai_ed import benchmark, cli
from xai_ed.config import GLASS_BOX_MODELS
from xai_ed.datasets import DatasetError, load_tables, oulad
from xai_ed.inference import delong_test, holm
from xai_ed.pipeline import stage_benchmark, stage_report
from xai_ed.settings import (
    Hyperparameters,
    RandomForestParams,
    Settings,
)


@pytest.fixture(scope="module")
def saved(pipeline_run):
    return json.loads((pipeline_run.settings.metrics_dir / "benchmarks.json").read_text())


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("oulad")
    write_oulad(folder)
    return load_tables(oulad.ADAPTER, folder)


# ── Splits ────────────────────────────────────────────────────────────────────


def test_the_latest_cohort_is_held_out_person_by_person(tables):
    latest, train, test, audit = benchmark.cohort_split(tables, seed=1)
    rows = pd.concat([t.frame for t in tables.values()])
    rows = rows[~rows.index.duplicated()]
    persons = {part: rows.loc[ids, "person_id"] for part, ids in [("train", train), ("test", test), ("audit", audit)]}  # fmt: skip
    assert latest == "2014J"
    assert set(rows.loc[train, "cohort"]) == {"2013J"}
    assert set(rows.loc[[*test, *audit], "cohort"]) == {"2014J"}
    everyone = {p: set(s) for p, s in persons.items()}
    assert not everyone["train"] & (everyone["test"] | everyone["audit"])
    assert not everyone["test"] & everyone["audit"]
    assert persons["test"].is_unique and persons["audit"].is_unique
    in_2014 = rows.loc[rows.cohort == "2014J", "person_id"]
    assert in_2014.duplicated().any(), "someone took both courses, or this tests nothing"
    assert everyone["test"] | everyone["audit"] == set(in_2014), "nobody is lost"
    assert set(rows.loc[rows.cohort == "2013J", "person_id"]) & set(in_2014)
    assert abs(len(test) - len(audit)) <= 1
    assert benchmark.cohort_split(tables, seed=1) == (latest, train, test, audit)


def test_one_cohort_cannot_be_held_out(tables):
    one = {
        k: type(t)(t.spec, t.point, t.frame[t.frame["cohort"] == "2013J"])
        for k, t in tables.items()
    }
    with pytest.raises(DatasetError, match="two cohorts"):
        benchmark.cohort_split(one, seed=1)


def test_folds_keep_a_person_together():
    rng = np.random.default_rng(0)
    y, persons = rng.integers(0, 2, 200), rng.integers(0, 60, 200).astype(str)
    folds = benchmark.person_folds(y, persons, 4, 2, seed=0)
    assert len(folds) == 8
    for train, val in folds:
        assert not set(persons[train]) & set(persons[val])
    for repeat in (folds[:4], folds[4:]):
        assert sorted(np.concatenate([v for _, v in repeat])) == list(range(200))
    unique = benchmark.person_folds(y, np.arange(200).astype(str), 4, 1, seed=0)
    rates = [y[v].mean() for _, v in unique]
    assert max(rates) - min(rates) < 0.03, "stratified by outcome"


# ── Results ───────────────────────────────────────────────────────────────────


def test_every_metric_has_an_interval(saved, pipeline_run):
    assert set(saved["datasets"]) == {"oulad", "uci_student"}
    for info in saved["datasets"].values():
        assert info["status"] == "evaluated" and len(info["points"]) == 3
        for point in info["points"]:
            assert set(point["models"]) == set(pipeline_run.models)
            for r in point["models"].values():
                assert set(r["metrics"]) == set(r["confidence_intervals"]) == set(benchmark.METRICS)
                for k, (lo, hi) in r["confidence_intervals"].items():
                    assert lo <= hi, k
                    if k != "ece":  # resampling makes ECE look larger: see the report
                        assert lo - 1e-9 <= r["metrics"][k] <= hi + 1e-9, k
                assert set(r["fairness"]) == set(info["demographics"])
                for f in r["fairness"].values():
                    assert set(f["confidence_intervals"]) == {
                        "disparate_impact_ratio",
                        "equal_opportunity_gap",
                        "demographic_parity_gap",
                    }


def test_glass_box_and_black_box_are_picked_on_training_data(saved):
    for info in saved["datasets"].values():
        tests = [p["glass_vs_black"] for p in info["points"]]
        for point, t in zip(info["points"], tests, strict=True):
            assert t["glass_box"] in GLASS_BOX_MODELS and t["black_box"] == "rf"
            assert t["difference"] == pytest.approx(t["auc_a"] - t["auc_b"])
            assert t["difference_lower"] <= t["difference"] <= t["difference_upper"]
            if info["evaluation"] == "latest_cohort":
                auc = {n: r["selection_auc"] for n, r in point["models"].items() if n != "rf"}
                assert t["glass_box"] == max(auc, key=auc.get)
        assert [t["p_holm"] for t in tests] == pytest.approx(holm([t["p_value"] for t in tests]))


def test_the_same_students_are_followed_from_week_to_week(saved, pipeline_run, tables):
    same = saved["datasets"]["oulad"]["same_students"]
    points = saved["datasets"]["oulad"]["points"]
    assert 0 < same["n"] <= min(p["n_test"] for p in points)
    assert (same["first"], same["last"]) == ("week_2", "week_8")
    for m in same["models"].values():
        assert m["gain"] == pytest.approx(m["roc_auc"]["week_8"] - m["roc_auc"]["week_2"])
        assert m["gain_ci"][0] <= m["gain"] <= m["gain_ci"][1]


def test_benchmarks_are_reproducible_with_any_number_of_workers(pipeline_run, tmp_path):
    cfg = pipeline_run.settings.model_copy(
        update={
            "benchmark_models": ["logreg", "rf"],
            "outputs_dir": tmp_path / "a",
            "workers": 1,
            "hyperparameters": Hyperparameters(rf=RandomForestParams(n_estimators=40)),
        }
    )
    stage_benchmark(cfg)
    stage_benchmark(cfg.model_copy(update={"outputs_dir": tmp_path / "b", "workers": 2}))
    a, b = (tmp_path / d / "metrics" / "benchmarks.json" for d in "ab")
    assert a.read_bytes() == b.read_bytes()
    assert str(tmp_path) not in a.read_text(), "no local paths in the results"


def test_a_dataset_that_is_not_here_is_listed_not_evaluated(tmp_path):
    cfg = Settings(data_dir=tmp_path / "data", outputs_dir=tmp_path / "out", models=["logreg"])
    result = stage_benchmark(cfg)
    assert {k: v["status"] for k, v in result["datasets"].items()} == {
        "oulad": "not_downloaded",
        "uci_student": "not_downloaded",
    }
    assert result["datasets"]["oulad"]["how_to_get"] == "xai-ed fetch oulad"
    assert benchmark.leaderboard({}, {}, result) == []
    path = cfg.metrics_dir / "benchmarks.json"
    assert path.exists()
    assert stage_benchmark(cfg.model_copy(update={"run_benchmarks": False})) is None
    assert not path.exists(), "a result that no longer matches the settings is removed"


def test_datasets_and_models_can_be_chosen(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_ED_BENCHMARK_REPEATS", "1")
    monkeypatch.setenv("XAI_ED_CV_FOLDS", "2")
    write_uci(tmp_path / "external" / "uci_student")
    common = ["--data-dir", str(tmp_path), "--outputs-dir", str(tmp_path / "o")]
    options = ["--models", "logreg,scorecard", "--datasets", "uci_student", "--bootstrap", "100"]
    assert cli.main(["benchmark", *common, *options, "--log-level", "CRITICAL"]) == 0
    result = json.loads((tmp_path / "o" / "metrics" / "benchmarks.json").read_text())
    assert list(result["datasets"]) == ["uci_student"]
    for point in result["datasets"]["uci_student"]["points"]:
        assert set(point["models"]) == {"logreg", "scorecard"}
        assert "glass_vs_black" not in point, "there is no black box to compare with"
    assert cli.main(["benchmark", *common, "--datasets", "nope", "--log-level", "CRITICAL"]) == 2


# ── Leaderboard ───────────────────────────────────────────────────────────────


def test_the_leaderboard_covers_simulated_and_real_students(pipeline_run, saved):
    from xai_ed.service import XaiService

    boards = XaiService(pipeline_run.settings).leaderboard()
    assert [(b["dataset"], b["point"]) for b in boards] == [
        ("synthetic", "window"),
        *(("oulad", w) for w in ("week_2", "week_4", "week_8")),
        *(("uci_student", p) for p in ("start", "period_1", "period_2")),
    ]
    for b in boards:
        auc = [r["metrics"]["roc_auc"] for r in b["rows"]]
        assert auc == sorted(auc, reverse=True)
        assert all("roc_auc" in r["confidence_intervals"] for r in b["rows"])
        axes = {sum(r["fairness"].values()) for r in b["rows"]}
        assert len(axes) == 1 and axes.pop() >= 3
    own = pipeline_run.results
    for r in boards[0]["rows"]:
        assert r["metrics"]["roc_auc"] == pytest.approx(own[r["model"]]["metrics"]["roc_auc"])


def test_the_report_and_figure_show_the_leaderboard(pipeline_run, tmp_path):
    cfg = pipeline_run.settings
    text = (cfg.outputs_dir / "report.md").read_text()
    for expected in (
        "## Leaderboard",
        "### Open University (OULAD): end of week 8",
        "### UCI Student Performance: start of the year",
        "### Glass box against black box, on every dataset",
        "### Open University (OULAD): how early?",
        "Licence: CC BY 4.0",
    ):
        assert expected in text, expected
    assert (cfg.outputs_dir / "figures" / "leaderboard.png").stat().st_size > 10_000

    # Without any public dataset the report says how to get one, and there is no figure
    outputs = tmp_path / "outputs"
    shutil.copytree(cfg.outputs_dir, outputs)
    alone = cfg.model_copy(update={"outputs_dir": outputs, "data_dir": tmp_path / "none"})
    stage_benchmark(alone)
    text = stage_report(alone).read_text()
    assert "not evaluated (`xai-ed fetch oulad`)" in text
    assert not (outputs / "figures" / "leaderboard.png").exists()


def test_the_comparison_is_the_one_delong_would_give(tables, pipeline_run):
    """The saved test is DeLong's on the held-out students, from freshly fitted models."""
    from xai_ed.decision import mastery_proba
    from xai_ed.train_model import build_calibrated_model

    cfg = pipeline_run.settings
    result = benchmark._latest_cohort(cfg, oulad.SPEC, tables, ["logreg", "rf"])
    _, train, test, _ = benchmark.cohort_split(tables, cfg.random_state)
    table = tables["week_8"]
    tr, te = table.frame.index.isin(train), table.frame.index.isin(test)
    p = {
        n: mastery_proba(
            build_calibrated_model(n, settings=cfg).fit(table.X[tr], table.y[tr]), table.X[te]
        )
        for n in ("logreg", "rf")
    }
    expected = delong_test(table.y[te], p["logreg"], p["rf"], cfg.ci_level)
    got = result["points"][-1]["glass_vs_black"]
    assert {k: got[k] for k in expected} == pytest.approx(expected)
