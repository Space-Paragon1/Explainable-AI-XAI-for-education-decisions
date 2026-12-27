"""
test_artifacts.py — Checks on a pipeline run's artifacts (formerly scripts/test_project.py).

By default the checks run on the small fresh run of the ``pipeline_run`` fixture. To
check a real run (e.g. after ``make all``), point pytest at its outputs directory:

    pytest tests/test_artifacts.py --artifacts outputs

which also turns on the quality bars a 600-student run cannot be held to
(ROC-AUC > 0.70, ECE < 0.05 or < 0.075 for the points scorecard, mean P(mastery)
within 0.05 of the base rate).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from xai_ed.agreement import rank_agreement
from xai_ed.config import (
    DEMOGRAPHIC_COLUMNS,
    FEATURE_COLUMNS,
    GLASS_BOX_MODELS,
    ID_COLUMN,
    TARGET_COLUMN,
    TRUE_P_COLUMN,
)
from xai_ed.conformal import conformal_rule, set_metrics
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.data_loader import (
    file_sha256,
    load_audit_frame,
    load_frame,
    load_split,
    load_split_frames,
)
from xai_ed.decision import decision_threshold
from xai_ed.evaluate import roc_auc
from xai_ed.explain import ShapExplainer, load_shap_store, shap_store_path
from xai_ed.fairness import compute_fairness_metrics
from xai_ed.glassbox import is_additive
from xai_ed.lime_explain import lime_store_path, load_lime_store
from xai_ed.manifest import read_manifest, verify_model_file
from xai_ed.service import XaiService
from xai_ed.settings import Settings
from xai_ed.simulator import true_effects


@pytest.fixture(scope="module")
def run(request):
    outputs = request.config.getoption("--artifacts")
    if outputs:
        settings = Settings(outputs_dir=Path(outputs))
        if not settings.splits_path.exists():
            pytest.skip(f"no pipeline run in {settings.outputs_dir}")
        full = True
    else:
        settings = request.getfixturevalue("pipeline_run").settings
        full = False
    svc = XaiService(settings)
    train_df, test_df = load_split_frames(settings.dataset_path, settings.splits_path)
    return SimpleNamespace(
        settings=settings,
        full=full,
        svc=svc,
        models={n: t.pipeline for n, t in svc.models().items()},
        df=load_frame(settings.dataset_path),
        train_df=train_df,
        test_df=test_df,
        X_test=test_df[FEATURE_COLUMNS],
        y_test=test_df[TARGET_COLUMN].astype(int),
    )


# ── Data and split ────────────────────────────────────────────────────────────


def test_dataset_columns(run):
    df = run.df
    assert ID_COLUMN in df.columns and df[ID_COLUMN].is_unique
    assert TARGET_COLUMN in df.columns
    assert all(c in df.columns for c in DEMOGRAPHIC_COLUMNS)


def test_ses_equity_gap_exists(run):
    df = run.df
    low = df[df["ses_index"] < 0.33][TARGET_COLUMN].mean()
    high = df[df["ses_index"] > 0.67][TARGET_COLUMN].mean()
    assert low < high


def test_split_is_disjoint_complete_and_matches_the_data(run):
    split = load_split(run.settings.splits_path)
    parts = [split.train_ids, split.test_ids, split.audit_ids]
    assert set().union(*parts) == set(run.df.index)
    assert sum(map(len, parts)) == len(run.df)
    assert len(split.audit_ids) == round(run.settings.audit_size * len(run.df))
    assert split.data_sha256 == file_sha256(run.settings.dataset_path)


# ── Models and manifests ──────────────────────────────────────────────────────


def test_models_load_with_thresholds(run):
    assert run.models, "no trained models"
    assert not run.svc.load_errors
    for name, model in run.models.items():
        assert 0 < decision_threshold(model) < 1, name


def test_every_model_has_a_matching_manifest(run):
    split = load_split(run.settings.splits_path)
    for name in run.models:
        path = run.settings.models_dir / f"{name}.joblib"
        manifest = verify_model_file(path, require_manifest=True)
        assert manifest["model"] == name
        assert manifest["data_sha256"] == split.data_sha256
        assert manifest["libraries"]["scikit-learn"]
        assert manifest["calibration"]["threshold"] == pytest.approx(
            decision_threshold(run.models[name])
        )
        assert manifest["config"]["target_at_risk_recall"] == pytest.approx(
            run.models[name].target_at_risk_recall
        )
        assert read_manifest(path)["metrics"]["roc_auc"] > 0.5, "evaluate stage adds metrics"


def test_probabilities_are_calibrated(run):
    for name, model in run.models.items():
        p = model.predict_proba(run.X_test)[:, 1]
        assert ((p >= 0) & (p <= 1)).all(), name
        tolerance = 0.05 if run.full else 0.10
        assert abs(p.mean() - run.y_test.mean()) < tolerance, (name, p.mean(), run.y_test.mean())


# ── Counterfactuals and fairness ──────────────────────────────────────────────


def test_counterfactual_on_a_test_student(run):
    model = run.models.get("rf") or next(iter(run.models.values()))
    cf = generate_counterfactual(model, run.X_test.iloc[0].copy())
    assert cf["status"] in {"flipped", "not_flipped", "already_on_track"}
    assert cf["new_prob"] >= cf["base_prob"] - 1e-6
    assert "stress_index" not in cf["edits"]


def test_fairness_report_matches_live_computation(run):
    report = json.loads((run.settings.metrics_dir / "fairness.json").read_text())
    audit = load_audit_frame(run.settings.dataset_path, run.settings.splits_path)
    assert audit is not None
    assert report["evaluated_on"] == {"set": "audit", "n": len(audit)}
    X, y, demo = audit[FEATURE_COLUMNS], audit[TARGET_COLUMN], audit[DEMOGRAPHIC_COLUMNS]
    for name, model in run.models.items():
        for group in DEMOGRAPHIC_COLUMNS:
            live = compute_fairness_metrics(
                model, X, y, demo, group, tolerances=run.settings.fairness
            )
            stored = report["models"][name][group]
            assert 0 <= stored["disparate_impact_ratio"] <= 1
            assert stored["disparate_impact_ratio"] == pytest.approx(
                live["disparate_impact_ratio"], abs=1e-9
            )
            assert stored["fairness_flags"] == live["fairness_flags"]
            # Every gap has its interval, and so does every rate of every group
            for low, high in stored["confidence_intervals"].values():
                assert 0 <= low <= high <= 1
            assert set(stored["group_intervals"]) == set(stored["group_metrics"])


# ── Explanation stores ────────────────────────────────────────────────────────


def test_shap_store_covers_the_test_set_and_matches_live(run):
    rng = np.random.default_rng(0)
    explanations = run.settings.explanations_dir
    for name, model in run.models.items():
        assert (explanations / f"{name}_shap_summary.png").exists()
        store = load_shap_store(shap_store_path(explanations, name))
        assert store is not None, name
        assert set(run.X_test.index) <= set(store.index)
        sample = list(
            rng.choice(run.X_test.index.to_numpy(), size=min(25, len(run.X_test)), replace=False)
        )
        live = ShapExplainer(model).explain(run.X_test.loc[sample])
        stored = store.loc[sample, FEATURE_COLUMNS].to_numpy(dtype=float)
        assert float(np.abs(stored - live.values).max()) < 1e-6, name


def test_lime_rows_are_test_students(run):
    for name in run.models:
        lime = load_lime_store(lime_store_path(run.settings.explanations_dir, name))
        if lime is not None:
            assert set(lime.index) <= set(run.X_test.index), name


def test_explanation_index_uses_relative_paths(run):
    index = json.loads((run.settings.explanations_dir / "index.json").read_text())
    for name, entry in index.items():
        for key, value in entry.items():
            if key.endswith(("_parquet", "_plot")):
                assert not Path(value).is_absolute(), (name, key, value)
                assert (run.settings.outputs_dir / value).exists(), (name, key, value)


# ── Metrics and report ────────────────────────────────────────────────────────


def test_metrics_json(run):
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    for name in run.models:
        m = metrics[name]["metrics"]
        assert "at_risk_recall" in m and "at_risk_pr_auc" in m
        assert metrics[name]["calibration"]["threshold"] == pytest.approx(
            decision_threshold(run.models[name]), abs=1e-9
        )
        if run.full:
            assert m["roc_auc"] > 0.70, (name, m["roc_auc"])
            # A points score can only output one probability per total (13 here), so its
            # binned calibration error is held to a looser bar
            ece_bar = 0.075 if name == "scorecard" else 0.05
            assert m["ece"] < ece_bar, (name, m["ece"])
        else:
            assert m["roc_auc"] > 0.60, (name, m["roc_auc"])


def test_metrics_carry_intervals_policies_and_tests(run):
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    ev = metrics["evaluation"]
    n_pts = len(metrics["decision_curve"]["risk_thresholds"])
    for name in run.models:
        r = metrics[name]
        for key in ("roc_auc", "at_risk_recall", "at_risk_precision", "expected_cost"):
            lo, hi = r["confidence_intervals"][key]
            assert lo <= r["metrics"][key] <= hi, (name, key)
        # Repeated students bias ECE upward, so its interval may start above the estimate
        lo, hi = r["confidence_intervals"]["ece"]
        assert lo < hi and r["metrics"]["ece"] <= hi, name
        assert "threshold" not in r["confidence_intervals"]  # fixed on training data
        d = r["decision"]
        assert d["policy"] == ev["decision_policy"]
        assert d["threshold"] == pytest.approx(r["metrics"]["threshold"])
        assert set(d["alternatives"]) == {"recall", "cost", "capacity"}
        assert d["alternatives"][d["policy"]]["threshold"] == pytest.approx(d["threshold"])
        assert len(r["decision_curve"]) == n_pts
    n_pairs = len(run.models) * (len(run.models) - 1) // 2
    for family in ("auc_tests", "mcnemar_tests"):
        tests = metrics.get(family, [])
        assert len(tests) == n_pairs
        assert all(t["p_value"] <= t["p_holm"] <= 1.0 for t in tests)
    for t in metrics.get("mcnemar_tests", []):
        assert t["flag_rate"] == pytest.approx(ev["matched_flag_rate"])


def test_metrics_compare_models_with_the_truth(run):
    """Synthetic runs score every model against the simulator's true P(mastery)."""
    if TRUE_P_COLUMN not in run.test_df.columns:
        pytest.skip("this dataset has no true probabilities (legacy or real data)")
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    truth = metrics["truth"]
    lo, hi = truth["confidence_intervals"]["roc_auc"]
    assert lo <= truth["metrics"]["roc_auc"] <= hi
    p_true = run.test_df[TRUE_P_COLUMN].to_numpy()
    for name, model in run.models.items():
        v = metrics[name]["vs_truth"]
        p = model.predict_proba(run.X_test)[:, 1]
        assert v["metrics"]["mean_abs_error"] == pytest.approx(np.mean(np.abs(p - p_true)))
        assert v["metrics"]["rmse"] >= v["metrics"]["mean_abs_error"]
        gap = v["roc_auc_gap"]
        assert gap["difference"] == pytest.approx(
            metrics[name]["metrics"]["roc_auc"] - truth["metrics"]["roc_auc"], abs=1e-9
        )
        assert gap["lower"] <= gap["difference"] <= gap["upper"]
    report = (run.settings.outputs_dir / "report.md").read_text()
    assert "## Against the truth" in report
    # The truth is not listed as a model; the sections on harms and advice compare with it
    assert "| truth |" not in report.split("## Who is missed")[0]


def test_metrics_files_are_portable(run):
    """No absolute paths: the files are the same wherever the repo is cloned."""
    root = str(run.settings.outputs_dir)
    for path in (
        run.settings.metrics_dir / "metrics.json",
        run.settings.metrics_dir / "fairness.json",
        run.settings.metrics_dir / "nested_cv.json",
    ):
        assert root not in path.read_text(), path


def test_report_lists_every_model(run):
    report = (run.settings.outputs_dir / "report.md").read_text()
    for name in run.models:
        assert f"| {name} |" in report


def test_nested_cv_covers_the_models(run):
    nested = json.loads((run.settings.metrics_dir / "nested_cv.json").read_text())
    assert set(nested["models"]) == set(run.settings.nested_models or run.models)
    assert nested["n_train"] == len(run.train_df)
    n_outer = run.settings.nested_folds * run.settings.nested_repeats
    for m in nested["models"].values():
        assert len(m["chosen"]) == len(m["gain"]["folds"]) == n_outer
        assert m["gain"]["lower"] <= m["gain"]["mean"] <= m["gain"]["upper"]
        if run.full:
            # on held-out students nothing beats the truth, up to sampling noise
            truth = nested["truth"]["roc_auc"]["mean"]
            assert 0.70 < m["tuned"]["roc_auc"]["mean"] < truth + 0.01
    assert "## Is tuning worth it?" in (run.settings.outputs_dir / "report.md").read_text()


def test_timeline_matches_the_trained_models(run):
    """At the prediction week the timeline scores the trained models themselves."""
    if not run.settings.weekly_path.exists():
        pytest.skip("no weekly records (legacy simulator)")
    timeline = json.loads((run.settings.metrics_dir / "timeline.json").read_text())
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    week = run.settings.prediction_week
    assert timeline["prediction_week"] == week == metrics["evaluation"]["prediction_week"]
    assert set(timeline["models"]) == set(run.models)
    for name, m in timeline["models"].items():
        row = next(r for r in m["weeks"] if r["week"] == week)
        assert row["roc_auc"] == pytest.approx(metrics[name]["metrics"]["roc_auc"], abs=1e-9)
        assert row["threshold"] == pytest.approx(metrics[name]["calibration"]["threshold"])
    assert (run.settings.outputs_dir / "figures" / "timeline.png").stat().st_size > 0
    assert "## How early can we predict?" in (run.settings.outputs_dir / "report.md").read_text()

    # each test student's weeks add up to their features
    from xai_ed.weekly import features_at_week

    sid = run.X_test.index[3]
    weeks = run.svc.weekly(sid)
    assert list(weeks.index) == list(range(1, week + 1))
    rebuilt = features_at_week(
        run.test_df.loc[[sid]], weeks.reset_index().assign(student_id=sid), week
    )
    np.testing.assert_allclose(rebuilt[FEATURE_COLUMNS], run.X_test.loc[[sid]])


def test_missing_data_matches_the_trained_models(run):
    """The missing-data stage reuses the trained models on the same test students."""
    path = run.settings.metrics_dir / "missing.json"
    if run.settings.scenario == "legacy":
        assert not path.exists()
        return
    result = json.loads(path.read_text())
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    mode = run.settings.missing_data
    assert result["pipeline_missing_data"] == mode == metrics["evaluation"]["missing_data"]
    reused = "complete" if mode == "none" else "indicators"
    assert set(result["models"]) == set(run.models)
    for name, rows in result["models"].items():
        assert list(rows) == ["complete", "indicators", "impute", "drop"]
        assert rows[reused]["roc_auc"] == pytest.approx(
            metrics[name]["metrics"]["roc_auc"], abs=1e-9
        )
        assert rows[reused]["threshold"] == pytest.approx(metrics[name]["calibration"]["threshold"])
    gaps = int(run.X_test.isna().any(axis=1).sum())
    assert result["n_test"] == len(run.X_test)
    if mode == "mnar":
        assert result["n_test_with_missing_record"] == gaps > 0
    else:
        assert gaps == 0 < result["n_test_with_missing_record"]
    assert (run.settings.outputs_dir / "figures" / "missing.png").stat().st_size > 0
    report = (run.settings.outputs_dir / "report.md").read_text()
    assert "## When data is missing" in report
    assert ("### Do missing records treat groups alike?" in report) == bool(result.get("equity"))


def test_gaps_are_explained_not_invented(run):
    """Students with a gap: SHAP still adds up, LIME is not stored, counterfactuals skip it."""
    gap = run.X_test.isna().any(axis=1)
    if not gap.any():
        pytest.skip("no missing records in this run")
    ids = list(run.X_test.index[gap][:5])
    for name, model in run.models.items():
        store = load_shap_store(shap_store_path(run.settings.explanations_dir, name))
        values = store.loc[ids, FEATURE_COLUMNS].to_numpy()
        np.testing.assert_allclose(
            store.loc[ids, "base_value"].to_numpy() + values.sum(axis=1),
            model.decision_function(run.X_test.loc[ids]),
            atol=1e-5,
        )
        lime = load_lime_store(lime_store_path(run.settings.explanations_dir, name))
        if lime is not None:
            assert not set(lime.index) & set(run.X_test.index[gap]), name
    cf = generate_counterfactual(next(iter(run.models.values())), run.X_test.loc[ids[0]].copy())
    assert not set(cf["edits"]) & set(run.X_test.columns[run.X_test.loc[ids[0]].isna()])


def test_conformal_sets_are_tested_and_reported(run):
    """Each model's sets come from its out-of-fold predictions and are scored on the test set."""
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    report = (run.settings.outputs_dir / "report.md").read_text()
    alpha = metrics["evaluation"]["conformal_alpha"]
    y = run.y_test.to_numpy()
    for name, model in run.models.items():
        c = metrics[name]["conformal"]
        rule = conformal_rule(model, alpha)
        assert c["rule"]["alpha"] == alpha and c["rule"]["band"] == pytest.approx(
            list(rule.band) if rule.band else None
        )
        expected = set_metrics(y, model.predict_proba(run.X_test)[:, 1], rule)
        for key, value in expected.items():
            assert c["metrics"][key] == pytest.approx(value, abs=1e-9, nan_ok=True), (name, key)
            lo, hi = c["confidence_intervals"][key]
            assert lo <= hi
        assert [r["alpha"] for r in c["by_alpha"]] == run.settings.conformal_alphas_report
        p_all = model.predict_proba(run.X_test)[:, 1]
        at_risk, on_track = rule.contains(p_all)
        single = at_risk != on_track
        flagged = p_all < decision_threshold(model)
        if c["threshold_in_band"]:  # then a decided set never contradicts the flag
            np.testing.assert_array_equal(at_risk[single], flagged[single])
        if run.full:
            # 600 test students: each outcome within sampling error of the level
            assert c["metrics"]["coverage_at_risk"] > 1 - alpha - 0.07, name
            assert c["metrics"]["coverage_on_track"] > 1 - alpha - 0.05, name
        # the API gives each student the same set
        sid = run.X_test.index[0]
        p = float(model.predict_proba(run.X_test.loc[[sid]])[:, 1][0])
        api = run.svc.prediction(name, run.X_test.loc[[sid]])["conformal"]
        assert api == rule.for_student(p)
    assert "## When to refer to a human" in report


def test_glass_boxes_are_published_and_compared(run):
    """Every glass box is described, drawn and pitted against the best black box."""
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    index = json.loads((run.settings.explanations_dir / "index.json").read_text())
    report = (run.settings.outputs_dir / "report.md").read_text()
    additive = [n for n, m in run.models.items() if is_additive(m.base_.named_steps["clf"])]
    for name in additive:
        assert name in GLASS_BOX_MODELS
        assert metrics[name]["glass_box"]["kind"]
        plot = run.settings.outputs_dir / index[name]["shape_functions_plot"]
        assert plot.exists() and plot.stat().st_size > 0

    glass = [n for n in run.models if n in GLASS_BOX_MODELS]
    black = [n for n in run.models if n not in GLASS_BOX_MODELS]
    if not (glass and black):
        assert "glass_vs_black" not in metrics
        return
    hh = metrics["glass_vs_black"]

    def oof(n):
        m = run.models[n]
        return roc_auc(m.oof_y_, m.oof_p_mastery_)

    # each side's champion is picked on training data, then tested once on the test set
    assert hh["glass_box"] == max(glass, key=oof)
    assert hh["black_box"] == max(black, key=oof)
    p = {
        n: run.models[n].predict_proba(run.X_test)[:, 1] for n in (hh["glass_box"], hh["black_box"])
    }
    y = run.y_test.to_numpy()
    assert hh["difference"] == pytest.approx(
        roc_auc(y, p[hh["glass_box"]]) - roc_auc(y, p[hh["black_box"]]), abs=1e-9
    )
    assert hh["difference_lower"] <= hh["difference"] <= hh["difference_upper"]
    assert "## Glass box or black box?" in report

    if "scorecard" in run.models:
        card = metrics["scorecard"]["glass_box"]
        assert "### scorecard: the points scorecard" in report
        model = run.models["scorecard"]
        # points are added up on what the classifier sees: gaps filled, flags appended
        seen = np.asarray(model.base_.named_steps["preprocess"].transform(run.X_test), dtype=float)
        total = model.base_.named_steps["clf"].total_points(seen)
        flagged = model.predict(run.X_test) == 0
        np.testing.assert_array_equal(flagged, total >= card["flag_at_points"])


def test_the_leaderboard_covers_every_dataset(run):
    """benchmarks.json: complete, with an interval on every number, and served as it is."""
    stored = json.loads((run.settings.metrics_dir / "benchmarks.json").read_text())
    boards = run.svc.leaderboard()
    evaluated = {k: d for k, d in stored["datasets"].items() if d["status"] == "evaluated"}
    if not run.full:
        assert set(evaluated) == {"oulad", "uci_student"}
    assert len(boards) == 1 + sum(len(d["points"]) for d in evaluated.values())
    for board in boards:
        assert {r["model"] for r in board["rows"]} == set(run.models)
        aucs = [r["metrics"]["roc_auc"] for r in board["rows"]]
        assert aucs == sorted(aucs, reverse=True)
        for row in board["rows"]:
            for metric in ("roc_auc", "at_risk_recall", "at_risk_precision", "ece"):
                low, high = row["confidence_intervals"][metric]
                assert 0 <= low <= high <= 1, (board["dataset"], row["model"], metric)
        test = board["glass_vs_black"]
        assert test["glass_box"] in GLASS_BOX_MODELS and test["black_box"] not in GLASS_BOX_MODELS
        assert test["difference_lower"] <= test["difference"] <= test["difference_upper"]
    # The simulated course is the pipeline's own result, not a second run
    metrics = json.loads((run.settings.metrics_dir / "metrics.json").read_text())
    for row in boards[0]["rows"]:
        assert row["metrics"]["roc_auc"] == metrics[row["model"]]["metrics"]["roc_auc"]
    if len(boards) > 1:
        assert (run.settings.outputs_dir / "figures" / "leaderboard.png").exists()
    if not run.full:
        return
    # Quality bars, on real students: better than chance everywhere, and more is known later
    for d in evaluated.values():
        for point in d["points"]:
            for name, r in point["models"].items():
                assert r["confidence_intervals"]["roc_auc"][0] > 0.5, (d["title"], name)
        for name in run.models:
            first, last = (d["points"][i]["models"][name]["metrics"]["roc_auc"] for i in (0, -1))
            assert last > first, (d["title"], name)


def test_explanations_and_advice_are_scored_against_the_truth(run):
    """
    explanation_quality.json covers every model. (The small run's records have gaps, so
    there it is absent, and the report says nothing; ``tests/test_quality.py`` has its own.)
    """
    quality = run.svc.explanation_quality()
    report = (run.settings.outputs_dir / "report.md").read_text()
    assert ("## Are the explanations right?" in report) == bool(quality)
    if not run.full:
        assert not quality
        return
    if not quality:
        pytest.skip("no quality results in this run (switched off, or no known truth)")
    models = quality["models"]
    assert set(models) == set(run.models)
    assert (run.settings.outputs_dir / "figures" / "explanation_quality.png").exists()
    # The test students' SHAP values are the stored ones, so the scores can be recomputed
    truth, _ = true_effects(run.X_test, next(iter(run.models.values())).background_)
    for name, m in models.items():
        store = load_shap_store(shap_store_path(run.settings.explanations_dir, name))
        phi = store.loc[run.X_test.index, FEATURE_COLUMNS].to_numpy(float)
        tau = float(np.nanmean(rank_agreement(phi, truth)))
        local = m["explanations"]["local"]["metrics"]
        assert local["rank_correlation"] == pytest.approx(tau, abs=1e-3), name
        # Quality bars: every model beats chance, on its reasons and on its advice
        for version, c in m["courses"].items():
            assert c["rank_correlation"]["interval"][0] > 0.2, (name, version)
            assert c["right_direction"]["mean"] > 0.85, (name, version)
            assert c["true_gain"]["mean"] > c["random_gain"]["mean"], (name, version)
    best = quality["glass_vs_black"]["hand_set"]
    assert best["glass_box"] in GLASS_BOX_MODELS and best["black_box"] not in GLASS_BOX_MODELS
    # The best glass box ranks the reasons as the truth does better than one list would
    c = models[best["glass_box"]]["courses"]["hand_set"]
    assert c["rank_correlation"]["interval"][0] > c["same_for_everyone"]["mean"]


def test_the_explanations_are_checked_on_every_dataset(run):
    """explanation_checks.json covers every model, on the main data and the real students."""
    checks = run.svc.explanation_checks()
    if not checks:
        pytest.skip("no explanation checks in this run")
    report = (run.settings.outputs_dir / "report.md").read_text()
    assert "## Do the explanations hold up?" in report
    assert (run.settings.outputs_dir / "figures" / "explanation_checks.png").exists()
    listed = run.svc.benchmarks().get("datasets", {})  # also those that nobody has fetched
    benchmarked = {k for k, d in listed.items() if d["status"] == "evaluated"}
    assert set(checks["datasets"]) == benchmarked | {"synthetic"}
    for data in checks["datasets"].values():
        assert f"### {data['title']}, {data['point'].lower()}" in report
        assert set(data["models"]) == set(run.models)
        for name, m in data["models"].items():
            faithful, stable = m["faithfulness"]["metrics"], m["stability"]["metrics"]
            # SHAP describes its model better than one list for everyone does
            assert faithful["deletion"] > faithful["deletion_one_list"], (data["title"], name)
            assert faithful["sensitivity_n"] > 0.5, (data["title"], name)
            assert -1 <= stable["rank_agreement"] <= 1 and 0 <= stable["same_main_reason"] <= 1
            if run.full:  # too few students and refits otherwise
                assert stable["rank_agreement"] > 0.2, (data["title"], name)
                assert stable["same_main_reason"] > 2 / data["n_reasons"], (data["title"], name)
    if run.full:
        # On simulated courses the checks go together with being right, better than by chance
        worth = checks["validity"]["checks"]
        for check in ("deletion", "sensitivity_n", "rank_agreement", "top_k_jaccard"):
            assert worth[check]["interval"][0] > 0, check


def test_every_explanation_has_a_range_that_keeps_its_promise(run):
    """explanation_confidence.json and the stores cover every model and test student."""
    from xai_ed.confidence import confidence_store_path, load_confidence_store

    result = run.svc.explanation_confidence()
    names = run.svc.model_names
    assert set(result["models"]) == set(names)
    ids = set(run.svc.require_data().X_test.index)
    for name in names:
        store = load_confidence_store(confidence_store_path(run.svc.paths.explanations_dir, name))
        assert store is not None and set(store.index) == ids
        sid = store.index[0]
        assert run.svc.student_confidence(name, sid, run.svc.require_data().X_test.loc[[sid]])
    for name, m in result["validity"]["models"].items():
        held = m["holds_average"]["mean"]
        assert 0 <= held <= 1
        if run.full:
            assert held > 0.8, f"{name}: the ranges are too narrow"
            assert m["wrong_if_firm"]["mean"] < 0.15
    if run.full:
        report = (run.settings.outputs_dir / "report.md").read_text()
        assert "How sure is each explanation?" in report


def test_other_explanations_cover_every_model(run):
    """explanation_methods.json: rules hold for new students, and small trees come close."""
    result = run.svc.explanation_methods()
    assert set(result["models"]) == set(run.svc.model_names)
    assert (run.settings.outputs_dir / "figures" / "effect_curves.png").exists()
    for name, m in result["models"].items():
        assert set(m["curves"]) == set(FEATURE_COLUMNS)
        assert sum(m["groups"].values()) == pytest.approx(1)
        if run.full:
            assert m["rules"]["precision_test"] > 0.93, name
            fit = m["tree"]["fidelity"][str(m["tree"]["leaves"])]
            assert fit["same_decision"] > fit["same_decision_baseline"] + 0.1, name
            assert m["curve_error"]["prereq_mastery"] < 1.0
            assert result["similar"][name]["metrics"]["true_gain"] > 0.05


def test_equity_says_who_is_harmed_and_what_helps(run):
    """equity.json: two harms for every model, and remedies that were really compared."""
    result = run.svc.equity()
    if not result:
        pytest.skip("no equity results in this run")
    assert set(result["models"]) == set(run.svc.model_names)
    for m in result["models"].values():
        for axis in m["axes"].values():
            for g in axis["groups"].values():
                for harm in ("missed_support", "stigma"):
                    assert g[harm] is None or 0 <= g[harm] <= 1
            for found in axis["gaps"].values():
                assert found is None or 0 <= found["p_value"] <= 1
        for groups in m["sets"].values():  # is "I cannot tell" as reliable for every group?
            for rates in groups.values():
                assert all(r is None or 0 <= r <= 1 for r in rates.values())
    courses = result["mitigation"]["courses"]
    if courses is None:
        pytest.skip("not simulated: no fresh courses to compare remedies on")
    for points in courses.values():
        assert points[0]["method"] == "none"
        assert len({p["method"] for p in points}) >= 3
        assert any(p["on_front"] for p in points)
    if run.full:
        # The simplest remedy narrows the gap at little cost, and the front says so
        lr = {(p["method"], p["strength"]): p for p in courses["logreg"]}
        before, after = lr["none", 0.0], lr["thresholds", 0.5]
        assert after["gap_ses_index"]["mean"] < before["gap_ses_index"]["mean"]
        assert after["mean_harm"]["mean"] < before["mean_harm"]["mean"] + 0.02


def test_advice_works_for_the_model_it_is_for(run):
    """Every stored plan moves its student over the threshold, knock-on effects included."""
    from xai_ed.recourse import MAX_CHANGES, STUDENT_ACTIONS, CausalModel

    data = run.svc.require_data()
    if not run.svc.advice():
        pytest.skip("no advice in this run")
    causal = CausalModel(data.X_train)
    for name in run.svc.model_names:
        model, plans = run.svc.model(name).pipeline, run.svc.all_advice(name)
        flagged = data.X_test.index[model.predict_proba(data.X_test)[:, 1] < model.threshold_]
        assert set(plans) == set(map(str, flagged))
        for sid, a in list(plans.items())[:40]:
            x = data.X_test.loc[[sid]].astype(float)
            # Cheapest first among the plausible ones; one that is not may cost less and come later
            efforts = [o["effort"] for o in a["options"] if o["plausible"]]
            assert efforts == sorted(efforts), (name, sid)
            for o in a["options"]:
                assert 1 <= len(o["changes"]) <= MAX_CHANGES
                assert set(o["changes"]) <= set(STUDENT_ACTIONS)
                to = x.assign(**{f: c["to"] for f, c in o["changes"].items()})
                after = causal.follow(x.to_numpy(), to.to_numpy())
                p = model.predict_proba(pd.DataFrame(after, columns=x.columns))[0, 1]
                assert p >= model.threshold_ - 1e-9, (name, sid)


def test_the_burden_shrinks_when_the_institution_helps(run):
    result = run.svc.advice()
    if not result or not result["models"]:
        pytest.skip("no simulated courses in this run")
    for name, m in result["models"].items():
        for group in m["burden"]["alone"]["groups"]:
            alone = m["burden"]["alone"]["groups"][group]["burden"]["mean"]
            assert m["burden"]["supported"]["groups"][group]["burden"]["mean"] <= alone + 1
        if run.full:
            assert m["burden"]["gap_removed"]["ses"]["mean"] > 0, name
            assert m["methods"]["robust"]["found"]["mean"] > 0.8, name


def test_privacy_results_are_in_range(run):
    result = run.svc.privacy()
    if not result:
        pytest.skip("no privacy results in this run")
    assert set(result["membership"]) == set(run.svc.model_names)
    for m in result["membership"].values():
        assert m["interval"][0] <= m["roc_auc"] <= m["interval"][1]
    assert result["export"]["smallest_group"] >= result["export"]["k"]
