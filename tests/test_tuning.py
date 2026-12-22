"""Repeated and nested cross-validation, tuning, and the audit set nothing else may read."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from scipy.stats import ttest_1samp
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from tests.conftest import AVAILABLE_MODELS
from xai_ed import pipeline, tuning
from xai_ed.cli import build_parser, settings_from_args
from xai_ed.config import ALL_MODELS, FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.data_loader import load_audit_frame, load_split, load_split_frames
from xai_ed.evaluate import cross_validate_model
from xai_ed.inference import corrected_resampled_test
from xai_ed.service import XaiService
from xai_ed.settings import Settings
from xai_ed.train_model import build_calibrated_model, build_model


@pytest.fixture(scope="module")
def students():
    return generate_student_dataset(n=240, seed=11).set_index("student_id", drop=False)


@pytest.fixture(scope="module")
def Xy(students):
    return students[FEATURE_COLUMNS], students[TARGET_COLUMN].to_numpy(int)


@pytest.fixture
def small():
    return Settings(
        models=["logreg", "scorecard"],
        nested_folds=3,
        nested_repeats=2,
        inner_folds=2,
        tuning_trials=3,
        workers=1,
    )


# ── The corrected test ────────────────────────────────────────────────────────


def test_corrected_test_is_the_t_test_without_overlap():
    v = [0.02, 0.01, 0.03, -0.01, 0.02]
    r = corrected_resampled_test(v, test_train_ratio=0.0)
    assert r["p_value"] == pytest.approx(ttest_1samp(v, 0).pvalue)
    ci = ttest_1samp(v, 0).confidence_interval(0.95)
    assert (r["lower"], r["upper"]) == pytest.approx((ci.low, ci.high))


def test_corrected_test_widens_for_shared_training_students():
    v = [0.02, 0.01, 0.03, -0.01, 0.02]
    plain, corrected = (corrected_resampled_test(v, ratio) for ratio in (0.0, 0.25))
    # 1/5 + 1/4 instead of 1/5: the interval is 1.5 times as wide
    assert corrected["upper"] - corrected["mean"] == pytest.approx(
        1.5 * (plain["upper"] - plain["mean"])
    )
    assert corrected["p_value"] > plain["p_value"]


def test_corrected_test_edge_cases():
    assert corrected_resampled_test([0.0, 0.0], 0.25)["p_value"] == 1.0
    assert corrected_resampled_test([0.1, 0.1], 0.25)["p_value"] == 0.0
    with pytest.raises(ValueError, match="two folds"):
        corrected_resampled_test([0.1], 0.25)


# ── Repeated cross-validation ─────────────────────────────────────────────────


def test_repeated_cv_adds_folds_and_keeps_the_first_repeat(Xy):
    X, y = Xy

    def model():
        return build_calibrated_model("logreg")

    once = cross_validate_model(model, X, y, n_splits=3, seed=4)["roc_auc"]
    thrice = cross_validate_model(model, X, y, n_splits=3, seed=4, n_repeats=3)["roc_auc"]
    assert len(once["folds"]) == 3 and len(thrice["folds"]) == 9
    assert thrice["folds"][:3] == once["folds"]
    assert thrice["ci"][0] < thrice["mean"] < thrice["ci"][1]


def test_repeated_cv_first_repeat_is_plain_stratified_kfold(Xy):
    X, y = Xy
    plain = StratifiedKFold(3, shuffle=True, random_state=4).split(X, y)
    repeated = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=4).split(X, y)
    for (_, a), (_, b) in zip(plain, repeated, strict=False):
        assert np.array_equal(a, b)


def test_cv_does_not_depend_on_the_number_of_workers(Xy):
    X, y = Xy
    runs = [
        cross_validate_model(
            lambda: build_calibrated_model("scorecard"), X, y, n_splits=3, workers=w
        )
        for w in (1, 2)
    ]
    assert runs[0] == runs[1]


# ── Search spaces and hyperparameters ─────────────────────────────────────────


@pytest.mark.parametrize("name", ALL_MODELS)
def test_every_search_space_holds_valid_hyperparameters(name):
    cfg = Settings()
    space = tuning.SEARCH_SPACES[name]
    assert set(space) | set(tuning.FIXED.get(name, {})) <= set(cfg.hyperparameters.for_model(name))
    for end in ("low", "high"):
        params = {k: s["choices"][0] if "choices" in s else s[end] for k, s in space.items()}
        merged = {**cfg.hyperparameters.for_model(name), **params}
        changed = tuning.with_params(cfg, name, merged)
        assert changed.hyperparameters.for_model(name) == merged
    assert cfg.hyperparameters == Settings().hyperparameters, "the settings passed in are kept"


@pytest.mark.parametrize("name", AVAILABLE_MODELS)
def test_new_hyperparameters_default_to_the_library_values(name):
    """Exposing a hyperparameter must not change the models the pipeline trains."""
    old = {
        "logreg": ("C",),  # not passed on at its default, whatever the library calls it
        "rf": ("max_features",),
        "xgb": (),  # XGBoost reports None for a default; its documentation says 1 and 1
        "lgbm": ("num_leaves", "min_child_samples", "reg_lambda", "subsample_freq"),
        "ebm": ("learning_rate", "max_leaves", "min_samples_leaf"),
    }.get(name, ())
    clf = build_model(name).named_steps["clf"]
    for key in old:
        assert clf.get_params()[key] == type(clf)().get_params()[key], key


def test_logreg_penalty_reaches_the_classifier(Xy, recwarn):
    X, y = Xy
    norms = {}
    for C in (0.01, 1.0, 100.0):
        params = {**Settings().hyperparameters.for_model("logreg"), "C": C}
        clf = build_model("logreg", params=params).fit(X, y).named_steps["clf"]
        norms[C] = np.linalg.norm(clf.coef_)
    assert norms[0.01] < norms[1.0] < norms[100.0]
    assert not [w for w in recwarn if "deprecated" in str(w.message)]


def test_single_threaded_changes_threads_only():
    cfg = Settings()
    one = tuning.single_threaded(cfg)
    for name in ALL_MODELS:
        before, after = cfg.hyperparameters.for_model(name), one.hyperparameters.for_model(name)
        assert after.pop("n_jobs", 1) == 1
        before.pop("n_jobs", None)
        assert before == after


# ── The search ────────────────────────────────────────────────────────────────


def test_tune_is_deterministic_and_never_below_the_default(Xy, small):
    X, y = Xy
    first = tuning.tune("scorecard", X, y, small, seed=3)
    assert first == tuning.tune("scorecard", X, y, small, seed=3)
    assert first["inner_score"] >= first["default_inner_score"]
    for key, spec in tuning.SEARCH_SPACES["scorecard"].items():
        assert spec["low"] <= first["params"][key] <= spec["high"]


@pytest.mark.parametrize("trial_score, improved", [(0.4, False), (0.6, False), (0.8, True)])
def test_hand_set_hyperparameters_win_ties(Xy, small, monkeypatch, trial_score, improved):
    X, y = Xy
    default = small.hyperparameters.for_model("lgbm")
    monkeypatch.setattr(
        tuning, "inner_score", lambda name, p, *a: 0.6 if p == default else trial_score
    )
    r = tuning.tune("lgbm", X, y, small, seed=0)
    assert r["improved"] is improved
    if improved:
        assert r["params"]["subsample_freq"] == 1, "or LightGBM would ignore subsample"
        assert r["inner_score"] == trial_score
    else:
        assert r["params"] == default and r["inner_score"] == 0.6


# ── Nested cross-validation ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def nested(students):
    cfg = Settings(nested_folds=3, nested_repeats=2, inner_folds=2, tuning_trials=3, workers=1)
    return cfg, tuning.run_nested_cv(cfg, students, ["logreg", "scorecard"])


def test_nested_cv_adds_up(nested):
    cfg, out = nested
    assert set(out["models"]) == {"logreg", "scorecard"}
    for m in out["models"].values():
        assert len(m["gain"]["folds"]) == len(m["chosen"]) == 6
        assert m["gain"]["mean"] == pytest.approx(
            m["tuned"]["roc_auc"]["mean"] - m["default"]["roc_auc"]["mean"]
        )
        assert m["gain"]["lower"] <= m["gain"]["mean"] <= m["gain"]["upper"]
        assert m["gain"]["p_value"] <= m["gain"]["p_holm"] <= 1
        assert all(p >= 0 for p in m["promised_gain"]["folds"]), "a search never promises a loss"
        unchanged = [
            g
            for g, p in zip(m["gain"]["folds"], m["promised_gain"]["folds"], strict=True)
            if p == 0
        ]
        assert all(g == 0 for g in unchanged), "nothing found, nothing changed"
        assert set(m["search_on_all"]["params"]) == set(m["chosen"][0])
    assert sum(out["pick_best"]["picked"].values()) == 6
    assert out["truth"]["roc_auc"]["mean"] > 0.6
    assert cfg.hyperparameters == Settings().hyperparameters


def test_nested_cv_does_not_depend_on_the_number_of_workers(nested, students):
    cfg, out = nested
    again = tuning.run_nested_cv(
        cfg.model_copy(update={"workers": 2}), students, ["logreg", "scorecard"]
    )
    assert again == out


def test_the_search_never_sees_the_held_out_part(students, small, monkeypatch):
    """Every search gets an outer training part; the part it is scored on is disjoint."""
    searched, scored = [], []
    real_tune, real_metrics = tuning.tune, tuning.binary_metrics
    real_proba = tuning.mastery_proba

    def spy_tune(name, X, y, cfg, seed):
        searched.append(set(X.index))
        return real_tune(name, X, y, cfg, seed)

    def spy_proba(model, X):
        scored.append(set(X.index))
        return real_proba(model, X)

    monkeypatch.setattr(tuning, "tune", spy_tune)
    monkeypatch.setattr(tuning, "mastery_proba", spy_proba)
    monkeypatch.setattr(tuning, "binary_metrics", real_metrics)
    cfg = small.model_copy(update={"nested_repeats": 1})
    tuning.run_nested_cv(cfg, students, ["logreg"])
    everyone = set(students.index)
    outer = [s for s in searched if s != everyone]
    assert len(outer) == 3 and searched.count(everyone) == 1  # the search on all, never scored
    assert scored and all(any(not (held & s) for s in outer) for held in scored)
    for held in scored:
        assert everyone - held in outer, "scored exactly on what its search did not see"


def test_nested_models_setting_limits_the_models(students, small):
    cfg = small.model_copy(update={"nested_models": ["logreg"], "nested_repeats": 1})
    assert list(tuning.run_nested_cv(cfg, students, ["logreg", "scorecard"])["models"]) == [
        "logreg"
    ]


# ── The stage, the report and the CLI ─────────────────────────────────────────


def test_nested_stage_artifacts(pipeline_run):
    cfg = pipeline_run.settings
    saved = json.loads((cfg.metrics_dir / "nested_cv.json").read_text())
    assert set(saved["models"]) == set(cfg.nested_models)
    assert saved["n_train"] == len(load_split(cfg.splits_path).train_ids)
    assert XaiService(cfg).nested_cv() == saved
    assert (cfg.outputs_dir / "figures" / "nested_cv.png").stat().st_size > 0
    report = (cfg.outputs_dir / "report.md").read_text()
    assert "## Is tuning worth it?" in report and "2-fold)" in report
    assert pipeline._report_nested({}) == []


@pytest.mark.parametrize("why", ["switched off", "no optuna"])
def test_a_skipped_nested_stage_removes_the_old_result(pipeline_run, tmp_path, monkeypatch, why):
    cfg = pipeline_run.settings.model_copy(update={"outputs_dir": tmp_path})
    (cfg.metrics_dir).mkdir(parents=True)
    old = cfg.metrics_dir / "nested_cv.json"
    old.write_text("{}")
    if why == "switched off":
        cfg = cfg.model_copy(update={"run_nested": False})
    else:
        monkeypatch.setattr(pipeline, "optuna_available", lambda: False)
    assert pipeline.stage_nested(cfg) is None
    assert not old.exists()


def test_cli_options():
    parse = build_parser().parse_args
    cfg = settings_from_args(parse(["nested", "--trials", "7", "--workers", "2"]))
    assert (cfg.tuning_trials, cfg.workers, cfg.run_nested) == (7, 2, True)
    assert settings_from_args(parse(["run", "--skip-nested"])).run_nested is False


def test_settings_reject_impossible_values():
    with pytest.raises(ValueError, match="workers"):
        Settings(workers=0)
    with pytest.raises(ValueError, match="for training"):
        Settings(test_size=0.5, audit_size=0.4)


# ── The audit set ─────────────────────────────────────────────────────────────


def test_only_the_fairness_report_reads_the_audit_students(pipeline_run, tmp_path):
    """
    Scramble everything recorded about the audit students: no metric, interval, test or
    cross-validation score may move. The fairness report must.
    """
    # two cheap models and one CV of each: what may be read does not depend on the model
    cfg = pipeline_run.settings.model_copy(
        update={"models": ["logreg", "scorecard"], "run_cv": True, "cv_folds": 3, "cv_repeats": 1}
    )
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    shutil.copytree(cfg.outputs_dir, outputs)
    shutil.copytree(cfg.data_dir, data)
    moved = cfg.model_copy(update={"outputs_dir": outputs, "data_dir": data})
    kept = cfg.model_copy(update={"outputs_dir": tmp_path / "kept"})
    shutil.copytree(cfg.outputs_dir, kept.outputs_dir)

    import pandas as pd

    df = pd.read_csv(moved.dataset_path, dtype={"student_id": str})
    audit = df["student_id"].isin(load_split(moved.splits_path).audit_ids).to_numpy()
    assert audit.sum() == round(cfg.audit_size * len(df))
    df.loc[audit, FEATURE_COLUMNS] = df.loc[audit, FEATURE_COLUMNS].to_numpy()[::-1]
    df.loc[audit, TARGET_COLUMN] = 1 - df.loc[audit, TARGET_COLUMN]
    df.to_csv(moved.dataset_path, index=False)

    with pytest.warns(UserWarning, match="changed"):
        after = pipeline.stage_evaluate(moved)
        nested = pipeline.stage_nested(moved)
        fairness = pipeline.stage_fairness(moved)
    before = pipeline.stage_evaluate(kept)
    assert after["split"].pop("data_sha256") != before["split"].pop("data_sha256")
    assert after == before
    # compared as saved: both went through the same rounding
    assert nested is not None
    stored = [json.loads((c.metrics_dir / "nested_cv.json").read_text()) for c in (moved, cfg)]
    assert stored[0] == stored[1]
    assert fairness["evaluated_on"] == {"set": "audit", "n": int(audit.sum())}
    old = json.loads((cfg.metrics_dir / "fairness.json").read_text())
    assert all(fairness["models"][n] != old["models"][n] for n in cfg.models)


def test_training_never_gets_an_audit_student(pipeline_run):
    cfg = pipeline_run.settings
    train_df, test_df = load_split_frames(cfg.dataset_path, cfg.splits_path)
    audit_df = load_audit_frame(cfg.dataset_path, cfg.splits_path)
    assert audit_df is not None
    ids = [set(f.index) for f in (train_df, test_df, audit_df)]
    assert sum(map(len, ids)) == len(set.union(*ids)) == cfg.n_students
    # the models' own out-of-fold labels are the training students' and nobody else's
    for trained in XaiService(cfg).models().values():
        assert len(trained.pipeline.oof_y_) == len(train_df)
        assert np.array_equal(trained.pipeline.oof_y_, train_df[TARGET_COLUMN].to_numpy())


def test_without_an_audit_set_fairness_uses_the_test_set(tmp_path):
    cfg = Settings(
        data_dir=tmp_path / "d",
        outputs_dir=tmp_path / "o",
        n_students=200,
        models=["logreg"],
        audit_size=0,
    )
    pipeline.stage_data(cfg)
    models = pipeline.stage_train(cfg)
    assert load_audit_frame(cfg.dataset_path, cfg.splits_path) is None
    report = pipeline.stage_fairness(cfg, models)
    assert report["evaluated_on"] == {"set": "test", "n": 40}
    data = XaiService(cfg).require_data()
    assert data.fairness_set == "test" and data.fairness_df is data.test_df
