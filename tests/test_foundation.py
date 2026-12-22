"""
test_foundation.py — Settings, logging, manifests, the service layer, the CLI and the
staged pipeline (Phase 1).
"""

import json
import logging
import shutil

import pandas as pd
import pytest

from xai_ed import cli
from xai_ed.config import ALL_MODELS, FEATURE_COLUMNS, Paths
from xai_ed.logs import JsonFormatter, TextFormatter, configure_logging
from xai_ed.manifest import (
    ManifestMismatchError,
    git_state,
    library_versions,
    manifest_path,
    read_manifest,
    verify_model_file,
)
from xai_ed.pipeline import run_pipeline, stage_evaluate, stage_fairness, stage_report
from xai_ed.service import DataNotLoadedError, ModelNotFoundError, XaiService
from xai_ed.settings import FairnessTolerances, Hyperparameters, Settings
from xai_ed.train_model import build_model

# ── Settings ──────────────────────────────────────────────────────────────────


def test_settings_defaults():
    s = Settings()
    assert s.models == ALL_MODELS
    assert s.target_at_risk_recall == 0.80
    assert s.fairness == FairnessTolerances()
    assert s.dataset_path == s.data_dir / "student_data.csv"
    assert s.models_dir == s.outputs_dir / "models"


def test_settings_read_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setenv("XAI_ED_MODELS", '["logreg"]')
    monkeypatch.setenv("XAI_ED_TARGET_AT_RISK_RECALL", "0.9")
    monkeypatch.setenv("XAI_ED_FAIRNESS__DISPARATE_IMPACT_MIN", "0.7")
    monkeypatch.setenv("XAI_ED_HYPERPARAMETERS__RF__N_ESTIMATORS", "17")
    s = Settings()
    assert s.outputs_dir == tmp_path.resolve()
    assert s.models == ["logreg"]
    assert s.target_at_risk_recall == 0.9
    assert s.fairness.disparate_impact_min == 0.7
    assert s.hyperparameters.rf.n_estimators == 17
    assert Paths().outputs_dir == tmp_path.resolve()


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        Settings(models=["svm"])
    with pytest.raises(ValueError):
        Settings(test_size=1.5)
    with pytest.raises(ValueError):
        Settings(fairness={"disparate_impact_min": 2})


def test_hyperparameters_reach_the_classifier():
    params = Hyperparameters(rf={"n_estimators": 11, "min_samples_leaf": 3}).for_model("rf")
    clf = build_model("rf", params=params, random_state=5).named_steps["clf"]
    assert (clf.n_estimators, clf.min_samples_leaf, clf.random_state) == (11, 3, 5)
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_model("svm")


# ── Logging ───────────────────────────────────────────────────────────────────


def _record(**extra):
    record = logging.LogRecord("xai_ed.test", logging.INFO, __file__, 1, "model_trained", (), None)
    record.__dict__.update(extra)
    return record


def test_text_formatter_appends_fields():
    line = TextFormatter().format(_record(model="rf", threshold=0.8123456))
    assert line.startswith("INFO")
    assert "model_trained" in line and "model=rf" in line and "threshold=0.8123" in line


def test_json_formatter_emits_one_object():
    payload = json.loads(JsonFormatter().format(_record(model="rf", n=3)))
    assert payload["event"] == "model_trained"
    assert payload["level"] == "info"
    assert payload["model"] == "rf" and payload["n"] == 3


def test_configure_logging_is_idempotent():
    configure_logging("DEBUG", "json")
    configure_logging("WARNING", "text")
    root = logging.getLogger("xai_ed")
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, TextFormatter)
    assert root.level == logging.WARNING


# ── Manifests ─────────────────────────────────────────────────────────────────


def test_manifest_records_provenance(pipeline_run):
    model_path = pipeline_run.settings.models_dir / "rf.joblib"
    manifest = read_manifest(model_path)
    assert manifest_path(model_path).name == "rf.manifest.json"
    assert manifest["model"] == "rf"
    assert manifest["config"]["hyperparameters"]["n_estimators"] == 300
    assert set(library_versions()) <= set(manifest["libraries"])
    assert "commit" in manifest["git"] and "dirty" in manifest["git"]
    assert manifest["metrics"]["roc_auc"] > 0.5
    assert verify_model_file(model_path)["model_sha256"] == manifest["model_sha256"]


def test_git_state_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_ED_GIT_COMMIT", raising=False)
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_git_state_falls_back_to_build_arg(tmp_path, monkeypatch):
    # The Docker image has no .git; its build passes the commit in instead.
    monkeypatch.setenv("XAI_ED_GIT_COMMIT", "abc123")
    assert git_state(tmp_path) == {"commit": "abc123", "dirty": None}
    monkeypatch.setenv("XAI_ED_GIT_COMMIT", "")
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_tampered_model_is_refused(pipeline_run, tmp_path):
    """A model file that no longer matches its manifest is never unpickled."""
    outputs = tmp_path / "outputs"
    shutil.copytree(pipeline_run.settings.outputs_dir, outputs)
    model_path = outputs / "models" / "rf.joblib"
    model_path.write_bytes(model_path.read_bytes() + b"tampered")

    with pytest.raises(ManifestMismatchError):
        verify_model_file(model_path)

    svc = XaiService(Settings(data_dir=pipeline_run.settings.data_dir, outputs_dir=outputs))
    assert "rf" not in svc.models()
    assert "rf" in svc.load_errors
    with pytest.raises(ModelNotFoundError, match="could not be loaded"):
        svc.model("rf")
    assert "logreg" in svc.models()


def test_missing_manifest_is_allowed_unless_required(pipeline_run, tmp_path):
    model_path = tmp_path / "logreg.joblib"
    shutil.copy(pipeline_run.settings.models_dir / "logreg.joblib", model_path)
    assert verify_model_file(model_path) is None
    with pytest.raises(ManifestMismatchError, match="no manifest"):
        verify_model_file(model_path, require_manifest=True)


# ── Service ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def service(pipeline_run):
    return XaiService(pipeline_run.settings)


def test_service_loads_models_data_and_reports(service, pipeline_run):
    assert service.model_names == pipeline_run.models
    data = service.require_data()
    assert list(data.X_test.columns) == FEATURE_COLUMNS
    assert data.demo_test is not None and "ses_index" in data.demo_test
    assert set(data.train_df.index).isdisjoint(data.test_df.index)
    assert service.metrics()["split"]["n_test"] == len(data.test_df)
    assert set(service.fairness_report()["models"]) == set(pipeline_run.models)
    assert service.manifest("rf")["model"] == "rf"


def test_service_caches(service):
    assert service.models() is service.models()
    assert service.data() is service.data()
    assert service.shap_explainer("rf") is service.shap_explainer("rf")
    assert service.lime_explainer() is service.lime_explainer()


def test_service_student_lookups(service):
    data = service.require_data()
    sid = data.X_test.index[0]
    row = data.X_test.loc[[sid]]
    values, _base, source = service.student_shap("rf", sid, row)
    assert source == "stored" and len(values) == len(FEATURE_COLUMNS)

    # LIME is stored for students with every value recorded only
    store = service.lime_store("rf")
    complete = data.X_test.notna().all(axis=1)
    assert set(store.index) <= set(data.X_test.index[complete])
    sid = store.index[0]
    stored_p = float(store.loc[sid, "p_mastery"])
    lime = service.student_lime("rf", sid, stored_p)
    assert lime is not None and lime.shape == (len(FEATURE_COLUMNS),)
    assert service.student_lime("rf", sid, stored_p + 0.1) is None, "weights from another model"
    assert service.student_lime("rf", "S99999", stored_p) is None


def test_service_prediction_fields(service):
    row = service.require_data().X_test.iloc[[0]]
    pred = service.prediction("logreg", row)
    assert pred["flagged_at_risk"] == (pred["mastery_probability"] < pred["decision_threshold"])
    assert pred["prediction"] == ("at-risk" if pred["flagged_at_risk"] else "on-track")
    assert pred["at_risk_probability"] == pytest.approx(1 - pred["mastery_probability"], abs=1e-4)


def test_service_without_artifacts(tmp_path):
    svc = XaiService(Settings(data_dir=tmp_path / "data", outputs_dir=tmp_path / "out"))
    assert svc.models() == {}
    assert svc.data() is None
    assert svc.metrics() == {} and svc.fairness_report() == {}
    with pytest.raises(DataNotLoadedError):
        svc.require_data()
    with pytest.raises(ModelNotFoundError, match="not found"):
        svc.model("rf")


# ── Pipeline stages ───────────────────────────────────────────────────────────


def test_metrics_are_reproducible_byte_for_byte(pipeline_run):
    """Re-running the evaluate and fairness stages rewrites identical files."""
    cfg = pipeline_run.settings
    files = [cfg.metrics_dir / "metrics.json", cfg.metrics_dir / "fairness.json"]
    before = [f.read_bytes() for f in files]
    stage_evaluate(cfg)
    stage_fairness(cfg)
    assert [f.read_bytes() for f in files] == before


def test_fairness_stage_uses_configured_tolerances(pipeline_run, tmp_path):
    outputs = tmp_path / "outputs"
    shutil.copytree(pipeline_run.settings.outputs_dir, outputs)
    lenient = pipeline_run.settings.model_copy(
        update={
            "outputs_dir": outputs,
            "fairness": FairnessTolerances(
                disparate_impact_min=0.0,
                equal_opportunity_max_gap=1.0,
                demographic_parity_max_gap=1.0,
            ),
        }
    )
    report = stage_fairness(lenient)
    assert report["tolerances"]["disparate_impact_min"] == 0.0
    flags = [r["fairness_flags"] for g in report["models"].values() for r in g.values()]
    assert all(all(f.values()) for f in flags)
    assert "≥ 0.0" in stage_report(lenient).read_text()


def test_stages_need_their_inputs(tmp_path):
    cfg = Settings(data_dir=tmp_path / "data", outputs_dir=tmp_path / "out", models=["logreg"])
    from xai_ed.pipeline import stage_explain, stage_train

    with pytest.raises(FileNotFoundError, match="data stage"):
        stage_train(cfg)
    with pytest.raises(FileNotFoundError):
        stage_explain(cfg)
    with pytest.raises(FileNotFoundError, match="evaluate stage"):
        stage_report(cfg)


def test_data_stage_sync_keeps_an_up_to_date_file(tmp_path):
    from xai_ed.pipeline import stage_data

    cfg = Settings(data_dir=tmp_path, n_students=80, data_seed=3)
    path = stage_data(cfg)
    mtime = path.stat().st_mtime_ns
    stage_data(cfg, sync=True)
    assert path.stat().st_mtime_ns == mtime, "unchanged dataset was rewritten"
    stage_data(cfg.model_copy(update={"n_students": 90}), sync=True)
    assert len(pd.read_csv(path)) == 90


def test_data_stage_warns_when_the_kept_dataset_is_not_these_settings(
    tmp_path, caplog, monkeypatch
):
    import logging

    from xai_ed.pipeline import stage_data

    # configure_logging (run by the CLI tests) stops xai_ed logs reaching caplog
    monkeypatch.setattr(logging.getLogger("xai_ed"), "propagate", True)
    cfg = Settings(data_dir=tmp_path, n_students=80, data_seed=3)
    stage_data(cfg)
    with caplog.at_level("WARNING", logger="xai_ed"):
        stage_data(cfg)
    assert "data_differs_from_settings" not in caplog.text
    with caplog.at_level("WARNING", logger="xai_ed"):
        stage_data(cfg.model_copy(update={"missing_data": "mnar"}))
    assert "data_differs_from_settings" in caplog.text


def test_run_pipeline_compatibility_wrapper(tmp_path):
    data_dir = tmp_path / "data"
    results = run_pipeline(
        data_path=data_dir / "student_data.csv",
        out_dir=tmp_path / "out",
        models=["logreg"],
        run_lime=False,
        run_cv=False,
        regen_data=True,
        n_students=300,
    )
    assert sum(results["split"][k] for k in ("n_train", "n_test", "n_audit")) == 300
    assert "logreg" in results and "rf" not in results
    assert (tmp_path / "out" / "report.md").exists()
    with pytest.raises(ValueError, match=r"student_data\.csv"):
        run_pipeline(data_path=tmp_path / "x.csv", out_dir=tmp_path / "out")


# ── CLI ───────────────────────────────────────────────────────────────────────


def test_cli_config_prints_effective_settings(capsys, tmp_path):
    assert cli.main(["config", "--outputs-dir", str(tmp_path), "--models", "rf,logreg"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["models"] == ["rf", "logreg"]
    assert printed["outputs_dir"] == str(tmp_path.resolve())

    assert cli.main(["config", "--only", "n_students,data_seed"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"n_students", "data_seed"}


@pytest.mark.parametrize(
    "argv",
    [
        ["--models", "rf,xgb", "--log-level", "WARNING", "config"],  # before the subcommand
        ["config", "--models", "rf,xgb", "--log-level", "WARNING"],  # after it
        ["--models", "lgbm", "--log-level", "DEBUG", "config", "--models", "rf,xgb",
         "--log-level", "WARNING"],  # both: the subcommand's value wins
    ],
)  # fmt: skip
def test_cli_common_options_work_on_either_side_of_the_subcommand(argv):
    cfg = cli.settings_from_args(cli.build_parser().parse_args(argv))
    assert cfg.models == ["rf", "xgb"]
    assert cfg.log_level == "WARNING"


def test_cli_rejects_unknown_models():
    with pytest.raises(SystemExit):
        cli.main(["train", "--models", "svm"])


def test_cli_sets_the_decision_policy_and_bootstrap_size():
    parse = cli.build_parser().parse_args
    assert cli.settings_from_args(parse(["train", "--policy", "cost"])).decision_policy == "cost"
    cfg = cli.settings_from_args(parse(["run", "--policy", "capacity", "--bootstrap", "500"]))
    assert (cfg.decision_policy, cfg.bootstrap_samples) == ("capacity", 500)
    assert (
        cli.settings_from_args(parse(["evaluate", "--bootstrap", "300"])).bootstrap_samples == 300
    )
    with pytest.raises(SystemExit):
        parse(["train", "--policy", "lottery"])


def test_cli_runs_stages_end_to_end(tmp_path, capsys):
    common = [
        "--data-dir",
        str(tmp_path / "d"),
        "--outputs-dir",
        str(tmp_path / "o"),
        "--models",
        "logreg",
        "--log-level",
        "WARNING",
    ]
    assert cli.main(["report", *common]) == 2, "missing inputs exit with status 2"
    assert cli.main(["data", *common, "--n", "200", "--seed", "1"]) == 0
    assert cli.main(["train", *common]) == 0
    assert cli.main(["explain", *common, "--lime-n", "3"]) == 0
    assert cli.main(["evaluate", *common, "--skip-cv"]) == 0
    assert cli.main(["fairness", *common]) == 0
    capsys.readouterr()
    assert cli.main(["report", *common]) == 0
    assert "| logreg |" in capsys.readouterr().out
    assert (tmp_path / "o" / "models" / "logreg.manifest.json").exists()
