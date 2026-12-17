"""
pipeline.py — The XAI-ED pipeline as six stages.

    data → train → explain → evaluate → fairness → report

Each stage reads the artifacts of the previous ones from disk, so it can be re-run
on its own (the Makefile caches stages by their inputs). ``run_pipeline`` runs them
all in order; ``xai-ed <stage>`` runs one from the command line.

Artifacts under ``settings.outputs_dir``:
    splits.json                               train/test student IDs (single source of truth)
    models/{model}.joblib                     calibrated models with their thresholds
    models/{model}.manifest.json              provenance: git, data hash, versions, config
    metrics/metrics.json                      test metrics, CV, calibration, McNemar
    metrics/fairness.json                     group fairness per model and demographic
    explanations/{model}_shap_values.parquet  full SHAP vectors for every test student
    explanations/{model}_lime_values.parquet  LIME weights for a sample of test students
    explanations/{model}_*_summary.png        global plots
    report.md                                 human-readable summary of the run

``metrics.json`` and ``fairness.json`` hold no timestamps or absolute paths, so the
same code, data and settings reproduce them byte for byte.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DEMOGRAPHIC_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, ModelName
from .data_gen import generate_student_dataset
from .data_loader import file_sha256, load_frame, load_split_frames, make_split, save_split
from .evaluate import (
    compare_models_mcnemar,
    cross_validate_model,
    evaluate_binary,
    round_floats,
    save_metrics,
)
from .explain import explain_with_shap
from .fairness import compute_fairness_metrics
from .manifest import build_manifest, update_manifest_metrics, write_manifest
from .service import XaiService
from .settings import Settings
from .train_model import CalibratedModel, TrainedModel, build_calibrated_model, save_model, train

logger = logging.getLogger(__name__)

STAGES = ("data", "train", "explain", "evaluate", "fairness", "report")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _frames(cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_split_frames(cfg.dataset_path, cfg.splits_path)


def _trained_models(cfg: Settings) -> dict[str, TrainedModel]:
    """Models of ``cfg.models`` from disk, verified against their manifests."""
    available = XaiService(cfg).models()
    missing = [m for m in cfg.models if m not in available]
    if missing:
        raise FileNotFoundError(
            f"No trained model for {missing} under {cfg.models_dir}. Run the train stage first."
        )
    return {m: available[m] for m in cfg.models}


def _write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(round_floats(data), indent=2) + "\n", encoding="utf-8")


def _model_config(cfg: Settings, name: str, target_recall: float) -> dict[str, Any]:
    return {
        "hyperparameters": cfg.hyperparameters.for_model(name),
        "random_state": cfg.random_state,
        "calibration_folds": cfg.calibration_folds,
        "target_at_risk_recall": target_recall,
        "background_size": cfg.background_size,
        "split_seed": cfg.split_seed,
        "test_size": cfg.test_size,
    }


def _calibration(model: CalibratedModel) -> dict[str, Any]:
    return {
        "method": f"Platt scaling on {model.cv}-fold out-of-fold scores",
        "score_space": model.score_space_,
        "platt_a": model.platt_a_,
        "platt_b": model.platt_b_,
        "threshold": model.threshold_,
        "out_of_fold": model.oof_summary_,
    }


# ── Stages ────────────────────────────────────────────────────────────────────


def stage_data(cfg: Settings, regen: bool = False, sync: bool = False) -> Path:
    """
    Generate the synthetic dataset from ``cfg.n_students`` and ``cfg.data_seed``.

    By default an existing file is kept. ``regen`` always rewrites it; ``sync``
    rewrites it only if its bytes differ from what the settings generate, so a
    committed dataset that is already up to date is left untouched.
    """
    path = cfg.dataset_path
    if path.exists() and not (regen or sync):
        logger.info("data_exists", extra={"path": str(path)})
        return path
    df = generate_student_dataset(n=cfg.n_students, seed=cfg.data_seed)
    content = df.to_csv(index=False).encode()
    if sync and path.exists() and path.read_bytes() == content:
        logger.info("data_up_to_date", extra={"path": str(path), "n": len(df)})
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    logger.info(
        "data_generated",
        extra={"path": str(path), "n": len(df), "mastery_rate": float(df[TARGET_COLUMN].mean())},
    )
    return path


def stage_train(cfg: Settings) -> dict[str, TrainedModel]:
    """Split by student_id, train and calibrate every model, save models and manifests."""
    if not cfg.dataset_path.exists():
        raise FileNotFoundError(f"No dataset at {cfg.dataset_path}. Run the data stage first.")
    df = load_frame(cfg.dataset_path)
    data_sha = file_sha256(cfg.dataset_path)
    split = make_split(df, test_size=cfg.test_size, seed=cfg.split_seed, data_sha256=data_sha)
    save_split(split, cfg.splits_path)

    train_df = df.loc[split.train_ids]
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].astype(int)
    logger.info(
        "split_saved",
        extra={
            "n_train": len(split.train_ids),
            "n_test": len(split.test_ids),
            "mastery_rate": float(df[TARGET_COLUMN].mean()),
            "path": str(cfg.splits_path),
        },
    )

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    trained_models: dict[str, TrainedModel] = {}
    for name in cfg.models:
        trained = train(name, X_train, y_train, cfg.target_at_risk_recall, settings=cfg)
        model = trained.pipeline
        model_path = cfg.models_dir / f"{name}.joblib"
        save_model(trained, str(model_path))
        write_manifest(
            build_manifest(
                model_name=name,
                model_path=model_path,
                data_sha256=data_sha,
                config=_model_config(cfg, name, cfg.target_at_risk_recall),
                calibration=_calibration(model),
            ),
            model_path,
        )
        trained_models[name] = trained
        logger.info(
            "model_trained",
            extra={
                "model": name,
                "threshold": model.threshold_,
                "oof_at_risk_recall": model.oof_summary_["at_risk_recall"],
            },
        )
    return trained_models


def stage_explain(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, dict[str, Any]]:
    """SHAP for every test student and LIME for a sample, per model."""
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    X_train, X_test = train_df[FEATURE_COLUMNS], test_df[FEATURE_COLUMNS]
    cfg.explanations_dir.mkdir(parents=True, exist_ok=True)

    index: dict[str, dict[str, Any]] = {}
    for name, trained in models.items():
        shap_info = explain_with_shap(
            trained_pipeline=trained.pipeline,
            X_explain=X_test,
            feature_names=FEATURE_COLUMNS,
            out_dir=cfg.explanations_dir,
            model_name=name,
        )
        logger.info(
            "shap_explained",
            extra={"model": name, "n": len(X_test), "explainer": shap_info.get("explainer")},
        )
        lime_info: dict[str, Any] = {}
        if cfg.run_lime and cfg.lime_n > 0:
            from .lime_explain import explain_with_lime

            lime_info = explain_with_lime(
                trained_pipeline=trained.pipeline,
                X_train=X_train.to_numpy(dtype=float),
                X_explain=X_test,
                feature_names=FEATURE_COLUMNS,
                out_dir=cfg.explanations_dir,
                model_name=name,
                max_local=cfg.lime_n,
                num_samples=cfg.lime_num_samples,
                random_state=cfg.random_state,
            )
            lime_info.pop("mean_abs_weights", None)
            logger.info("lime_explained", extra={"model": name, "n": min(cfg.lime_n, len(X_test))})

        # Paths relative to the outputs directory, so the index is portable
        entry = {**shap_info, **lime_info}
        for key, value in entry.items():
            if isinstance(value, str) and value.startswith(str(cfg.outputs_dir)):
                entry[key] = str(Path(value).relative_to(cfg.outputs_dir))
        index[name] = entry

    _write_json(index, cfg.explanations_dir / "index.json")
    return index


def stage_evaluate(cfg: Settings, models: dict[str, TrainedModel] | None = None) -> dict[str, Any]:
    """Test metrics, cross-validation, calibration and McNemar tests → metrics.json."""
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].astype(int)
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].astype(int)

    results: dict[str, Any] = {
        "split": {
            "n_train": len(train_df),
            "n_test": len(test_df),
            "seed": cfg.split_seed,
            "data_sha256": file_sha256(cfg.dataset_path),
        },
        "target_at_risk_recall": cfg.target_at_risk_recall,
    }

    for name, trained in models.items():
        model = trained.pipeline
        metrics = evaluate_binary(model, X_test, y_test)
        logger.info(
            "model_evaluated",
            extra={
                "model": name,
                "roc_auc": metrics["roc_auc"],
                "at_risk_recall": metrics["at_risk_recall"],
                "at_risk_precision": metrics["at_risk_precision"],
                "ece": metrics["ece"],
            },
        )
        cv: dict[str, Any] = {}
        if cfg.run_cv:
            target = float(getattr(model, "target_at_risk_recall", cfg.target_at_risk_recall))
            cv = cross_validate_model(
                model_factory=lambda mn=name, t=target: build_calibrated_model(mn, t, settings=cfg),
                X=X_train,
                y=y_train,
                n_splits=cfg.cv_folds,
                seed=cfg.random_state,
            )
            logger.info(
                "model_cross_validated",
                extra={
                    "model": name,
                    "cv_roc_auc": cv["roc_auc"]["mean"],
                    "cv_at_risk_recall": cv["at_risk_recall"]["mean"],
                },
            )
        results[name] = {
            "metrics": metrics,
            "cross_validation": cv,
            "calibration": _calibration(model) if isinstance(model, CalibratedModel) else {},
        }
        update_manifest_metrics(cfg.models_dir / f"{name}.joblib", metrics)

    names = list(models)
    if len(names) >= 2:
        pairs = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                mc = compare_models_mcnemar(models[a].pipeline, models[b].pipeline, X_test, y_test)
                logger.info("mcnemar", extra={"model_a": a, "model_b": b, "p_value": mc["p_value"]})
                pairs.append({"model_a": a, "model_b": b, **mc})
        results["mcnemar_tests"] = pairs

    save_metrics(results, cfg.metrics_dir / "metrics.json")
    logger.info("metrics_saved", extra={"path": str(cfg.metrics_dir / "metrics.json")})
    return results


def stage_fairness(cfg: Settings, models: dict[str, TrainedModel] | None = None) -> dict[str, Any]:
    """Group fairness for every model and demographic column → fairness.json."""
    models = models if models is not None else _trained_models(cfg)
    _, test_df = _frames(cfg)
    demo_cols = [c for c in DEMOGRAPHIC_COLUMNS if c in test_df.columns]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].astype(int)

    report: dict[str, Any] = {"tolerances": cfg.fairness.model_dump(), "models": {}}
    for name, trained in models.items():
        per_group: dict[str, Any] = {}
        for col in demo_cols:
            result = compute_fairness_metrics(
                trained.pipeline, X_test, y_test, test_df[demo_cols], col, tolerances=cfg.fairness
            )
            result.pop("tolerances", None)
            per_group[col] = result
            flags = result["fairness_flags"]
            logger.info(
                "fairness",
                extra={
                    "model": name,
                    "group": col,
                    "disparate_impact": result["disparate_impact_ratio"],
                    "eo_gap": result["equal_opportunity_gap"],
                    "passes": all(flags.values()),
                },
            )
        report["models"][name] = per_group

    _write_json(report, cfg.metrics_dir / "fairness.json")
    return report


def _fmt(value: Any, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, int | float) else "—"


def stage_report(cfg: Settings) -> Path:
    """A Markdown summary of metrics.json and fairness.json → report.md."""
    svc = XaiService(cfg)
    metrics, fairness = svc.metrics(), svc.fairness_report()
    if not metrics:
        raise FileNotFoundError(
            f"No metrics under {cfg.metrics_dir}. Run the evaluate stage first."
        )

    split = metrics.get("split", {})
    lines = [
        "# XAI-ED run report",
        "",
        f"Students: {split.get('n_train', '?')} train / {split.get('n_test', '?')} test "
        f"(split seed {split.get('seed', '?')}, data sha256 `{str(split.get('data_sha256', ''))[:12]}`). "
        f"Each threshold targets at-risk recall {metrics.get('target_at_risk_recall')}.",
        "",
        "## Test metrics",
        "",
        "| Model | Threshold | At-risk recall | At-risk precision | At-risk PR-AUC | ROC-AUC | ECE | CV ROC-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    model_names = [k for k, v in metrics.items() if isinstance(v, dict) and "metrics" in v]
    for name in model_names:
        m = metrics[name]["metrics"]
        thr = metrics[name].get("calibration", {}).get("threshold")
        cv = metrics[name].get("cross_validation", {}).get("roc_auc", {})
        cv_txt = f"{_fmt(cv.get('mean'))} ± {_fmt(cv.get('std'))}" if cv else "—"
        lines.append(
            f"| {name} | {_fmt(thr)} | {_fmt(m.get('at_risk_recall'))} | "
            f"{_fmt(m.get('at_risk_precision'))} | {_fmt(m.get('at_risk_pr_auc'))} | "
            f"{_fmt(m.get('roc_auc'))} | {_fmt(m.get('ece'))} | {cv_txt} |"
        )

    if metrics.get("mcnemar_tests"):
        lines += [
            "",
            "## McNemar tests (each model at its own threshold)",
            "",
            "| Model A | Model B | p-value |",
            "|---|---|---|",
        ]
        for mc in metrics["mcnemar_tests"]:
            lines.append(f"| {mc['model_a']} | {mc['model_b']} | {_fmt(mc.get('p_value'), 4)} |")

    if fairness.get("models"):
        tol = fairness.get("tolerances", {})
        lines += [
            "",
            "## Fairness",
            "",
            f"Pass rules: disparate impact ≥ {tol.get('disparate_impact_min')}, "
            f"equal-opportunity gap ≤ {tol.get('equal_opportunity_max_gap')}, "
            f"demographic-parity gap ≤ {tol.get('demographic_parity_max_gap')}.",
            "",
            "| Model | Group | Disparate impact | EO gap | DP gap | Passes |",
            "|---|---|---|---|---|---|",
        ]
        for name, groups in fairness["models"].items():
            for col, r in groups.items():
                ok = "yes" if all(r["fairness_flags"].values()) else "**no**"
                lines.append(
                    f"| {name} | {col} | {_fmt(r['disparate_impact_ratio'])} | "
                    f"{_fmt(r['equal_opportunity_gap'])} | {_fmt(r['demographic_parity_gap'])} | {ok} |"
                )

    path = cfg.outputs_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("report_written", extra={"path": str(path)})
    return path


# ── Whole pipeline ────────────────────────────────────────────────────────────


def run_all(cfg: Settings, regen_data: bool = False) -> dict[str, Any]:
    """Run every stage in order with ``cfg``; returns the contents of metrics.json."""
    stage_data(cfg, regen=regen_data)
    models = stage_train(cfg)
    stage_explain(cfg, models)
    results = stage_evaluate(cfg, models)
    stage_fairness(cfg, models)
    stage_report(cfg)
    return results


def run_pipeline(
    data_path: str | Path,
    out_dir: str | Path,
    models: Iterable[str] | None = None,
    run_lime: bool = True,
    lime_n: int = 100,
    run_cv: bool = True,
    regen_data: bool = False,
    n_students: int = 3000,
    target_at_risk_recall: float | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """
    Backward-compatible entry point: run every stage with explicit paths.

    ``data_path`` must be ``<data_dir>/student_data.csv``. Values not given here come
    from ``settings`` (by default, the environment).
    """
    data_path = Path(data_path)
    if data_path.name != "student_data.csv":
        raise ValueError("data_path must be named student_data.csv (it lives in data_dir)")
    base = settings if settings is not None else Settings()
    overrides: dict[str, Any] = {
        "data_dir": data_path.parent,
        "outputs_dir": Path(out_dir),
        "run_lime": run_lime,
        "lime_n": lime_n,
        "run_cv": run_cv,
        "n_students": n_students,
    }
    if models is not None:
        overrides["models"] = list(models)
    if target_at_risk_recall is not None:
        overrides["target_at_risk_recall"] = target_at_risk_recall
    cfg = base.model_copy(update=overrides)
    cfg = Settings.model_validate(cfg.model_dump())  # re-validate the overrides
    return run_all(cfg, regen_data=regen_data)


__all__ = [
    "STAGES",
    "ModelName",
    "run_all",
    "run_pipeline",
    "stage_data",
    "stage_evaluate",
    "stage_explain",
    "stage_fairness",
    "stage_report",
    "stage_train",
]
