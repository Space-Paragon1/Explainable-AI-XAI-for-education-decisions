"""
pipeline.py — The XAI-ED pipeline, stage by stage.

    data → train → explain → evaluate → nested → quality → checks → timeline → missing
         → fairness → equity → advice → privacy → benchmark → report

Each stage reads the artifacts of the previous ones from disk, so it can be re-run
on its own (the Makefile caches stages by their inputs). ``run_pipeline`` runs them
all in order; ``xai-ed <stage>`` runs one from the command line.

Artifacts under ``settings.outputs_dir``:
    splits.json                               train/test student IDs (single source of truth)
    models/{model}.joblib                     calibrated models with their thresholds
    models/{model}.manifest.json              provenance: git, data hash, versions, config
    metrics/metrics.json                      test metrics with confidence intervals, decision
                                              policies and curves, CV, calibration, and
                                              pairwise tests (DeLong, McNemar; Holm-adjusted)
    metrics/nested_cv.json                    tuned against hand-set hyperparameters
    metrics/timeline.json                     every model at every week of the window
    metrics/missing.json                      every model trained four ways on gappy records
    metrics/fairness.json                     group fairness per model and demographic, with
                                              confidence intervals
    metrics/equity.json                       who is missed and who is flagged without need, by
                                              group, and what would help (xai_ed.equity_audit)
    metrics/advice.json                       is the advice worth its effort, and who has to
                                              make it (see xai_ed.recourse_audit)
    metrics/privacy.json                      what models give away (see xai_ed.privacy)
    metrics/benchmarks.json                   the same models on public datasets (those that
                                              have been fetched; see xai_ed.benchmark)
    metrics/explanation_quality.json          explanations and advice scored against the
                                              simulator's truth (see xai_ed.quality)
    metrics/explanation_checks.json           are explanations faithful and stable, on real
                                              students too (see xai_ed.explanation_checks)
    figures/leaderboard.png                   ROC-AUC of every model on every dataset
    explanations/{model}_shap_values.parquet  full SHAP vectors for every test student
    explanations/{model}_lime_values.parquet  LIME weights for a sample of test students
    explanations/{model}_*_summary.png        global plots
    explanations/{model}_shape_functions.png  what each glass box adds per feature
    explanations/{model}_advice.json          the advice for every flagged test student
    report.md                                 human-readable summary of the run

The files in ``metrics/`` hold no timestamps or absolute paths, so the same code, data and
settings reproduce them byte for byte.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .benchmark import leaderboard, plot_leaderboard, run_benchmarks
from .confidence import confidence_store_path, run_confidence
from .config import (
    ALL_MODELS,
    DEMOGRAPHIC_COLUMNS,
    FEATURE_COLUMNS,
    GLASS_BOX_MODELS,
    TARGET_COLUMN,
    TRUE_P_COLUMN,
    ModelName,
)
from .conformal import conformal_rule, coverage_curve, set_metrics
from .data_gen import make_student_ids
from .data_loader import (
    file_sha256,
    load_audit_frame,
    load_frame,
    load_split,
    load_split_frames,
    make_split,
    save_split,
)
from .datasets import pandera_available, synthetic
from .decision import decision_threshold, mastery_proba
from .equity_audit import plot_equity, run_equity
from .evaluate import (
    binary_metrics,
    cross_validate_model,
    holdout_metrics,
    roc_auc,
    round_floats,
    save_metrics,
)
from .explain import explain_with_shap
from .explanation_checks import (
    CHECK_LABELS,
    CheckedDataset,
    Fold,
    benchmark_data,
    plot_checks,
    run_checks,
)
from .fairness import compute_fairness_metrics, verdict
from .glassbox import describe, is_additive, plot_shape_functions
from .groundtruth import Course
from .inference import bootstrap_intervals, delong_test, holm, mcnemar_at_flag_rate
from .lime_explain import lime_store_path, load_lime_store
from .manifest import build_manifest, update_manifest_metrics, write_manifest
from .methods import plot_effect_curves, run_methods
from .missing_data import plot_missing_data, run_missing_data, simulate_both
from .missing_equity import run_missing_equity
from .missingness import simulate_records
from .policy import (
    DECISION_CURVE_THRESHOLDS,
    POLICIES,
    expected_cost,
    implied_cost_ratio,
    net_benefit,
    net_benefit_flag_all,
    policy_threshold,
)
from .privacy import run_privacy
from .quality import VERSION_LABELS, plot_quality, run_quality
from .recourse import advice_path
from .recourse_audit import run_advice
from .responsible_report import report_advice, report_equity, report_privacy
from .service import XaiService
from .settings import Settings
from .simulator import sample
from .timeline import load_weekly, plot_timeline, run_timeline, weekly_matches
from .train_model import (
    CalibratedModel,
    TrainedModel,
    build_calibrated_model,
    model_feature_names,
    save_model,
    train,
)
from .tuning import optuna_available, plot_nested_cv, run_nested_cv, single_threaded
from .weekly import WINDOW_WEEKS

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
        "audit_size": cfg.audit_size,
    }


def _additive(model: Any) -> bool:
    """A calibrated glass box whose log-odds are a sum of readable terms."""
    return isinstance(model, CalibratedModel) and is_additive(model.base_.named_steps["clf"])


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
    Generate the synthetic dataset from ``cfg.n_students``, ``cfg.data_seed`` and
    ``cfg.scenario``, as recorded by the end of ``cfg.prediction_week`` with the records
    ``cfg.missing_data`` leaves out, and the weekly records it is built from
    (``student_weekly.csv``; none for the legacy simulator).

    By default an existing dataset is kept (only missing weekly records are written),
    with a warning if it is not what the settings generate: a run with another week or
    other missing records would otherwise be labelled with settings its data never had.
    ``regen`` always rewrites both files; ``sync`` rewrites a file only if its bytes
    differ from what the settings generate, so a committed dataset that is already up
    to date is left untouched.
    """
    path = cfg.dataset_path
    df, weekly = simulate_records(
        cfg.n_students, cfg.data_seed, cfg.scenario, cfg.prediction_week, cfg.missing_data
    )
    weekly_bytes = None if weekly is None else weekly.to_csv(index=False).encode()
    content = df.to_csv(index=False).encode()

    if path.exists() and not (regen or sync):
        logger.info("data_exists", extra={"path": str(path)})
        if path.read_bytes() != content:
            logger.warning(
                "data_differs_from_settings",
                extra={
                    "path": str(path),
                    "hint": "the kept dataset was not generated with these settings; "
                    "regenerate it (xai-ed run --regen-data, or xai-ed data --regen)",
                },
            )
        if weekly_bytes is not None and not cfg.weekly_path.exists():
            _write_bytes(cfg.weekly_path, weekly_bytes)
        return path

    if weekly_bytes is not None:
        _write_bytes(cfg.weekly_path, weekly_bytes, only_if_changed=sync)
    if sync and path.exists() and path.read_bytes() == content:
        logger.info("data_up_to_date", extra={"path": str(path), "n": len(df)})
        return path
    _write_bytes(path, content)
    logger.info(
        "data_generated",
        extra={
            "path": str(path),
            "n": len(df),
            "scenario": cfg.scenario,
            "prediction_week": cfg.prediction_week,
            "missing_data": cfg.missing_data,
            "mastery_rate": float(df[TARGET_COLUMN].mean()),
        },
    )
    return path


def _write_bytes(path: Path, content: bytes, only_if_changed: bool = False) -> None:
    if only_if_changed and path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def stage_train(cfg: Settings) -> dict[str, TrainedModel]:
    """Split by student_id, train and calibrate every model, save models and manifests."""
    if not cfg.dataset_path.exists():
        raise FileNotFoundError(f"No dataset at {cfg.dataset_path}. Run the data stage first.")
    df = load_frame(cfg.dataset_path)
    data_sha = file_sha256(cfg.dataset_path)
    split = make_split(
        df,
        test_size=cfg.test_size,
        seed=cfg.split_seed,
        data_sha256=data_sha,
        audit_size=cfg.audit_size,
    )
    save_split(split, cfg.splits_path)

    train_df = df.loc[split.train_ids]
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].astype(int)
    logger.info(
        "split_saved",
        extra={
            "n_train": len(split.train_ids),
            "n_test": len(split.test_ids),
            "n_audit": len(split.audit_ids),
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
        if _additive(trained.pipeline):
            shape_path = cfg.explanations_dir / f"{name}_shape_functions.png"
            plot_shape_functions(
                trained.pipeline,
                X_train,
                model_feature_names(trained.pipeline, FEATURE_COLUMNS),
                shape_path,
            )
            shap_info["shape_functions_plot"] = str(shape_path)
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
    """
    Test metrics with bootstrap confidence intervals, the decision policy and its
    alternatives, decision curves, cross-validation, calibration, and pairwise model
    comparisons (DeLong for AUC, McNemar at a matched flag rate, both Holm-adjusted)
    → metrics.json.
    """
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].astype(int)
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].astype(int)
    y = y_test.to_numpy()
    alpha = 1.0 - cfg.ci_level
    flag_rate = cfg.matched_flag_rate or float(np.mean(y_train.to_numpy() == 0))
    costs = {"cost_missed": cfg.cost_missed_at_risk, "cost_outreach": cfg.cost_unneeded_outreach}

    results: dict[str, Any] = {
        "split": {
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_audit": len(load_split(cfg.splits_path).audit_ids),
            "seed": cfg.split_seed,
            "data_sha256": file_sha256(cfg.dataset_path),
        },
        "target_at_risk_recall": cfg.target_at_risk_recall,
        "evaluation": {
            "decision_policy": cfg.decision_policy,
            "target_at_risk_recall": cfg.target_at_risk_recall,
            "cost_missed_at_risk": cfg.cost_missed_at_risk,
            "cost_unneeded_outreach": cfg.cost_unneeded_outreach,
            "outreach_capacity": cfg.outreach_capacity,
            "capacity_report": cfg.capacity_report,
            "ci_level": cfg.ci_level,
            "ci_method": f"percentile bootstrap, {cfg.bootstrap_samples} resamples of test students",
            "bootstrap_seed": cfg.random_state,
            "matched_flag_rate": flag_rate,
            "conformal_alpha": cfg.conformal_alpha,
            "prediction_week": cfg.prediction_week,
            "window_weeks": WINDOW_WEEKS,
            "missing_data": cfg.missing_data,
            "cv": f"stratified {_cv_text(cfg.cv_folds, cfg.cv_repeats)}, on the training students"
            if cfg.run_cv
            else None,
            "multiple_comparisons": "Holm–Bonferroni within each family of pairwise tests",
        },
        "decision_curve": {
            "risk_thresholds": DECISION_CURVE_THRESHOLDS.tolist(),
            "flag_all": net_benefit_flag_all(y, DECISION_CURVE_THRESHOLDS).tolist(),
            "flag_none": [0.0] * len(DECISION_CURVE_THRESHOLDS),
        },
    }

    # Synthetic data carries each student's true P(mastery): the Bayes-optimal
    # predictor, against which every model can be measured.
    p_true = test_df[TRUE_P_COLUMN].to_numpy(float) if TRUE_P_COLUMN in test_df else None
    if p_true is not None:
        results["truth"] = _truth_ceiling(cfg, train_df, y, p_true, costs)

    one_thread = single_threaded(cfg)  # cross-validation folds run in parallel instead
    p_test: dict[str, np.ndarray] = {}
    for name, trained in models.items():
        model = trained.pipeline
        p = mastery_proba(model, X_test)
        p_test[name] = p
        threshold = decision_threshold(model)

        def metric_fn(yy: np.ndarray, pp: np.ndarray, t: float = threshold) -> dict[str, float]:
            return holdout_metrics(yy, pp, t, capacities=cfg.capacity_report, **costs)

        metrics = metric_fn(y, p)
        intervals = bootstrap_intervals(
            y, p, metric_fn, n_boot=cfg.bootstrap_samples, level=cfg.ci_level, seed=cfg.random_state
        )
        intervals.pop("threshold", None)  # fixed on training data, not a test statistic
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
                model_factory=lambda mn=name, t=target: build_calibrated_model(mn, t, one_thread),
                X=X_train,
                y=y_train,
                n_splits=cfg.cv_folds,
                seed=cfg.random_state,
                n_repeats=cfg.cv_repeats,
                level=cfg.ci_level,
                workers=cfg.workers,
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
            "confidence_intervals": {k: list(v) for k, v in intervals.items()},
            "decision": _decision(model, y, p, threshold, cfg),
            "decision_curve": net_benefit(y, p, DECISION_CURVE_THRESHOLDS).tolist(),
            "cross_validation": cv,
            "calibration": _calibration(model) if isinstance(model, CalibratedModel) else {},
        }
        if p_true is not None:
            results[name]["vs_truth"] = _versus_truth(y, p, p_true, cfg)
        if _additive(model):
            results[name]["glass_box"] = describe(
                model, model_feature_names(model, FEATURE_COLUMNS)
            )
        if isinstance(model, CalibratedModel):
            results[name]["conformal"] = _conformal(model, y, p, cfg)
        update_manifest_metrics(cfg.models_dir / f"{name}.joblib", metrics)

    head_to_head = _glass_versus_black(models, y, p_test, cfg)
    if head_to_head:
        results["glass_vs_black"] = head_to_head

    names = list(models)
    if len(names) >= 2:
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
        auc_tests: list[dict[str, Any]] = [
            {"model_a": a, "model_b": b, **delong_test(y, p_test[a], p_test[b], cfg.ci_level)}
            for a, b in pairs
        ]
        mcnemar_tests: list[dict[str, Any]] = [
            {"model_a": a, "model_b": b, **mcnemar_at_flag_rate(y, p_test[a], p_test[b], flag_rate)}
            for a, b in pairs
        ]
        for family in (auc_tests, mcnemar_tests):
            for test, p_holm in zip(family, holm([t["p_value"] for t in family]), strict=True):
                test["p_holm"] = p_holm
                test["significant"] = p_holm < alpha
        for t in auc_tests:
            logger.info(
                "auc_compared",
                extra={"model_a": t["model_a"], "model_b": t["model_b"], "p_holm": t["p_holm"]},
            )
        results["auc_tests"] = auc_tests
        results["mcnemar_tests"] = mcnemar_tests

    save_metrics(results, cfg.metrics_dir / "metrics.json")
    logger.info("metrics_saved", extra={"path": str(cfg.metrics_dir / "metrics.json")})
    return results


def _conformal(model: CalibratedModel, y: np.ndarray, p: np.ndarray, cfg: Settings) -> dict:
    """Prediction sets at the configured level, tested on the test set, and the trade-off."""
    rule = conformal_rule(model, cfg.conformal_alpha)
    band = rule.band
    threshold = decision_threshold(model)

    def metric_fn(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return set_metrics(yy, pp, rule)

    return {
        "method": "class-conditional cross-conformal on out-of-fold training predictions",
        "rule": rule.to_dict(),
        # Inside the band, a single-outcome set always agrees with the flag
        "threshold_in_band": bool(band is not None and band[0] <= threshold <= band[1]),
        "metrics": metric_fn(y, p),
        "confidence_intervals": {
            k: list(v)
            for k, v in bootstrap_intervals(
                y, p, metric_fn, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state
            ).items()
        },
        "by_alpha": coverage_curve(model, y, p, cfg.conformal_alphas_report),
    }


def _glass_versus_black(
    models: dict[str, TrainedModel], y: np.ndarray, p_test: dict[str, np.ndarray], cfg: Settings
) -> dict[str, Any] | None:
    """
    The best glass box against the best black box: one pre-specified DeLong test.
    Each side's best model is chosen on out-of-fold training predictions, never on the
    test set, so the test is not biased towards either side.
    """
    glass = [n for n in models if n in GLASS_BOX_MODELS]
    black = [n for n in models if n not in GLASS_BOX_MODELS]
    if not glass or not black:
        return None

    def oof_auc(name: str) -> float:
        m = models[name].pipeline
        if not isinstance(m, CalibratedModel):
            return float("-inf")
        return roc_auc(m.oof_y_, m.oof_p_mastery_)

    g, b = max(glass, key=oof_auc), max(black, key=oof_auc)
    return {
        "glass_box": g,
        "black_box": b,
        "glass_box_models": glass,
        "black_box_models": black,
        "selected_by": "out-of-fold ROC-AUC on the training set",
        "oof_roc_auc": {g: oof_auc(g), b: oof_auc(b)},
        **delong_test(y, p_test[g], p_test[b], cfg.ci_level),
    }


def _truth_ceiling(
    cfg: Settings, train_df: pd.DataFrame, y: np.ndarray, p_true: np.ndarray, costs: dict
) -> dict[str, Any]:
    """The true P(mastery) evaluated like a model, its threshold set by the same policy."""
    threshold = policy_threshold(
        cfg.decision_policy,
        train_df[TARGET_COLUMN].to_numpy(int),
        train_df[TRUE_P_COLUMN].to_numpy(float),
        target_at_risk_recall=cfg.target_at_risk_recall,
        cost_missed=cfg.cost_missed_at_risk,
        cost_outreach=cfg.cost_unneeded_outreach,
        capacity=cfg.outreach_capacity,
    )

    def metric_fn(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return holdout_metrics(yy, pp, threshold, capacities=cfg.capacity_report, **costs)

    intervals = bootstrap_intervals(
        y, p_true, metric_fn, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state
    )
    intervals.pop("threshold", None)
    return {
        "description": "Each student's true P(mastery) from the simulator: the best any "
        "model could do on average, with its threshold chosen by the same policy.",
        "metrics": metric_fn(y, p_true),
        "confidence_intervals": {k: list(v) for k, v in intervals.items()},
        "decision_curve": net_benefit(y, p_true, DECISION_CURVE_THRESHOLDS).tolist(),
    }


def _versus_truth(y: np.ndarray, p: np.ndarray, p_true: np.ndarray, cfg: Settings) -> dict:
    """How far a model's probabilities are from the truth, and its ROC-AUC gap to it."""

    def errors(t: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        diff = pp - t
        return {
            "mean_abs_error": float(np.mean(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff**2))),
        }

    intervals = bootstrap_intervals(
        p_true, p, errors, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state
    )
    auc = delong_test(y, p, p_true, cfg.ci_level)
    return {
        "metrics": {**errors(p_true, p), "max_abs_error": float(np.max(np.abs(p - p_true)))},
        "confidence_intervals": {k: list(v) for k, v in intervals.items()},
        # DeLong: model minus truth (negative = below the best possible ROC-AUC)
        "roc_auc_gap": {
            "difference": auc["difference"],
            "lower": auc["difference_lower"],
            "upper": auc["difference_upper"],
            "p_value": auc["p_value"],
        },
    }


def _decision(model: Any, y: np.ndarray, p: np.ndarray, threshold: float, cfg: Settings) -> dict:
    """The model's operating point, and what each policy would have chosen instead."""
    costs = {"cost_missed": cfg.cost_missed_at_risk, "cost_outreach": cfg.cost_unneeded_outreach}

    def outcome(t: float) -> dict[str, float]:
        m = binary_metrics(y, p, t)
        return {
            "threshold": t,
            "implied_cost_ratio": implied_cost_ratio(t),
            "at_risk_recall": m["at_risk_recall"],
            "at_risk_precision": m["at_risk_precision"],
            "flag_rate": m["flag_rate"],
            "expected_cost": expected_cost(y, p, t, **costs),
        }

    decision: dict[str, Any] = {
        "policy": getattr(model, "policy", "recall"),
        **outcome(threshold),
    }
    if isinstance(model, CalibratedModel) and hasattr(model, "oof_p_mastery_"):
        decision["alternatives"] = {pol: outcome(model.policy_threshold(pol)) for pol in POLICIES}
    return decision


def stage_fairness(cfg: Settings, models: dict[str, TrainedModel] | None = None) -> dict[str, Any]:
    """
    Group fairness for every model and demographic column → fairness.json, measured on
    the audit students: the only stage that reads them (without an audit set, on the
    test students).
    """
    models = models if models is not None else _trained_models(cfg)
    audit_df = load_audit_frame(cfg.dataset_path, cfg.splits_path)
    df = audit_df if audit_df is not None else _frames(cfg)[1]
    demo_cols = [c for c in DEMOGRAPHIC_COLUMNS if c in df.columns]
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)

    report: dict[str, Any] = {
        "evaluated_on": {"set": "test" if audit_df is None else "audit", "n": len(df)},
        "tolerances": cfg.fairness.model_dump(),
        "models": {},
    }
    for name, trained in models.items():
        per_group: dict[str, Any] = {}
        for col in demo_cols:
            result = compute_fairness_metrics(
                trained.pipeline,
                X,
                y,
                df[demo_cols],
                col,
                tolerances=cfg.fairness,
                n_boot=cfg.bootstrap_samples,
                level=cfg.ci_level,
                seed=cfg.random_state,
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


def _with_ci(result: dict[str, Any], key: str, digits: int = 3) -> str:
    """``0.804 [0.781, 0.826]``: a test metric with its confidence interval, if there is one."""
    value = result.get("metrics", {}).get(key)
    ci = result.get("confidence_intervals", {}).get(key)
    if ci is None:
        return _fmt(value, digits)
    return f"{_fmt(value, digits)} [{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]"


def _useful_range(curve: list[float], flag_all: list[float], pts: list[float]) -> str:
    """The risk thresholds at which the model beats both flagging everyone and no one."""
    better = [
        pt for pt, nb, nb_all in zip(pts, curve, flag_all, strict=True) if nb > max(nb_all, 0.0)
    ]
    return f"{min(better):.2f}–{max(better):.2f}" if better else "none"


def _report_policy_line(ev: dict[str, Any]) -> str:
    policy = ev.get("decision_policy", "recall")
    detail = {
        "recall": f"catch {ev.get('target_at_risk_recall')} of at-risk students",
        "cost": (
            f"minimise cost, a missed at-risk student costing {ev.get('cost_missed_at_risk')} "
            f"× an unneeded outreach ({ev.get('cost_unneeded_outreach')})"
        ),
        "capacity": f"flag the {ev.get('outreach_capacity')} share advisors can reach",
    }.get(policy, "")
    return f"Decision policy: **{policy}** ({detail}), fitted on out-of-fold training predictions."


def _report_records_line(ev: dict[str, Any]) -> str | None:
    if ev.get("missing_data", "none") == "none":
        return None
    return (
        "Records: the enrolment survey, placement check and weekly quizzes go missing not "
        "at random (`missing_data = mnar`); every model fills a gap with the training "
        "median and a was-missing flag."
    )


def _report_week_line(ev: dict[str, Any]) -> str:
    week, window = ev["prediction_week"], ev.get("window_weeks", WINDOW_WEEKS)
    if week == window:
        return f"Prediction time: the end of week {week}, the whole measurement window."
    return (
        f"Prediction time: the end of week {week} of the {window}-week window. The true "
        "P(mastery) below knows the whole window, so it is a ceiling no model at this "
        "week can reach."
    )


def _report_truth(metrics: dict[str, Any], model_names: list[str]) -> list[str]:
    """The report section comparing each model with the simulator's true probabilities."""
    truth = metrics.get("truth")
    rows = [n for n in model_names if "vs_truth" in metrics[n]]
    if not truth or not rows:
        return []
    lines = [
        "",
        "## Against the truth",
        "",
        "The simulator knows each student's true P(mastery), so the best possible "
        f"ROC-AUC on this test set is {_with_ci(truth, 'roc_auc')} (at-risk recall "
        f"{_with_ci(truth, 'at_risk_recall')} at the same policy). Below: how far each "
        "model falls short, and how far its probabilities are from the truth.",
        "",
        "| Model | ROC-AUC gap to truth | p-value | Mean abs. error vs true P | RMSE |",
        "|---|---|---|---|---|",
    ]
    for name in rows:
        v = metrics[name]["vs_truth"]
        gap = v["roc_auc_gap"]
        lines.append(
            f"| {name} | {_fmt(gap['difference'])} [{_fmt(gap['lower'])}, {_fmt(gap['upper'])}] "
            f"| {_fmt(gap['p_value'], 4)} | {_with_ci(v, 'mean_abs_error')} | "
            f"{_with_ci(v, 'rmse')} |"
        )
    return lines


def _over_courses(entry: dict[str, Any], digits: int = 2, percent: bool = False) -> str:
    """``0.61 [0.57, 0.65]``: a mean over fresh courses with the interval of that mean."""
    if not entry:
        return "—"

    def show(v: float) -> str:
        v = round(v, 2 if percent else digits) + 0.0  # never "-0%"
        return f"{v:.0%}" if percent else f"{v:.{digits}f}"

    if "interval" not in entry:
        return show(entry["mean"])
    lo, hi = entry["interval"]
    return f"{show(entry['mean'])} [{show(lo)}, {show(hi)}]"


def _report_quality(quality: dict[str, Any]) -> list[str]:
    """The report section on explanations and advice, scored against the simulator's truth."""
    if not quality:
        return []
    ev, models = quality["evaluation"], quality["models"]
    courses, k = ev["courses"], ev["top_k"]
    versions = [v for v in courses["hyperparameters"] if courses["n"]]
    lines = [
        "",
        "## Are the explanations right?",
        "",
        "The simulator knows how much each feature truly matters to each student. Ranking: "
        "Kendall's τ between a model's SHAP explanation and the true ranking of the features "
        "(1 = the same, 0 = unrelated). One list for everyone: the score of giving every "
        "student the model's average ranking; an explanation that does not beat it says "
        f"nothing particular about the student. Wrong reason: among the {k} main reasons "
        "given, at least one truly pushes the other way or has no effect.",
    ]
    if versions:
        lines += [
            "",
            f"Every model was also fitted on {courses['n']} freshly simulated courses. Brackets "
            f"after a mean over courses: {ev['ci_level']:.0%} intervals for that mean.",
        ]
    for version in versions or [None]:
        lines += ["", f"### {VERSION_LABELS[version]}" if version else "### On the test students"]
        lines += [
            "",
            "| Model | Ranking | One list for everyone | Students given a wrong reason | "
            "Promised rise | True rise | Random advice | Delivered |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, m in models.items():
            c = m["courses"][version] if version else _test_students_as_courses(m)
            lines.append(
                f"| {name} | {_over_courses(c['rank_correlation'])} | "
                f"{_over_courses({'mean': c['same_for_everyone']['mean']})} | "
                f"{_over_courses(c['wrong_reason'], percent=True)} | "
                + " | ".join(
                    _over_courses({"mean": c[g]["mean"]} if g in c else {}, 3)
                    for g in ("promised", "true_gain", "random_gain")
                )
                + f" | {_over_courses(c.get('delivered', {}), percent=True)} |"
            )
    lines += [
        "",
        "Promised, true and random: the mean rise in P(mastery) for the flagged students who "
        "were given advice, as the model predicts it, as it truly is with everything else held "
        "where it was, and from as many steps in random directions. Delivered: true over "
        "promised.",
    ]
    words = {
        "rank_correlation": "ranking",
        "wrong_reason": "students given a wrong reason",
        "delivered": "delivered",
    }
    for version, t in quality["glass_vs_black"].items():
        if not t:
            continue
        tests = "; ".join(
            f"{words[m]} {r['difference']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}], "
            + ("p < 0.0001" if r["p_holm"] < 1e-4 else f"p = {r['p_holm']:.4f}")
            for m, r in t["tests"].items()
        )
        lines += [
            "",
            f"{VERSION_LABELS[version]}, the best glass box ({t['glass_box']}) minus the best "
            f"black box ({t['black_box']}), paired by course, Holm-adjusted: {tests}.",
        ]

    compared = {n: m for n, m in models.items() if m["methods"]}
    if compared:
        n = next(iter(compared.values()))["methods"]["n_students"]
        lines += [
            "",
            "### SHAP or LIME?",
            "",
            f"Both on the same {n} test students. SHAP–LIME: do the two methods agree with "
            "each other, whether or not they are right?",
            "",
            "| Model | SHAP: ranking | LIME: ranking | LIME − SHAP | SHAP–LIME ranking | "
            f"SHAP–LIME top {k} (Jaccard) | Same direction |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, m in compared.items():
            s, a = m["methods"]["scores"], m["shap_vs_lime"]["metrics"]
            gap = s["lime"]["rank_correlation_minus_shap"]
            lo, hi = gap["confidence_interval"]
            lines.append(
                f"| {name} | {_with_ci(s['shap'], 'rank_correlation', 2)} | "
                f"{_with_ci(s['lime'], 'rank_correlation', 2)} | "
                f"{gap['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {a['rank_agreement']:.2f} | "
                f"{a['top_k_jaccard']:.2f} | {a['sign_agreement']:.0%} |"
            )
    a, b = quality["truth"]["interactions"]["strongest"][0]["features"]
    found = []
    for name, m in models.items():
        i = m["interactions"]
        if i["true_pair_rank"]:
            found.append(f"{name} {i['true_pair_rank']} of {i['n_pairs']}")
        else:
            found.append(
                f"{name} {'not among its ' + str(i['n_pairs']) if i['n_pairs'] else 'none'}"
            )
    lines += [
        "",
        f"One pair of features truly interacts, {a} × {b}. Its rank among the pairs each model "
        f"makes interact (none: it adds its features up): {', '.join(found)}.",
    ]
    return lines


def _test_students_as_courses(model: dict[str, Any]) -> dict[str, Any]:
    """The test-set results in the shape of the results over courses."""
    local, advice = model["explanations"]["local"], model["recommendations"]
    out: dict[str, Any] = {}
    for part in (local, advice):
        for metric, value in part["metrics"].items():
            out[metric] = {"mean": value, "interval": part["confidence_intervals"][metric]}
    same = model["explanations"]["same_for_everyone"]["rank_correlation"]
    return {**out, "same_for_everyone": {"mean": same}}


def _report_checks(checks: dict[str, Any]) -> list[str]:
    """The report section on explanations of students whose true reasons nobody knows."""
    if not checks:
        return []
    ev, k = checks["evaluation"], checks["evaluation"]["top_k"]
    lines = [
        "",
        "## Do the explanations hold up?",
        "",
        "Checks that need no known truth, so real students can be included. They compare an "
        "explanation with the model it describes, or with itself: warning signs, not proof "
        "that it is right. Faithful: how fast the prediction moves when the reasons are taken "
        "away in the order given (0 = no better than a random order, 1 = the best order there "
        "is); next to it, the same for one list given to everyone. Sums: the correlation of "
        "the attributions of a few reasons with what taking those away does (sensitivity-n). "
        f"After a refit: agreement between models fitted on {ev['refits']} random halves of "
        "the training students, on the ranking of the reasons (Kendall's τ), the top "
        f"{k} (shared over named) and the main reason (share of pairs). Like everyone: τ "
        "between a student's ranking and the average one; stable but close to 1 means the "
        "same list for all.",
    ]
    for data in checks["datasets"].values():
        lines += [
            "",
            f"### {data['title']}, {data['point'].lower()}",
            "",
            f"{data['n_students']} test students, {data['n_reasons']} possible reasons.",
            "",
            f"| Model | Faithful | One list | Sums | Same ranking | Same top {k} | "
            "Same main reason | Like everyone | Almost identical student |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, m in data["models"].items():
            f, s = m["faithfulness"], m["stability"]
            lines.append(
                f"| {name} | {_with_ci(f, 'deletion', 2)} | "
                f"{_fmt(f['metrics']['deletion_one_list'], 2)} | "
                f"{_with_ci(f, 'sensitivity_n', 2)} | {_with_ci(s, 'rank_agreement', 2)} | "
                f"{_with_ci(s, 'top_k_jaccard', 2)} | "
                f"{s['metrics']['same_main_reason']:.0%} | "
                f"{_fmt(s['metrics']['like_everyone'], 2)} | "
                f"{_fmt(s['metrics']['nudged_rank_agreement'], 2)} |"
            )
        sizes = [r["dropped"] for r in next(iter(data["models"].values()))["retrained"]]
        lines += [
            "",
            "ROC-AUC after training again without some of the reasons: the most important "
            f"ones, or as many random ones (mean of {ev['random_sets']} sets). In brackets, the "
            f"extra loss with its {ev['ci_level']:.0%} interval.",
            "",
            "| Model | All reasons | "
            + " | ".join(f"Without top {n} | Without random {n}" for n in sizes)
            + " |",
            "|---|---|" + "---|---|" * len(sizes),
        ]
        for name, m in data["models"].items():
            cells = [f"{m['retrained'][0]['auc_full']:.3f}"]
            for r in m["retrained"]:
                lo, hi = r["extra_loss_ci"]
                gap = f"{r['extra_loss']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                cells += [f"{r['auc_top']:.3f} ({gap})", f"{r['auc_random']:.3f}"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + _report_validity(checks["validity"], ev)


def _report_validity(validity: dict[str, Any] | None, ev: dict[str, Any]) -> list[str]:
    """What the checks are worth, measured where the truth is known."""
    if not validity or not validity["checks"]:
        return []
    lines = [
        "",
        "### What are these checks worth?",
        "",
        f"On {validity['n_courses']} simulated courses, where the true reasons are known: the "
        f"correlation (Spearman) over {validity['n_models_compared']} models between a check "
        "and how right their explanations are. 1 = the check puts the models in the right "
        "order, 0 = it says nothing.",
        "",
        "| Check | Correlation with being right |",
        "|---|---|",
    ]
    ranked = sorted(validity["checks"].items(), key=lambda c: -c[1].get("mean", -2.0))
    lines += [f"| {CHECK_LABELS[c]} | {_over_courses(r)} |" for c, r in ranked]
    lines += [
        "",
        "For one student, by the same model: students whose reasons change after a refit are "
        f"given a wrong one (among the top {ev['top_k']}) more often than those whose reasons "
        "hold still.",
        "",
        "| Model | Hyperparameters | Stability and being right (Spearman) | "
        "Wrong reason, least stable third | Wrong reason, most stable third |",
        "|---|---|---|---|---|",
    ]
    for version in validity["hyperparameters"]:
        for name, m in validity["models"][version].items():
            lines.append(
                f"| {name} | {version.replace('_', '-')} | {_over_courses(m['within'])} | "
                f"{_over_courses(m['wrong_reason_least_stable'], percent=True)} | "
                f"{_over_courses(m['wrong_reason_most_stable'], percent=True)} |"
            )
    return lines


def _report_confidence(result: dict[str, Any]) -> list[str]:
    """How sure the explanations are, and whether their ranges keep their promise."""
    if not result:
        return []
    ev, validity = result["evaluation"], result["validity"]
    level = f"{ev['ci_level']:.0%}"
    lines = [
        "",
        "## How sure is each explanation?",
        "",
        f"Every model was fitted again on {ev['refits']} random halves of the training students. "
        f"The spread of a student's SHAP value over them gives its {level} range: how far it "
        "might move had other students been in the training data. A reason is firm when its "
        f"range excludes zero. Over {ev['n_students']} test students and their top "
        f"{ev['top_k']} reasons.",
        "",
        "| Model | Firm reasons | Firm main reason | Refits with the same main reason | "
        "Range, relative to the value |",
        "|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        lines.append(
            f"| {name} | {m['firm_reasons']:.0%} | {m['firm_main_reason']:.0%} | "
            f"{m['same_main_reason']:.0%} | ±{m['relative_margin']:.0%} |"
        )
    if validity:
        lines += [
            "",
            f"Tested on {validity['n_courses']} simulated courses: how many of the {level} ranges "
            f"hold the average explanation of {validity['n_new_classes']} models trained on new "
            "classes (what they promise), and the true effect (what they do not promise: a "
            "model can be wrong in the same way whoever it learns from). And how often one of "
            f"the top {ev['top_k']} reasons is wrong, when firm and when not (– when too few are). "
            "In brackets, the lowest and the highest course.",
            "",
            "| Model | Hold the average of new classes | Hold the truth | "
            "Wrong reason, if firm | Wrong reason, if not |",
            "|---|---|---|---|---|",
        ]
        for name, m in validity["models"].items():
            cells = (
                "holds_average", "holds_truth", "wrong_if_firm", "wrong_if_uncertain",
            )  # fmt: skip
            shown = [
                f"{m[c]['mean']:.0%} [{m[c]['lowest']:.0%}, {m[c]['highest']:.0%}]" if m[c] else "–"
                for c in cells
            ]
            lines.append(f"| {name} | " + " | ".join(shown) + " |")
    return lines


def _report_methods(result: dict[str, Any]) -> list[str]:
    """Rules, the small tree, the curves, related features and similar students."""
    if not result:
        return []
    models = result["models"]
    leaves = next(iter(models.values()))["tree"]["leaves"]

    def share(value: float | None) -> str:
        return "–" if value is None else f"{value:.0%}"

    lines = [
        "",
        "## Other ways to explain",
        "",
        "Rule: at most three conditions that decide a student's prediction at least 95% of the "
        "time among training students who meet them; then the share for test students. Tree: "
        f"a decision tree of {leaves} leaves that imitates the model, and how much of the "
        "model's log-odds and how many of its decisions it reproduces for test students.",
        "",
        "| Model | Students with a rule | Students it covers | Holds for test students | "
        "Tree: variance | Tree: same decision (always the same one) |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in models.items():
        r, f = m["rules"], m["tree"]["fidelity"][str(leaves)]
        lines.append(
            f"| {name} | {r['found']:.0%} | {share(r['coverage'])} | "
            f"{share(r['precision_test'])} | {f['variance_explained']:.0%} | "
            f"{f['same_decision']:.0%} ({f['same_decision_baseline']:.0%}) |"
        )
    groups = list(next(iter(models.values()))["groups"])
    known = result["truth_curves"] is not None
    lines += [
        "",
        "What the explanations are about: each group's share of the absolute SHAP values"
        + (
            ". Curve error: how far each feature's effect curve (ALE) is from the true one, in "
            "log-odds, averaged over the features."
            if known
            else "."
        ),
        "",
        "| Model | " + " | ".join(groups) + (" | Curve error |" if known else " |"),
        "|---|" + "---|" * (len(groups) + known),
    ]
    for name, m in models.items():
        cells = [f"{m['groups'][g]:.0%}" for g in groups]
        if known:
            cells.append(f"{np.mean(list(m['curve_error'].values())):.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if any(m["related"] and "right" in m["related"] for m in models.values()):
        lines += [
            "",
            "Two meanings of an unknown feature. Interventional SHAP values ask what the model "
            "does with a feature; conditional ones what it tells us about the student, related "
            "features included. Each against its own truth (Kendall's τ of the ranking), how "
            "alike they are, and the credit each gives device reliability, which has no effect "
            "of its own.",
            "",
            "| Model | Interventional right | Conditional right | Alike | "
            "Credit to device, interventional | Credit to device, conditional |",
            "|---|---|---|---|---|---|",
        ]
        for name, m in models.items():
            r = m["related"]
            if not r or "right" not in r:
                continue
            c = r["credit_to_null"]
            lines.append(
                f"| {name} | {_with_ci(r['right'], 'interventional', 2)} | "
                f"{_with_ci(r['right'], 'conditional', 2)} | "
                f"{_with_ci(r['agreement'], 'rank', 2)} | {c['interventional']:.1%} | "
                f"{c['conditional']:.1%} |"
            )
    if result["similar"]:
        lines += [
            "",
            "Doing as successful similar students did (up to three habits), for the students "
            "each model flags: the true rise in P(mastery) in points, with everything else held "
            "still and with knock-on effects.",
            "",
            "| Flagged by | Advised | Changes | True gain | With knock-on effects |",
            "|---|---|---|---|---|",
        ]
        for name, s in result["similar"].items():

            def points(key: str, s: dict[str, Any] = s) -> str:
                lo, hi = s["confidence_intervals"][key]
                return f"{100 * s['metrics'][key]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

            lines.append(
                f"| {name} | {s['advised']:.0%} | {s['changes']:.1f} | {points('true_gain')} | "
                f"{points('knock_on_gain')} |"
            )
    return lines


def _report_timeline(timeline: dict[str, Any]) -> list[str]:
    """The report section on prediction time: ROC-AUC at every week of the window."""
    if not timeline or not timeline.get("models"):
        return []
    weeks = timeline["weeks"]
    last = timeline["window_weeks"]
    lines = [
        "",
        "## How early can we predict?",
        "",
        "Each model refitted on what had been recorded by the end of each week (same "
        "students, same policy) and scored on the test set. Test ROC-AUC; * marks a week "
        f"significantly below the same model at week {last} (DeLong, Holm-adjusted across "
        f"its earlier weeks). The week 1 vs week {last} interval is not adjusted.",
        "",
        "| Model | " + " | ".join(f"Week {w}" for w in weeks) + " | Week 1 vs week "
        f"{last} | No significant loss from |",
        "|---" * (len(weeks) + 3) + "|",
    ]
    for name, m in timeline["models"].items():
        rows = m["weeks"]
        cells = []
        for r in rows:
            star = (
                "*"
                if "vs_window" in r
                and r["vs_window"]["p_holm"] < 0.05
                and r["vs_window"]["difference"] < 0
                else ""
            )
            cells.append(f"{r['roc_auc']:.3f}{star}")
        d = rows[0]["vs_window"]
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {d['difference']:+.3f} [{d['difference_lower']:+.3f}, "
            f"{d['difference_upper']:+.3f}] | week {m['no_significant_loss_from']} |"
        )
    if "truth" in timeline:
        lines += [
            "",
            f"The true P(mastery), which knows the whole window, reaches {timeline['truth']['roc_auc']:.3f}.",
        ]
    lines += ["", "Plot: `figures/timeline.png`."]
    return lines


def _cv_text(folds: int, repeats: int) -> str:
    return f"{folds}-fold" + (f", repeated {repeats} times" if repeats > 1 else "")


def _param_text(params: dict[str, Any]) -> str:
    return ", ".join(
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in params.items()
    )


def _report_nested(result: dict[str, Any]) -> list[str]:
    """The report section on tuning: nested cross-validation, hand-set against tuned."""
    if not result or not result.get("models"):
        return []
    k, r = result["outer_folds"], result["outer_repeats"]
    lines = [
        "",
        "## Is tuning worth it?",
        "",
        f"Nested cross-validation on the {result['n_train']} training students: in each of "
        f"{k * r} outer folds ({_cv_text(k, r)}) every model is tuned on the outer "
        f"training part alone ({result['trials']} Optuna trials scored by an inner "
        f"{result['inner_folds']}-fold CV), then scored on the part held out, next to the "
        "hand-set hyperparameters. Promised: the gain the inner CV reported. Delivered: the "
        f"gain on the held-out part, with a {result['ci_level']:.0%} interval and p-value from "
        "the corrected resampled t-test (Nadeau & Bengio), Holm-adjusted across models.",
        "",
        "| Model | ROC-AUC, hand-set | ROC-AUC, tuned | Gain promised | Gain delivered | "
        "Holm p-value |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        g = m["gain"]
        lines.append(
            f"| {name} | {m['default']['roc_auc']['mean']:.3f} | "
            f"{m['tuned']['roc_auc']['mean']:.3f} | {m['promised_gain']['mean']:+.3f} | "
            f"{g['mean']:+.3f} [{g['lower']:+.3f}, {g['upper']:+.3f}] | {_fmt(g['p_holm'], 4)} |"
        )
    best = result["pick_best"]
    picked = ", ".join(f"{n} {c}×" for n, c in best["picked"].items())
    lines += [
        "",
        "Choosing the model is a search too. Taking the tuned model with the best inner score "
        f"in each outer fold ({picked}) gives {best['roc_auc']['mean']:.3f} on the held-out "
        f"parts, where the inner scores said {best['inner_score']:.3f}.",
    ]
    if "truth" in result:
        lines.append(
            f"The true P(mastery) reaches {result['truth']['roc_auc']['mean']:.3f} on the same folds."
        )
    lines += [
        "",
        "The pipeline's models keep the hand-set hyperparameters. The same search on all "
        "training students finds:",
        "",
        "| Model | Hyperparameters found |",
        "|---|---|",
    ]
    for name, m in result["models"].items():
        s = m["search_on_all"]
        lines.append(
            f"| {name} | {_param_text(s['params'])} |"
            if s["improved"]
            else f"| {name} | no trial beat the hand-set ones |"
        )
    lines += ["", "Plot: `figures/nested_cv.png`."]
    return lines


def _report_missing(result: dict[str, Any]) -> list[str]:
    """The report section on records missing not at random."""
    if not result or not result.get("models"):
        return []
    who = result["missingness"]
    ses = who["any_missing_by_ses"]
    fg = who["any_missing_by_first_gen"]
    infl = who["quiz_average_inflation"]
    pipeline_data = (
        "this run's data has these gaps (`missing_data = mnar`)"
        if result["pipeline_missing_data"] == "mnar"
        else "this run's data is complete (`missing_data = none`): the comparison "
        "simulates the gaps"
    )
    lines = [
        "",
        "## When data is missing",
        "",
        "In a real course the enrolment survey (stress, device), the placement check "
        "(prerequisite mastery) and weekly quizzes go missing, and more often for the "
        f"students they would show to be struggling; {pipeline_data}. "
        f"{who['any_missing']:.0%} of students have a gap at the prediction week: "
        f"{ses['low']:.0%} of the lowest SES third against {ses['high']:.0%} of the highest, "
        f"{fg['1']:.0%} of first-generation students against {fg['0']:.0%} of the others. "
        f"{who['at_risk_rate']['missing']:.0%} of the students with a gap are at risk, against "
        f"{who['at_risk_rate']['complete']:.0%} of the others. A skipped quiz also flatters "
        f"the quiz average: +{infl['all']:.2f} points on average, +{infl['at_risk']:.2f} for "
        "at-risk students.",
        "",
        "Each model trained four ways and scored on the same "
        f"{result['n_test']} test students ({result['n_test_with_missing_record']} with a "
        "gap). Recall, flag rate and bias are for the students with a gap, each model at "
        "its own threshold. Bias: mean predicted minus mean true P(mastery) (+ = too "
        "optimistic). * marks a ROC-AUC significantly different from the pipeline default "
        "(DeLong, Holm-adjusted per model).",
        "",
        "| Model | Strategy | ROC-AUC | At-risk recall (gap) | Flag rate (gap) | Bias (gap) |",
        "|---|---|---|---|---|---|",
    ]
    for name, rows in result["models"].items():
        for strategy, r in rows.items():
            g = r["with_missing_record"]
            vs = r.get("vs_indicators")
            star = "*" if vs and vs["p_holm"] < 0.05 else ""
            lo, hi = r["roc_auc_ci"]
            blo, bhi = g["bias_ci"]
            lines.append(
                f"| {name} | {strategy} | {r['roc_auc']:.3f}{star} [{lo:.3f}, {hi:.3f}] | "
                f"{g['at_risk_recall']:.3f} | {g['flag_rate']:.3f} | "
                f"{g['bias']:+.3f} [{blo:+.3f}, {bhi:+.3f}] |"
            )
    lines += [
        "",
        "Strategies: "
        + "; ".join(f"**{s}**: {label}" for s, label in result["strategies"].items())
        + f". The drop models learn from the {result['n_train_complete_records']} training "
        "students with complete records.",
        "",
        "Plot: `figures/missing.png`.",
    ]
    return lines + _report_missing_equity(result.get("equity"))


def _points(estimate: dict[str, Any] | None, signed: bool = False) -> str:
    """A share, or a change in one, in points: ``12.3 [11.0, 13.6]``."""
    if estimate is None:
        return "—"
    form = "{:+.1f}" if signed else "{:.1f}"
    text = form.format(100 * estimate["mean"])
    if "interval" in estimate:
        lower, upper = (form.format(100 * v) for v in estimate["interval"])
        text += f" [{lower}, {upper}]"
    return text


def _report_missing_equity(result: dict[str, Any] | None) -> list[str]:
    """Whether missing records treat groups alike, and how far that stretches."""
    if not result:
        return []
    usual = next(s for s in result["students"] if s["strength"] == 1.0)
    lines = [
        "",
        "### Do missing records treat groups alike?",
        "",
        f"The models of the fairness audit, trained on {result['courses']} fresh courses of "
        f"{result['n_train']} students and judged on {result['n_fresh']} others, of whom "
        f"{usual['share_missing']:.0%} have a gap. In percent, with "
        f"{result['ci_level']:.0%} t intervals over the courses. Change: from every record "
        "there to a gap filled and flagged. The flag's share: what the was-missing flags add to "
        "the median fill alone.",
        "",
        "| Model | Students with a missing record | Flagged without need, were it there | Change "
        "| The flag's share | Missed support, were it there | Change | The flag's share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        before = m["harms"]["complete"]["missing"]
        gaps, flags = (m["changes"][k]["missing"] for k in ("gaps", "flags"))
        for who in before:
            told = result["differences"].get(who)
            cells = [
                cell
                for harm in ("stigma", "missed_support")
                for cell in (
                    _points(before[who][harm], signed=told is not None),
                    _points(gaps[who][harm], signed=True),
                    _points(flags[who][harm], signed=True),
                )
            ]
            lines.append(f"| {name} | {told or who} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Real records never tell how strongly a gap depends on the value that is missing. The same "
        "with gaps that do not depend on it (0), as above (1) and twice as strongly (2), and as "
        "many of them. Mean harm: the average of missed support and needless flags.",
        "",
        "| Model | Strength | Mean harm: every record | fill and flag | fill only | complete "
        "records only | Flagged without need, record missing: every record | fill and flag |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        rows = {(r["strength"], r["strategy"]): r for r in m["strengths"]}
        for s in dict.fromkeys(strength for strength, _ in rows):
            harm = [
                _points(rows[s, k]["mean_harm"])
                for k in ("complete", "indicators", "impute", "drop")
            ]
            flagged = [_points(rows[s, k]["stigma_missing"]) for k in ("complete", "indicators")]
            lines.append(f"| {name} | {s:g} | " + " | ".join(harm + flagged) + " |")
    return lines


def _report_conformal(metrics: dict[str, Any], model_names: list[str]) -> list[str]:
    """The report section on prediction sets and the refer-to-a-human band."""
    rows = [n for n in model_names if "conformal" in metrics[n]]
    if not rows:
        return []
    level = 1.0 - metrics[rows[0]]["conformal"]["rule"]["alpha"]
    lines = [
        "",
        "## When to refer to a human",
        "",
        f"Conformal prediction sets at {level:.0%} for each outcome (class-conditional, "
        "calibrated on out-of-fold training predictions). A student whose set holds both "
        "outcomes falls in the band below: the model cannot tell at this level, so an "
        "advisor should decide. Coverage is measured on the test set.",
        "",
        "| Model | Refer band (P(mastery)) | Referred | Coverage, at risk | Coverage, on track "
        "| Accuracy when decided |",
        "|---|---|---|---|---|---|",
    ]
    for name in rows:
        c = metrics[name]["conformal"]
        band = c["rule"]["band"]
        band_txt = f"{band[0]:.2f}–{band[1]:.2f}" if band else "none"
        lines.append(
            f"| {name} | {band_txt} | {_with_ci(c, 'refer_rate')} | "
            f"{_with_ci(c, 'coverage_at_risk')} | {_with_ci(c, 'coverage_on_track')} | "
            f"{_with_ci(c, 'decided_accuracy')} |"
        )
    outside = [n for n in rows if not metrics[n]["conformal"].get("threshold_in_band", True)]
    lines.append("")
    if outside:
        lines.append(
            f"The flag threshold lies outside the band for {', '.join(outside)}: some students "
            "whose set is a single outcome are flagged the other way."
        )
    else:
        lines.append(
            "Every model's flag threshold lies inside its band, so a set with a single "
            "outcome always agrees with the flag."
        )
    alphas = [r["alpha"] for r in metrics[rows[0]]["conformal"]["by_alpha"]]
    lines += [
        "",
        "Share of students referred at each level. Lower confidence narrows the band; once "
        "it closes, students between the two cut-offs get an empty set (neither outcome is "
        "typical enough) and are referred too.",
        "",
        "| Model | " + " | ".join(f"{1 - a:.0%}" for a in alphas) + " |",
        "|---" * (1 + len(alphas)) + "|",
    ]
    for name in rows:
        cells = [f"{r['refer_rate']:.0%}" for r in metrics[name]["conformal"]["by_alpha"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _report_glass_box(metrics: dict[str, Any], model_names: list[str]) -> list[str]:
    """The report section on the glass boxes: the head-to-head test and what they contain."""
    hh = metrics.get("glass_vs_black")
    boxes = [n for n in model_names if "glass_box" in metrics[n]]
    if not hh and not boxes:
        return []
    lines = ["", "## Glass box or black box?", ""]
    if hh:
        g, b = hh["glass_box"], hh["black_box"]
        lo, hi = hh["difference_lower"], hh["difference_upper"]
        if lo > 0:
            verdict = f"{g} is ahead."
        elif hi < 0:
            verdict = f"{b} is ahead: here the black box buys accuracy."
        else:
            verdict = (
                "The interval includes zero: on this data the glass box gives up no "
                "measurable accuracy (Rudin, 2019)."
            )
        lines += [
            f"Glass boxes ({', '.join(hh['glass_box_models'])}) can be read in full; black "
            f"boxes ({', '.join(hh['black_box_models'])}) only through their explanations. "
            "The best of each kind, chosen on out-of-fold training ROC-AUC, never on the test "
            f"set: **{g}** against **{b}**. Test ROC-AUC difference "
            f"{_fmt(hh['difference'])} [{_fmt(lo)}, {_fmt(hi)}], DeLong p = "
            f"{_fmt(hh['p_value'], 4)}. {verdict}",
        ]
    for name in boxes:
        gb = metrics[name]["glass_box"]
        if gb["kind"] == "PointsScorecard":
            lines += [
                "",
                f"### {name}: the points scorecard",
                "",
                "Add up a student's risk points. Bins with no points are left out.",
                "",
                "| Feature | Range | Points |",
                "|---|---|---|",
            ]
            lines += [
                f"| {r['feature']} | {r['range']} | {r['points']} |"
                for r in gb["points"]
                if r["points"]
            ]
            if gb.get("flag_at_points") is not None:
                lines += ["", f"Flag a student at **{gb['flag_at_points']} points or more**."]
            by_total = " · ".join(
                f"{r['total']}: {r['p_mastery']:.2f}" for r in gb["p_mastery_by_total"]
            )
            lines += ["", f"P(mastery) by total points: {by_total}."]
        elif gb["kind"] == "SparseGAM":
            used = gb["features_used"]
            lines += [
                "",
                f"### {name}: sparse GAM",
                "",
                f"Uses {len(used)} of {len(FEATURE_COLUMNS)} features: {', '.join(used)}. "
                f"Its shape functions are in `explanations/{name}_shape_functions.png`.",
            ]
        else:
            terms = sorted(gb["terms"], key=lambda t: -t["importance"])
            pairs = [" × ".join(t["features"]) for t in gb["terms"] if len(t["features"]) == 2]
            top = ", ".join(" × ".join(t["features"]) for t in terms[:5])
            lines += [
                "",
                f"### {name}: Explainable Boosting Machine",
                "",
                f"Largest terms (mean absolute contribution): {top}. "
                f"Pairwise terms: {', '.join(pairs) if pairs else 'none'}.",
            ]
    return lines


FAIR_GAPS = ("disparate_impact_ratio", "equal_opportunity_gap", "demographic_parity_gap")


def _with_interval(value: float, ci: list[float] | None, digits: int = 3) -> str:
    text = _fmt(value, digits)
    return f"{text} [{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]" if ci else text


def _report_leaderboard(
    metrics: dict[str, Any], fairness: dict[str, Any], benchmarks: dict[str, Any]
) -> list[str]:
    """Every dataset's board, the glass box against the black box on each, and the sources."""
    datasets = benchmarks.get("datasets", {})
    if not datasets:
        return []
    boards = leaderboard(metrics, fairness, benchmarks)
    lines = [
        "",
        "## Leaderboard",
        "",
        "The same models, hyperparameters, calibration and decision policy on every dataset, "
        "best ROC-AUC first. *Fairness*: on how many audit axes a model passes, fails or stays "
        "undecided, by the rules above.",
    ]
    for b in boards:
        before = b["at_risk_rate_train"]
        trained_on = (
            f"{b['n_train']} trained on"
            if before is None
            else (f"{before:.1%} of the {b['n_train']} trained on")
        )
        lines += [
            "",
            f"### {b['title']}: {b['label'][0].lower()}{b['label'][1:]}",
            "",
            f"At risk: {b['at_risk']} ({b['at_risk_rate']:.1%} of {b['n_test']} students "
            f"tested; {trained_on}). {b['design']}.",
            "",
            "| Model | Kind | ROC-AUC | At-risk PR-AUC | At-risk recall | At-risk precision "
            "| ECE | Fairness |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in b["rows"]:
            cells = " | ".join(
                _with_interval(r["metrics"][k], r["confidence_intervals"].get(k))
                for k in (
                    "roc_auc",
                    "at_risk_pr_auc",
                    "at_risk_recall",
                    "at_risk_precision",
                    "ece",
                )
            )
            kind = "glass box" if r["glass_box"] else "black box"
            lines.append(
                f"| {r['model']} | {kind} | {cells} | "
                f"{', '.join(f'{n} {k}' for k, n in r['fairness'].items() if n)} |"
            )
    tested = [b for b in boards if b["glass_vs_black"]]
    if tested:
        lines += [
            "",
            "### Glass box against black box, on every dataset",
            "",
            "The best of each kind, picked on training data only. p-values are Holm-adjusted "
            "across a dataset's prediction points; the simulated course has one.",
            "",
            "| Dataset | Prediction point | Glass box | Black box | ROC-AUC difference | p | "
            "Holm p |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in tested:
            t = b["glass_vs_black"]
            ci = [t["difference_lower"], t["difference_upper"]]
            lines.append(
                f"| {b['title']} | {b['label']} | {t['glass_box']} | {t['black_box']} | "
                f"{_with_interval(t['difference'], ci)} | {_fmt(t['p_value'], 4)} | "
                f"{_fmt(t.get('p_holm', t['p_value']), 4)} |"
            )
    for info in datasets.values():
        lines += _report_same_students(info)
    lines += ["", "### Datasets", ""]
    for info in datasets.values():
        if info["status"] == "evaluated":
            source = f" {info['citation']} Licence: {info['licence']}." if info["citation"] else ""
            lines.append(f"- **{info['title']}**: {info['summary']}{source}")
            lines += [f"  - {note}" for note in info["notes"]]
        else:
            lines.append(f"- **{info['title']}**: not evaluated (`{info['how_to_get']}`).")
    return lines


def _report_same_students(info: dict[str, Any]) -> list[str]:
    """How much later predictions help, on the students present at every point."""
    same = info.get("same_students")
    if not same:
        return []
    labels = {p["key"]: p["label"] for p in info["points"]}
    keys = [p["key"] for p in info["points"]]
    lines = [
        "",
        f"### {info['title']}: how early?",
        "",
        f"The tables above are about whoever was enrolled at each point. Here every column is "
        f"about the same {same['n']} students, those present at all of them "
        f"({same['at_risk_rate']:.1%} at risk).",
        "",
        "| Model | " + " | ".join(labels[k] for k in keys) + " | Gain, first to last |",
        "|---" * (len(keys) + 2) + "|",
    ]
    for name, m in same["models"].items():
        cells = " | ".join(_with_interval(m["roc_auc"][k], m["roc_auc_ci"][k]) for k in keys)
        lines.append(f"| {name} | {cells} | {_with_interval(m['gain'], m['gain_ci'])} |")
    return lines


def stage_report(cfg: Settings) -> Path:
    """A Markdown summary of metrics.json and fairness.json → report.md."""
    svc = XaiService(cfg)
    metrics, fairness = svc.metrics(), svc.fairness_report()
    if not metrics:
        raise FileNotFoundError(
            f"No metrics under {cfg.metrics_dir}. Run the evaluate stage first."
        )

    split = metrics.get("split", {})
    ev = metrics.get("evaluation", {})
    level = ev.get("ci_level")
    lines = [
        "# XAI-ED run report",
        "",
        f"Students: {split.get('n_train', '?')} train / {split.get('n_test', '?')} test / "
        f"{split.get('n_audit', 0)} audit "
        f"(split seed {split.get('seed', '?')}, data sha256 `{str(split.get('data_sha256', ''))[:12]}`).",
        "",
        _report_policy_line(ev)
        if ev
        else f"Each threshold targets at-risk recall {metrics.get('target_at_risk_recall')}.",
    ]
    if ev.get("prediction_week"):
        lines += ["", _report_week_line(ev)]
    records = _report_records_line(ev)
    if records:
        lines += ["", records]
    if level:
        lines += [
            "",
            f"Brackets: {level:.0%} confidence intervals ({ev.get('ci_method')}). A resample "
            "repeats students, which makes calibration error (ECE) look larger, so its interval "
            "sits high and can lie wholly above the estimate.",
        ]
    lines += [
        "",
        "## Test metrics",
        "",
        "| Model | Threshold | At-risk recall | At-risk precision | ROC-AUC | ECE | CV ROC-AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    model_names = [
        k for k, v in metrics.items() if k != "truth" and isinstance(v, dict) and "metrics" in v
    ]
    for name in model_names:
        r = metrics[name]
        thr = r.get("calibration", {}).get("threshold", r["metrics"].get("threshold"))
        cv = r.get("cross_validation", {}).get("roc_auc", {})
        cv_txt = f"{_fmt(cv.get('mean'))} ± {_fmt(cv.get('std'))}" if cv else "—"
        lines.append(
            f"| {name} | {_fmt(thr)} | {_with_ci(r, 'at_risk_recall')} | "
            f"{_with_ci(r, 'at_risk_precision')} | {_with_ci(r, 'roc_auc')} | "
            f"{_with_ci(r, 'ece')} | {cv_txt} |"
        )

    lines += _report_truth(metrics, model_names)
    lines += _report_nested(svc.nested_cv())
    lines += _report_quality(svc.explanation_quality())
    lines += _report_checks(svc.explanation_checks())
    lines += _report_confidence(svc.explanation_confidence())
    lines += _report_methods(svc.explanation_methods())
    lines += _report_timeline(svc.timeline())
    lines += _report_missing(svc.missing_data())
    lines += _report_glass_box(metrics, model_names)
    lines += _report_conformal(metrics, model_names)

    decided = [n for n in model_names if metrics[n].get("decision", {}).get("alternatives")]
    if decided:
        lines += [
            "",
            "## Operating points",
            "",
            "Each policy's threshold is chosen on training data; the columns after it are test "
            "results. The implied cost ratio is how many unneeded outreaches one missed at-risk "
            "student must be worth for the threshold to be the best choice.",
            "",
            "| Model | Policy | Threshold | Implied cost ratio | Flag rate | At-risk recall | "
            "At-risk precision | Cost per student |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name in decided:
            d = metrics[name]["decision"]
            for policy, alt in d["alternatives"].items():
                active = " (active)" if policy == d.get("policy") else ""
                lines.append(
                    f"| {name} | {policy}{active} | {_fmt(alt['threshold'])} | "
                    f"{_fmt(alt['implied_cost_ratio'], 2)} | {_fmt(alt['flag_rate'])} | "
                    f"{_fmt(alt['at_risk_recall'])} | {_fmt(alt['at_risk_precision'])} | "
                    f"{_fmt(alt['expected_cost'])} |"
                )

    capacities = ev.get("capacity_report", [])
    if capacities and model_names:
        keys = [f"{round(f * 100):g}" for f in capacities]
        lines += [
            "",
            "## At a fixed advisor capacity",
            "",
            "Precision and recall when advisors can reach only the highest-risk k% of students.",
            "",
            "| Model | " + " | ".join(f"Precision@{k}% | Recall@{k}%" for k in keys) + " |",
            "|---" * (1 + 2 * len(keys)) + "|",
        ]
        for name in model_names:
            cells = []
            for k in keys:
                cells += [
                    _with_ci(metrics[name], f"precision_at_{k}"),
                    _with_ci(metrics[name], f"recall_at_{k}"),
                ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    dc = metrics.get("decision_curve", {})
    if dc and any("decision_curve" in metrics[n] for n in model_names):
        lines += [
            "",
            "## Decision curves",
            "",
            "Risk thresholds at which acting on the model has more net benefit than reaching "
            "out to every student or to none (Vickers & Elkin, 2006).",
            "",
            "| Model | Useful risk-threshold range |",
            "|---|---|",
        ]
        for name in model_names:
            if "decision_curve" in metrics[name]:
                span = _useful_range(
                    metrics[name]["decision_curve"], dc["flag_all"], dc["risk_thresholds"]
                )
                lines.append(f"| {name} | {span} |")

    if metrics.get("auc_tests"):
        lines += [
            "",
            "## Do the models differ?",
            "",
            "ROC-AUC differences by DeLong's test. p-values are Holm-adjusted within each table.",
            "",
            "| Model A | Model B | AUC difference | p-value | Holm p-value |",
            "|---|---|---|---|---|",
        ]
        for t in metrics["auc_tests"]:
            lines.append(
                f"| {t['model_a']} | {t['model_b']} | {_fmt(t['difference'])} "
                f"[{_fmt(t['difference_lower'])}, {_fmt(t['difference_upper'])}] | "
                f"{_fmt(t['p_value'], 4)} | {_fmt(t['p_holm'], 4)} |"
            )
    if metrics.get("mcnemar_tests"):
        rate = ev.get("matched_flag_rate")
        rate_txt = f"{rate:.1%} of students" if isinstance(rate, float) else "the same share"
        lines += [
            "",
            f"Who gets flagged: exact McNemar tests with each model flagging {rate_txt}, "
            "highest risk first. n01: A wrong where B is right; n10: the reverse.",
            "",
            "| Model A | Model B | n01 | n10 | p-value | Holm p-value |",
            "|---|---|---|---|---|---|",
        ]
        for mc in metrics["mcnemar_tests"]:
            lines.append(
                f"| {mc['model_a']} | {mc['model_b']} | {mc.get('n01', '—')} | "
                f"{mc.get('n10', '—')} | {_fmt(mc.get('p_value'), 4)} | "
                f"{_fmt(mc.get('p_holm'), 4)} |"
            )

    if fairness.get("models"):
        tol = fairness.get("tolerances", {})
        on = fairness.get("evaluated_on", {})
        lines += [
            "",
            "## Fairness",
            "",
            f"Measured on the {on.get('n')} audit students, whom no model, threshold or "
            "comparison above has seen."
            if on.get("set") == "audit"
            else "Measured on the test students (there is no audit set).",
            "",
            f"Pass rules: disparate impact ≥ {tol.get('disparate_impact_min')}, "
            f"equal-opportunity gap ≤ {tol.get('equal_opportunity_max_gap')}, "
            f"demographic-parity gap ≤ {tol.get('demographic_parity_max_gap')}. "
            "A model passes when it clearly keeps all three and fails when it clearly breaks "
            "one. *Undecided*: an interval holds the limit itself, or lies on the other side of it "
            "from the estimate, so another group of students of this size could change the verdict. A gap cannot be negative and chance only "
            "widens it, so its interval leans upward: it does not reach zero, and with several "
            "groups it can lie above the estimate.",
            "",
            "| Model | Group | Disparate impact | EO gap | DP gap | Passes |",
            "|---|---|---|---|---|---|",
        ]
        words = {"pass": "yes", "fail": "**no**", "undecided": "undecided"}
        for name, groups in fairness["models"].items():
            for col, r in groups.items():
                ok = words[verdict({**r, "tolerances": tol})]
                gaps = " | ".join(
                    _with_interval(r[k], r.get("confidence_intervals", {}).get(k))
                    for k in FAIR_GAPS
                )
                lines.append(f"| {name} | {col} | {gaps} | {ok} |")

    benchmarks = svc.benchmarks()
    lines += report_equity(svc.equity(), benchmarks)
    lines += report_advice(svc.advice())
    lines += report_privacy(svc.privacy())
    lines += _report_leaderboard(metrics, fairness, benchmarks)
    figure = cfg.outputs_dir / "figures" / "leaderboard.png"
    boards = leaderboard(metrics, fairness, benchmarks)
    if len(boards) > 1:
        plot_leaderboard(boards, figure)
    else:  # no public dataset here: one panel would repeat the test metrics
        figure.unlink(missing_ok=True)

    path = cfg.outputs_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("report_written", extra={"path": str(path)})
    return path


# ── Whole pipeline ────────────────────────────────────────────────────────────


def stage_timeline(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    How early can we predict? Every model refitted at every week of the window
    (``xai_ed.timeline``) → metrics/timeline.json and figures/timeline.png. Skipped, and
    any earlier result removed, when it is switched off or there are no weekly records
    that add up to the dataset.
    """
    out_path = cfg.metrics_dir / "timeline.json"
    reason = None
    if not cfg.run_timeline:
        reason = "switched off (run_timeline = false)"
    elif not cfg.weekly_path.exists():
        reason = f"no weekly records at {cfg.weekly_path}"
    if reason is None:
        df = load_frame(cfg.dataset_path)
        weekly = load_weekly(cfg.weekly_path)
        if not weekly_matches(df, weekly, cfg.prediction_week):
            reason = "the weekly records do not add up to the dataset; regenerate the data"
    if reason is not None:
        logger.info("timeline_skipped", extra={"reason": reason})
        out_path.unlink(missing_ok=True)
        return None

    models = models if models is not None else _trained_models(cfg)
    split = load_split(cfg.splits_path)
    result = run_timeline(
        cfg,
        df,
        weekly,
        split.train_ids,
        split.test_ids,
        {n: t.pipeline for n, t in models.items()},
    )
    save_metrics(result, out_path)
    plot_timeline(result, cfg.outputs_dir / "figures" / "timeline.png")
    logger.info("timeline_written", extra={"path": str(out_path)})
    return result


def stage_nested(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    Is tuning worth it? Nested cross-validation on the training students
    (``xai_ed.tuning``) → metrics/nested_cv.json and figures/nested_cv.png. Skipped, and
    any earlier result removed, when it is switched off or Optuna is not installed.
    ``models`` only gives the names: every model is fitted anew inside the folds.
    """
    out_path = cfg.metrics_dir / "nested_cv.json"
    if not cfg.run_nested or not optuna_available():
        if cfg.run_nested:
            logger.warning(
                "nested_cv_skipped",
                extra={"reason": "Optuna is not installed (pip install 'xai-ed[tuning]')"},
            )
        else:
            logger.info("nested_cv_skipped", extra={"reason": "switched off (run_nested = false)"})
        out_path.unlink(missing_ok=True)
        return None

    train_df, _ = _frames(cfg)
    result = run_nested_cv(cfg, train_df, list(models if models is not None else cfg.models))
    save_metrics(result, out_path)
    plot_nested_cv(result, cfg.outputs_dir / "figures" / "nested_cv.png")
    logger.info("nested_cv_written", extra={"path": str(out_path)})
    return result


def stage_missing(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    What do records missing not at random cost? Every model trained four ways
    (``xai_ed.missing_data``), and whether the gaps treat groups alike
    (``xai_ed.missing_equity``) → metrics/missing.json and figures/missing.png. Skipped,
    and any earlier result removed, when it is switched off, for the legacy simulator, or
    when the dataset on disk is not the one the settings generate.
    """
    out_path = cfg.metrics_dir / "missing.json"
    reason = None
    if not cfg.run_missing:
        reason = "switched off (run_missing = false)"
    elif cfg.scenario == "legacy":
        reason = "the legacy simulator has no records to go missing"
    elif not cfg.dataset_path.exists():
        reason = f"no dataset at {cfg.dataset_path}"
    else:
        complete, observed = simulate_both(cfg)
        expected = complete if cfg.missing_data == "none" else observed
        on_disk = load_frame(cfg.dataset_path)
        same = expected.index.equals(on_disk.index) and np.allclose(
            expected[FEATURE_COLUMNS].to_numpy(float),
            on_disk[FEATURE_COLUMNS].to_numpy(float),
            equal_nan=True,
        )
        if not same:
            reason = "the dataset is not the one the settings generate; regenerate the data"
    if reason is not None:
        logger.info("missing_data_skipped", extra={"reason": reason})
        out_path.unlink(missing_ok=True)
        return None

    models = models if models is not None else _trained_models(cfg)
    split = load_split(cfg.splits_path)
    result = run_missing_data(
        cfg, split.train_ids, split.test_ids, {n: t.pipeline for n, t in models.items()}
    )
    if cfg.run_equity:
        result["equity"] = run_missing_equity(cfg, list(models), len(split.train_ids))
    save_metrics(result, out_path)
    plot_missing_data(result, cfg.outputs_dir / "figures" / "missing.png")
    logger.info("missing_data_written", extra={"path": str(out_path)})
    return result


def _known_course(cfg: Settings, models: dict[str, TrainedModel]) -> Course | str:
    """
    The main dataset as a simulated course whose truth is known; or why it is not known. The
    true effects are those of the whole window's complete records, as the current simulator
    draws them.
    """
    if cfg.scenario == "legacy":
        return "the legacy simulator does not return true effects"
    if cfg.prediction_week != WINDOW_WEEKS or cfg.missing_data != "none":
        return "the true effects are those of complete records of the whole window"
    cohort = sample(cfg.n_students, cfg.data_seed, cfg.scenario)
    on_disk = load_frame(cfg.dataset_path)
    cohort.index = pd.Index(make_student_ids(len(cohort)), name=on_disk.index.name)
    if not cohort.index.equals(on_disk.index) or not np.allclose(
        cohort[FEATURE_COLUMNS].to_numpy(float), on_disk[FEATURE_COLUMNS].to_numpy(float)
    ):
        return "the dataset is not the one the settings generate; regenerate the data"
    split = load_split(cfg.splits_path)
    return Course(
        cohort=cohort,
        train=cohort.index.get_indexer(pd.Index(split.train_ids)),
        test=cohort.index.get_indexer(pd.Index(split.test_ids)),
        seed=cfg.data_seed,
        scenario=cfg.scenario,
        # Every model drew the same background students, so one truth serves them all
        background=next(iter(models.values())).pipeline.background_,
    )


def stage_quality(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    Are the explanations and the advice right? Both scored against the simulator's truth
    (``xai_ed.quality``) → metrics/explanation_quality.json and
    figures/explanation_quality.png. Skipped, and any earlier result removed, when it is
    switched off or the dataset has no such truth: the true effects are those of the whole
    window's complete records, as the current simulator draws them.
    """
    out_path = cfg.metrics_dir / "explanation_quality.json"
    figure = cfg.outputs_dir / "figures" / "explanation_quality.png"
    course: Course | str = "switched off (run_quality = false)"
    if cfg.run_quality:
        models = models if models is not None else _trained_models(cfg)
        course = _known_course(cfg, models)
    if isinstance(course, str):
        logger.info("quality_skipped", extra={"reason": course})
        out_path.unlink(missing_ok=True)
        figure.unlink(missing_ok=True)
        return None

    assert models is not None
    calibrated = {n: t.pipeline for n, t in models.items()}
    searched = XaiService(cfg).nested_cv().get("models", {})
    tuned = {n: searched[n]["search_on_all"]["params"] for n in calibrated if n in searched}
    result = run_quality(cfg, course, calibrated, _lime_weights(cfg, course, calibrated), tuned)
    save_metrics(result, out_path)
    plot_quality(result, figure)
    logger.info("quality_written", extra={"path": str(out_path)})
    return result


def stage_checks(cfg: Settings) -> dict[str, Any] | None:
    """
    Do explanations hold up where nobody knows the truth? (``xai_ed.explanation_checks``)
    On the main dataset and every downloaded benchmark dataset → metrics/explanation_checks.json
    and figures/explanation_checks.png. Every model is fitted anew. Skipped, and any earlier
    result removed, when it is switched off.
    """
    out_path = cfg.metrics_dir / "explanation_checks.json"
    figure = cfg.outputs_dir / "figures" / "explanation_checks.png"
    if not cfg.run_checks:
        logger.info("checks_skipped", extra={"reason": "switched off (run_checks = false)"})
        out_path.unlink(missing_ok=True)
        figure.unlink(missing_ok=True)
        return None
    train_df, test_df = _frames(cfg)
    fold = Fold(
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
        test_df[TARGET_COLUMN],
    )
    spec = synthetic.SPEC
    datasets = {
        spec.key: CheckedDataset(
            title=spec.title,
            point=f"End of week {cfg.prediction_week}",
            folds=(fold,),
            labels={f.name: f.label for f in spec.features},
        )
    }
    if cfg.run_benchmarks and pandera_available():
        datasets |= benchmark_data(cfg)
    searched = XaiService(cfg).nested_cv().get("models", {})
    tuned = {n: m["search_on_all"]["params"] for n, m in searched.items()}
    result = run_checks(cfg, datasets, (len(train_df), len(test_df)), tuned)
    save_metrics(result, out_path)
    plot_checks(result, figure)
    logger.info("checks_written", extra={"path": str(out_path)})
    return result


def stage_confidence(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    How sure is each student's explanation? (``xai_ed.confidence``) → a range for every SHAP
    value in explanations/{model}_shap_confidence.parquet, and a test of the ranges in
    metrics/explanation_confidence.json. Skipped, and any earlier result removed, when it is
    switched off.
    """
    out_path = cfg.metrics_dir / "explanation_confidence.json"
    earlier = [confidence_store_path(cfg.explanations_dir, name) for name in ALL_MODELS]
    if not cfg.run_confidence:
        logger.info("confidence_skipped", extra={"reason": "switched off"})
        for path in (out_path, *earlier):
            path.unlink(missing_ok=True)
        return None
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    stores, result = run_confidence(
        cfg,
        {n: t.pipeline for n, t in models.items()},
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
    )
    cfg.explanations_dir.mkdir(parents=True, exist_ok=True)
    for path in earlier:  # never leave the ranges of a model that is gone
        path.unlink(missing_ok=True)
    for name, store in stores.items():
        path = confidence_store_path(cfg.explanations_dir, name)
        store.reset_index().to_parquet(path, index=False)
    save_metrics(result, out_path)
    logger.info("confidence_written", extra={"path": str(out_path)})
    return result


def stage_methods(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    Rules, a small tree, effect curves, related features and similar students
    (``xai_ed.methods``) → metrics/explanation_methods.json and figures/effect_curves.png,
    compared with the truth where it is known. Skipped, and any earlier result removed, when
    it is switched off.
    """
    out_path = cfg.metrics_dir / "explanation_methods.json"
    figure = cfg.outputs_dir / "figures" / "effect_curves.png"
    if not cfg.run_methods:
        logger.info("methods_skipped", extra={"reason": "switched off"})
        out_path.unlink(missing_ok=True)
        figure.unlink(missing_ok=True)
        return None
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    course = _known_course(cfg, models)
    if isinstance(course, str):
        logger.info("methods_without_truth", extra={"reason": course})
    result = run_methods(
        cfg,
        {n: t.pipeline for n, t in models.items()},
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
        None if isinstance(course, str) else course,
    )
    save_metrics(result, out_path)
    plot_effect_curves(result, figure)
    logger.info("methods_written", extra={"path": str(out_path)})
    return result


def _audit_frame(cfg: Settings) -> pd.DataFrame:
    """The audit students; the test students when there are none."""
    audit = load_audit_frame(cfg.dataset_path, cfg.splits_path)
    return audit if audit is not None else _frames(cfg)[1]


def stage_equity(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    Missed support and needless flags by group, where the gaps come from and what narrows
    them (``xai_ed.equity_audit``) → metrics/equity.json and figures/fairness_tradeoff.png.
    Skipped, and any earlier result removed, when it is switched off.
    """
    out_path = cfg.metrics_dir / "equity.json"
    figure = cfg.outputs_dir / "figures" / "fairness_tradeoff.png"
    if not cfg.run_equity:
        logger.info("equity_skipped", extra={"reason": "switched off"})
        out_path.unlink(missing_ok=True)
        figure.unlink(missing_ok=True)
        return None
    models = models if models is not None else _trained_models(cfg)
    course = _known_course(cfg, models)
    if isinstance(course, str):
        logger.info("equity_without_truth", extra={"reason": course})
    result = run_equity(
        cfg,
        {n: t.pipeline for n, t in models.items()},
        _frames(cfg)[0],
        _audit_frame(cfg),
        simulated=not isinstance(course, str),
    )
    save_metrics(result, out_path)
    plot_equity(result, figure)
    logger.info("equity_written", extra={"path": str(out_path)})
    return result


def stage_advice(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    Least-effort advice that holds up (``xai_ed.recourse_audit``) → one
    explanations/{model}_advice.json per model for the flagged test students, and
    metrics/advice.json: what such advice is worth and whom it burdens. Skipped, and any
    earlier result removed, when it is switched off.
    """
    out_path = cfg.metrics_dir / "advice.json"
    earlier = [advice_path(cfg.explanations_dir, name) for name in ALL_MODELS]
    if not cfg.run_advice:
        logger.info("advice_skipped", extra={"reason": "switched off"})
        for path in (out_path, *earlier):
            path.unlink(missing_ok=True)
        return None
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    course = _known_course(cfg, models)
    if isinstance(course, str):
        logger.info("advice_without_truth", extra={"reason": course})
    result, advice = run_advice(
        cfg,
        {n: t.pipeline for n, t in models.items()},
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
        simulated=not isinstance(course, str),
    )
    for path in earlier:  # never leave the advice of a model that is gone
        path.unlink(missing_ok=True)
    for name, store in advice.items():
        # Not rounded: a target rounded down might no longer be enough
        advice_path(cfg.explanations_dir, name).write_text(json.dumps(store, indent=1) + "\n")
    save_metrics(result, out_path)
    logger.info("advice_written", extra={"path": str(out_path)})
    return result


def stage_privacy(
    cfg: Settings, models: dict[str, TrainedModel] | None = None
) -> dict[str, Any] | None:
    """
    What each model gives away about its students, and what a guarantee costs
    (``xai_ed.privacy``) → metrics/privacy.json. Skipped, and any earlier result removed,
    when it is switched off.
    """
    out_path = cfg.metrics_dir / "privacy.json"
    if not cfg.run_privacy:
        logger.info("privacy_skipped", extra={"reason": "switched off"})
        out_path.unlink(missing_ok=True)
        return None
    models = models if models is not None else _trained_models(cfg)
    train_df, test_df = _frames(cfg)
    result = run_privacy(
        cfg,
        {n: t.pipeline for n, t in models.items()},
        train_df,
        test_df,
        load_frame(cfg.dataset_path)[DEMOGRAPHIC_COLUMNS],
    )
    save_metrics(result, out_path)
    logger.info("privacy_written", extra={"path": str(out_path)})
    return result


def _lime_weights(
    cfg: Settings, course: Course, models: dict[str, CalibratedModel]
) -> dict[str, pd.DataFrame]:
    """The LIME weights the explain stage stored, for the models they were computed with."""
    out = {}
    for name, model in models.items():
        store = load_lime_store(lime_store_path(cfg.explanations_dir, name))
        if store is None or not store.index.isin(course.X_test.index).all():
            continue
        p = mastery_proba(model, course.X_test.loc[store.index])
        if np.allclose(p, store["p_mastery"].to_numpy(float), atol=1e-6):
            out[name] = store[FEATURE_COLUMNS]
    return out


def stage_benchmark(cfg: Settings) -> dict[str, Any] | None:
    """
    The models on public datasets (``xai_ed.benchmark``) → metrics/benchmarks.json.
    Nothing is downloaded here: a dataset that has not been fetched is listed as such.
    Skipped, and any earlier result removed, when it is switched off or pandera is not
    installed.
    """
    out_path = cfg.metrics_dir / "benchmarks.json"
    if not cfg.run_benchmarks or not pandera_available():
        if cfg.run_benchmarks:
            logger.warning(
                "benchmarks_skipped",
                extra={"reason": "pandera is not installed (pip install 'xai-ed[datasets]')"},
            )
        else:
            logger.info("benchmarks_skipped", extra={"reason": "switched off (run_benchmarks)"})
        out_path.unlink(missing_ok=True)
        return None
    result = run_benchmarks(cfg)
    save_metrics(result, out_path)
    logger.info("benchmarks_written", extra={"path": str(out_path)})
    return result


def run_all(cfg: Settings, regen_data: bool = False) -> dict[str, Any]:
    """Run every stage in order with ``cfg``; returns the contents of metrics.json."""
    stage_data(cfg, regen=regen_data)
    models = stage_train(cfg)
    stage_explain(cfg, models)
    results = stage_evaluate(cfg, models)
    stage_nested(cfg, models)
    stage_quality(cfg, models)
    stage_checks(cfg)
    stage_confidence(cfg, models)
    stage_methods(cfg, models)
    stage_timeline(cfg, models)
    stage_missing(cfg, models)
    stage_fairness(cfg, models)
    stage_equity(cfg, models)
    stage_advice(cfg, models)
    stage_privacy(cfg, models)
    stage_benchmark(cfg)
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
    "stage_advice",
    "stage_checks",
    "stage_confidence",
    "stage_data",
    "stage_equity",
    "stage_evaluate",
    "stage_explain",
    "stage_fairness",
    "stage_methods",
    "stage_privacy",
    "stage_quality",
    "stage_report",
    "stage_train",
]
