"""
pipeline.py — The full XAI-ED pipeline as an importable function.

``scripts/run_all.py`` is a thin command-line wrapper around ``run_pipeline``; the
tests call it directly on a small dataset.

Artifacts written under ``out_dir``:
    splits.json                               train/test student IDs (single source of truth)
    models/{model}.joblib                     calibrated models with their thresholds
    metrics/metrics.json                      test metrics, CV, McNemar
    explanations/{model}_shap_values.parquet  full SHAP vectors for every test student
    explanations/{model}_lime_values.parquet  LIME weights for a sample of test students
    explanations/{model}_*_summary.png        global plots
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from .config import (
    ALL_MODELS,
    DEFAULT_TARGET_AT_RISK_RECALL,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from .data_gen import generate_student_dataset
from .data_loader import file_sha256, load_frame, make_split, save_split
from .evaluate import compare_models_mcnemar, cross_validate_model, evaluate_binary, save_metrics
from .explain import explain_with_shap
from .train_model import build_calibrated_model, save_model, train


def run_pipeline(
    data_path: str | Path,
    out_dir: str | Path,
    models: Iterable[str] = ALL_MODELS,
    run_lime: bool = True,
    lime_n: int = 100,
    run_cv: bool = True,
    regen_data: bool = False,
    n_students: int = 3000,
    target_at_risk_recall: float = DEFAULT_TARGET_AT_RISK_RECALL,
    log: Callable[[str], None] = print,
) -> dict:
    data_path = Path(data_path)
    out_root = Path(out_dir)
    models_dir = out_root / "models"
    metrics_dir = out_root / "metrics"
    explanations_dir = out_root / "explanations"
    for d in (models_dir, metrics_dir, explanations_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ── Data and split ───────────────────────────────────────────────────────
    if regen_data or not data_path.exists():
        log("Generating synthetic dataset...")
        df = generate_student_dataset(n=n_students, seed=42)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
        log(f"  Saved {len(df)} rows -> {data_path}")

    log(f"Loading data from {data_path}...")
    df = load_frame(data_path)
    split = make_split(df, data_sha256=file_sha256(data_path))
    save_split(split, out_root / "splits.json")

    train_df, test_df = df.loc[split.train_ids], df.loc[split.test_ids]
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].astype(int)
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].astype(int)
    log(
        f"Train: {len(X_train)} | Test: {len(X_test)} | Mastery rate: "
        f"{df[TARGET_COLUMN].mean():.3f} | Split -> {out_root / 'splits.json'}"
    )

    trained_models = {}
    results: dict = {
        "split": {
            "n_train": len(split.train_ids),
            "n_test": len(split.test_ids),
            "seed": split.seed,
            "data_sha256": split.data_sha256,
        },
        "target_at_risk_recall": target_at_risk_recall,
    }

    for model_name in models:
        log(f"\n{'=' * 55}\n  MODEL: {model_name.upper()}\n{'=' * 55}")

        log("  Training (base model + Platt calibration + threshold)...")
        trained = train(model_name, X_train, y_train, target_at_risk_recall)
        model = trained.pipeline
        trained_models[model_name] = model
        save_model(trained, models_dir / f"{model_name}.joblib")
        log(f"  Threshold: flag at risk when P(mastery) < {model.threshold_:.3f}")

        metrics = evaluate_binary(model, X_test, y_test)
        log(
            f"  ROC-AUC={metrics['roc_auc']:.3f} | at-risk recall={metrics['at_risk_recall']:.3f} "
            f"| at-risk precision={metrics['at_risk_precision']:.3f} "
            f"| at-risk PR-AUC={metrics['at_risk_pr_auc']:.3f} | ECE={metrics['ece']:.3f}"
        )

        cv = {}
        if run_cv:
            log("  Running 5-fold cross-validation...")
            cv = cross_validate_model(
                model_factory=lambda mn=model_name: build_calibrated_model(mn, target_at_risk_recall),
                X=X_train,
                y=y_train,
            )
            log(
                f"  CV ROC-AUC: {cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f} | "
                f"CV at-risk recall: {cv['at_risk_recall']['mean']:.3f} ± {cv['at_risk_recall']['std']:.3f}"
            )

        log(f"  SHAP for all {len(X_test)} test students...")
        shap_info = explain_with_shap(
            trained_pipeline=model,
            X_explain=X_test,
            feature_names=FEATURE_COLUMNS,
            out_dir=explanations_dir,
            model_name=model_name,
        )
        log(f"  SHAP ({shap_info['explainer']}, {shap_info['output_space']}) -> {shap_info['shap_values_parquet']}")

        lime_info: dict = {}
        if run_lime:
            from .lime_explain import explain_with_lime

            log(f"  LIME for {min(lime_n, len(X_test))} test students...")
            lime_info = explain_with_lime(
                trained_pipeline=model,
                X_train=X_train.to_numpy(dtype=float),
                X_explain=X_test,
                feature_names=FEATURE_COLUMNS,
                out_dir=explanations_dir,
                model_name=model_name,
                max_local=lime_n,
            )
            lime_info.pop("mean_abs_weights", None)

        results[model_name] = {
            "metrics": metrics,
            "cross_validation": cv,
            "calibration": {
                "method": "Platt scaling on 5-fold out-of-fold scores",
                "score_space": model.score_space_,
                "platt_a": model.platt_a_,
                "platt_b": model.platt_b_,
                "threshold": model.threshold_,
                "out_of_fold": model.oof_summary_,
            },
            "artifacts": {**shap_info, **lime_info},
        }

    names = list(trained_models)
    if len(names) >= 2:
        log(f"\n{'=' * 55}\n  Pairwise McNemar tests (each model at its own threshold)\n{'=' * 55}")
        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                mc = compare_models_mcnemar(trained_models[a], trained_models[b], X_test, y_test)
                log(f"  {a} vs {b}: p={mc['p_value']:.4f}")
                pairs.append({"model_a": a, "model_b": b, **mc})
        results["mcnemar_tests"] = pairs

    save_metrics(results, metrics_dir / "metrics.json")
    log(f"\nDone. Metrics -> {metrics_dir / 'metrics.json'}")
    return results
