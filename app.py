"""
app.py — FastAPI REST API for XAI-ED.

Run with:
    uvicorn app:app --reload

Interactive docs at:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # run from a checkout without installing

from xai_ed.config import FEATURE_COLUMNS, MISSING_RECORDS, TARGET_COLUMN
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.evaluate import compare_models as compare_two_models
from xai_ed.evaluate import evaluate_binary
from xai_ed.fairness import compute_fairness_metrics
from xai_ed.lime_explain import lime_weights_for_row
from xai_ed.logs import configure_logging
from xai_ed.service import DataNotLoadedError, ModelNotFoundError, XaiService
from xai_ed.settings import Settings
from xai_ed.translator import summarize_shap_to_text

API_VERSION = "3.8.0"
logger = logging.getLogger("xai_ed.api")

# Settings used at startup; tests replace this with their own Settings object.
SETTINGS: Settings | None = None
SERVICE: XaiService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the read-only service (models, split, explanation stores) at startup."""
    global SERVICE
    cfg = SETTINGS if SETTINGS is not None else Settings()
    configure_logging(cfg.log_level, cfg.log_format)
    SERVICE = XaiService(cfg)
    SERVICE.models()
    logger.info(
        "api_started", extra={"models": SERVICE.model_names, "outputs": str(cfg.outputs_dir)}
    )
    yield
    SERVICE = None


def svc() -> XaiService:
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="Service not started.")
    return SERVICE


app = FastAPI(
    title="XAI-ED API",
    description=(
        "Explainable AI for Education — REST API for student performance "
        "prediction, SHAP/LIME explanations, counterfactuals, and fairness analysis."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(ModelNotFoundError)
async def _model_not_found(_: Request, exc: ModelNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": exc.args[0]})


@app.exception_handler(DataNotLoadedError)
async def _data_not_loaded(_: Request, exc: DataNotLoadedError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# ── Pydantic schemas ──────────────────────────────────────────────────────────


class StudentFeatures(BaseModel):
    """
    One student's features. Values that come from a record that can be missing (the
    enrolment survey, the placement check, the weekly quizzes) may be ``null`` when the
    record was not completed; they must still be sent, so a forgotten field is an error.
    Activity logs and attendance are recorded automatically and are never null.
    """

    study_time_min: float = Field(..., ge=0, le=900, examples=[250.0])
    practice_completion_rate: float = Field(..., ge=0, le=1, examples=[0.72])
    avg_quiz_score: float | None = Field(..., ge=0, le=100, examples=[75.0])
    quiz_attempts: int = Field(..., ge=0, le=25, examples=[5])
    hint_usage_rate: float = Field(..., ge=0, le=1, examples=[0.3])
    attendance_rate: float = Field(..., ge=0, le=1, examples=[0.88])
    days_since_last_activity: float = Field(..., ge=0, le=30, examples=[2.0])
    stress_index: float | None = Field(..., ge=0, le=1, examples=[0.4])
    prereq_mastery: float | None = Field(..., ge=0, le=1, examples=[0.65])
    device_reliability: float | None = Field(..., ge=0, le=1, examples=[0.9])

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame([self.model_dump()])
        nullable = [f for f in MISSING_RECORDS if f in df]
        df[nullable] = df[nullable].astype(float)  # null → NaN
        return df


class PredictRequest(BaseModel):
    model: str = Field("rf", examples=["rf"], description="One of: logreg, rf, xgb, lgbm")
    features: StudentFeatures


class ExplainSHAPRequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    features: StudentFeatures


class CounterfactualRequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    features: StudentFeatures


class LIMERequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    features: StudentFeatures
    num_samples: int = Field(300, ge=50, le=2000)


class FairnessRequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    group_col: str = Field(
        "gender", examples=["gender"], description="One of: gender, ses_index, first_gen"
    )


class CompareRequest(BaseModel):
    model_a: str = Field("rf", examples=["rf"])
    model_b: str = Field("logreg", examples=["logreg"])
    flag_rate: float | None = Field(
        None,
        gt=0,
        lt=1,
        description="Share of students each model flags for the McNemar test "
        "(default: the training at-risk rate, or XAI_ED_MATCHED_FLAG_RATE)",
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _validate_features(features: StudentFeatures) -> pd.DataFrame:
    """Feature DataFrame (null → NaN, a value not recorded); infinite values are refused."""
    df = features.to_dataframe()
    if np.isinf(df.to_numpy(dtype=float)).any():
        raise HTTPException(status_code=422, detail="Input features contain infinite values.")
    return df


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/", summary="Health check and model list")
async def root() -> dict[str, Any]:
    service = svc()
    return {
        "status": "ok",
        "version": API_VERSION,
        "available_models": service.model_names,
        "model_load_errors": service.load_errors,
        "feature_columns": FEATURE_COLUMNS,
        "endpoints": [
            "GET  /",
            "GET  /models/metrics",
            "GET  /leaderboard",
            "GET  /models/{name}/manifest",
            "POST /predict",
            "POST /explain/shap",
            "POST /explain/counterfactual",
            "POST /explain/lime",
            "POST /fairness",
            "POST /models/compare",
        ],
    }


@app.get("/models/metrics", summary="Metrics for all available models on test set")
async def get_metrics() -> dict[str, Any]:
    service = svc()
    data = service.require_data()
    models = service.models()
    saved = service.metrics()
    return {
        "metrics": {
            name: evaluate_binary(trained.pipeline, data.X_test, data.y_test)
            for name, trained in models.items()
        },
        # From the evaluate stage (bootstrap intervals are too slow to recompute per request)
        "confidence_intervals": {
            name: saved[name]["confidence_intervals"]
            for name in models
            if "confidence_intervals" in saved.get(name, {})
        },
        "evaluation": saved.get("evaluation", {}),
        # Synthetic data only: the true probabilities' own scores, and each model's
        # distance from them
        "truth": saved.get("truth", {}),
        "vs_truth": {
            name: saved[name]["vs_truth"] for name in models if "vs_truth" in saved.get(name, {})
        },
        # What each glass box contains (e.g. the scorecard's points), and the best glass
        # box tested against the best black box
        "glass_boxes": {
            name: saved[name]["glass_box"] for name in models if "glass_box" in saved.get(name, {})
        },
        "glass_vs_black": saved.get("glass_vs_black", {}),
        # Conformal prediction sets: the refer-to-a-human band and its tested coverage
        "conformal": {
            name: saved[name]["conformal"] for name in models if "conformal" in saved.get(name, {})
        },
        # How early can we predict? Each model refitted at every week of the window
        "timeline": service.timeline(),
        # What do records missing not at random cost? Each model trained four ways
        "missing_data": service.missing_data(),
        # Is tuning worth it? Nested cross-validation, hand-set against tuned
        "nested_cv": service.nested_cv(),
    }


@app.get("/leaderboard", summary="The models on every dataset, simulated and public")
async def get_leaderboard() -> dict[str, Any]:
    """
    One board per dataset and prediction point, with confidence intervals and the best
    glass box tested against the best black box. Public datasets that have not been
    downloaded are listed under ``datasets`` with ``"status": "not_downloaded"``.
    """
    service = svc()
    saved = service.benchmarks()
    about = ("title", "summary", "at_risk", "status", "url", "licence", "citation", "notes")
    return {
        "boards": service.leaderboard(),
        "ci_level": saved.get("ci_level") or service.settings.ci_level,
        "datasets": {
            key: {k: info[k] for k in about} | {"same_students": info.get("same_students")}
            for key, info in saved.get("datasets", {}).items()
        },
    }


@app.get("/explanation-quality", summary="Are the explanations and the advice right?")
async def get_explanation_quality() -> dict[str, Any]:
    """
    Every model's explanations and counterfactual advice scored against the simulator's
    truth, on the test students and on freshly simulated courses. 404 when the quality
    stage has not run, or was skipped because the data has no such truth.
    """
    quality = svc().explanation_quality()
    if not quality:
        raise HTTPException(
            status_code=404,
            detail="No explanation quality results. Run `xai-ed quality` (it needs the "
            "simulator's complete records of the whole window).",
        )
    return quality


@app.get("/explanation-checks", summary="Do the explanations hold up, on real students too?")
async def get_explanation_checks() -> dict[str, Any]:
    """
    Checks that need no known truth, for every model on the main dataset and on each
    downloaded public one: do the reasons given drive the prediction, and do they stay the
    same when the model is fitted again? ``validity`` says how well each check goes together
    with being right, measured on simulated courses. 404 when the checks stage has not run.
    """
    checks = svc().explanation_checks()
    if not checks:
        raise HTTPException(
            status_code=404, detail="No explanation checks. Run `xai-ed checks` first."
        )
    return checks


@app.get("/models/{name}/manifest", summary="Provenance of a trained model")
async def get_manifest(name: str) -> dict[str, Any]:
    service = svc()
    service.model(name)  # 404 when the model is missing or failed verification
    manifest = service.manifest(name)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"No manifest for model '{name}'.")
    return manifest


@app.post("/predict", summary="Predict mastery probability for a student")
async def predict(req: PredictRequest) -> dict[str, Any]:
    """
    Calibrated P(mastery), the flag and risk tier, and the conformal prediction set:
    ``conformal.refer_to_human`` is true when the set holds both outcomes (or none) at
    the configured level, i.e. the model cannot tell and an advisor should decide.
    """
    X = _validate_features(req.features)
    return {
        "model": req.model,
        **svc().prediction(req.model, X),
        "features": req.features.model_dump(),
    }


@app.post("/explain/shap", summary="SHAP explanation for a student")
async def explain_shap(req: ExplainSHAPRequest) -> dict[str, Any]:
    """
    Exact SHAP values for the submitted features, computed live (TreeExplainer,
    LinearExplainer or the glass boxes' closed form take milliseconds). Values are in
    calibrated log-odds of mastery:
    ``base_value + sum(shap_values)`` equals the model's log-odds for this student.
    """
    service = svc()
    X = _validate_features(req.features)
    fields = service.prediction(req.model, X)
    try:
        explainer = service.shap_explainer(req.model)
    except ValueError as e:
        raise HTTPException(status_code=503, detail=f"SHAP unavailable: {e}") from e
    result = explainer.explain(X)
    shap_vals = [float(v) for v in result.values[0]]

    sorted_pairs = sorted(
        zip(FEATURE_COLUMNS, shap_vals, strict=True), key=lambda kv: abs(kv[1]), reverse=True
    )
    text = summarize_shap_to_text(
        FEATURE_COLUMNS,
        req.features.model_dump(),
        shap_vals,
        fields["mastery_probability"],
        threshold=fields["decision_threshold"],
    )
    return {
        "model": req.model,
        **fields,
        "output_space": result.output_space,
        "base_value": round(float(result.base_value), 6),
        "shap_values": {f: round(v, 6) for f, v in zip(FEATURE_COLUMNS, shap_vals, strict=True)},
        "top_features": [f for f, _ in sorted_pairs[:5]],
        "top_contributions": [round(v, 6) for _, v in sorted_pairs[:5]],
        "student_explanation": text,
        "source": "computed",
    }


@app.post("/explain/counterfactual", summary="Counterfactual — minimal edits to flip prediction")
async def explain_counterfactual(req: CounterfactualRequest) -> dict[str, Any]:
    trained = svc().model(req.model)
    x_row = _validate_features(req.features).iloc[0]
    return {"model": req.model, **generate_counterfactual(trained.pipeline, x_row)}


@app.post("/explain/lime", summary="LIME local explanation for a student")
async def explain_lime(req: LIMERequest) -> dict[str, Any]:
    service = svc()
    trained = service.model(req.model)
    try:
        explainer = service.lime_explainer()  # sampling statistics from the training split
    except ImportError as e:
        raise HTTPException(status_code=503, detail="lime package not installed.") from e

    X = _validate_features(req.features)
    missing = [f for f in FEATURE_COLUMNS if pd.isna(X[f].iloc[0])]
    if missing:
        raise HTTPException(
            status_code=422,
            detail="LIME samples values around the student's own, so it needs every value "
            f"recorded; not recorded: {', '.join(missing)}. Use /explain/shap instead.",
        )
    weights = lime_weights_for_row(
        explainer, trained.pipeline, X.to_numpy()[0], FEATURE_COLUMNS, num_samples=req.num_samples
    )
    sorted_lime = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    prob = float(trained.pipeline.predict_proba(X)[:, 1][0])
    return {
        "model": req.model,
        "mastery_probability": round(prob, 4),
        "lime_weights": {f: round(v, 6) for f, v in weights.items()},
        "top_features": [f for f, _ in sorted_lime[:5]],
        "top_weights": [round(v, 6) for _, v in sorted_lime[:5]],
    }


@app.post("/fairness", summary="Group-level fairness analysis")
async def fairness(req: FairnessRequest) -> dict[str, Any]:
    service = svc()
    data = service.require_data()
    demo = data.demo_fairness
    if demo is None:
        raise HTTPException(status_code=503, detail="The dataset has no demographic columns.")
    if req.group_col not in demo.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{req.group_col}' not found. Available: {list(demo.columns)}",
        )
    trained = service.model(req.model)
    result = compute_fairness_metrics(
        trained.pipeline,
        data.fairness_df[FEATURE_COLUMNS],
        data.fairness_df[TARGET_COLUMN],
        demo,
        req.group_col,
        tolerances=service.settings.fairness,
        n_boot=service.settings.bootstrap_samples,
        level=service.settings.ci_level,
        seed=service.settings.random_state,
    )
    # The audit students: no model, threshold or comparison has seen them
    evaluated_on = {"set": data.fairness_set, "n": len(data.fairness_df)}
    return {"model": req.model, "evaluated_on": evaluated_on, **result}


@app.post(
    "/models/compare",
    summary="Do two models differ? DeLong's AUC test and McNemar at a matched flag rate",
)
async def compare_models(req: CompareRequest) -> dict[str, Any]:
    service = svc()
    data = service.require_data()
    a, b = service.model(req.model_a), service.model(req.model_b)
    result = compare_two_models(
        a.pipeline,
        b.pipeline,
        data.X_test,
        data.y_test,
        flag_rate=req.flag_rate if req.flag_rate is not None else service.matched_flag_rate(),
        level=service.settings.ci_level,
    )
    return {"model_a": req.model_a, "model_b": req.model_b, **result}
