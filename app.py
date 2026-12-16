"""
app.py — FastAPI REST API for XAI-ED.

Run with:
    uvicorn app:app --reload

Interactive docs at:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_MODELS, DEMOGRAPHIC_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, Paths
from src.counterfactual import generate_counterfactual
from src.data_loader import load_split_frames
from src.decision import decision_threshold
from src.evaluate import evaluate_binary, compare_models_mcnemar
from src.explain import ShapExplainer
from src.fairness import compute_fairness_metrics
from src.lime_explain import lime_weights_for_row, make_lime_explainer
from src.train_model import TrainedModel
from src.translator import risk_tier, summarize_shap_to_text

API_VERSION = "2.2.0"
PATHS       = Paths()
MODEL_NAMES = ALL_MODELS

# ── Global registry (loaded once at startup) ──────────────────────────────────
_MODELS:     Dict[str, TrainedModel] = {}
_X_TRAIN:    Optional[pd.DataFrame]  = None
_X_TEST:     Optional[pd.DataFrame]  = None
_Y_TEST:     Optional[pd.Series]     = None
_DEMO_TEST:  Optional[pd.DataFrame]  = None
# Built lazily on first use, then reused — keyed by model name
_EXPLAINERS: Dict[str, ShapExplainer] = {}
_LIME_EXPLAINER: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and the stored train/test split at startup."""
    global _X_TRAIN, _X_TEST, _Y_TEST, _DEMO_TEST, _LIME_EXPLAINER

    _MODELS.clear()
    _EXPLAINERS.clear()
    _LIME_EXPLAINER = None
    _X_TRAIN = _X_TEST = _Y_TEST = _DEMO_TEST = None

    import joblib
    for name in MODEL_NAMES:
        path = PATHS.models_dir / f"{name}.joblib"
        if path.exists():
            obj = joblib.load(str(path))
            # Handle both TrainedModel wrapper and raw Pipeline (legacy saves)
            if isinstance(obj, TrainedModel):
                _MODELS[name] = obj
            else:
                _MODELS[name] = TrainedModel(name=name, pipeline=obj)

    # The split comes from outputs/splits.json, written by scripts/run_all.py
    if PATHS.dataset_path.exists():
        train_df, test_df = load_split_frames(PATHS.dataset_path, PATHS.splits_path)
        _X_TRAIN = train_df[FEATURE_COLUMNS]
        _X_TEST  = test_df[FEATURE_COLUMNS]
        _Y_TEST  = test_df[TARGET_COLUMN]
        demo_cols = [c for c in DEMOGRAPHIC_COLUMNS if c in test_df.columns]
        if demo_cols:
            _DEMO_TEST = test_df[demo_cols]

    yield  # Application runs here


app = FastAPI(
    title="XAI-ED API",
    description=(
        "Explainable AI for Education — REST API for student performance "
        "prediction, SHAP/LIME explanations, counterfactuals, and fairness analysis."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class StudentFeatures(BaseModel):
    study_time_min:            float = Field(..., ge=0,   le=900,  examples=[250.0])
    practice_completion_rate:  float = Field(..., ge=0,   le=1,    examples=[0.72])
    avg_quiz_score:            float = Field(..., ge=0,   le=100,  examples=[75.0])
    quiz_attempts:             int   = Field(..., ge=0,   le=25,   examples=[5])
    hint_usage_rate:           float = Field(..., ge=0,   le=1,    examples=[0.3])
    attendance_rate:           float = Field(..., ge=0,   le=1,    examples=[0.88])
    days_since_last_activity:  float = Field(..., ge=0,   le=30,   examples=[2.0])
    stress_index:              float = Field(..., ge=0,   le=1,    examples=[0.4])
    prereq_mastery:            float = Field(..., ge=0,   le=1,    examples=[0.65])
    device_reliability:        float = Field(..., ge=0,   le=1,    examples=[0.9])

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()])


class PredictRequest(BaseModel):
    model:    str = Field("rf", examples=["rf"], description="One of: logreg, rf, xgb, lgbm")
    features: StudentFeatures


class ExplainSHAPRequest(BaseModel):
    model:    str = Field("rf", examples=["rf"])
    features: StudentFeatures


class CounterfactualRequest(BaseModel):
    model:    str = Field("rf", examples=["rf"])
    features: StudentFeatures


class LIMERequest(BaseModel):
    model:       str = Field("rf", examples=["rf"])
    features:    StudentFeatures
    num_samples: int = Field(300, ge=50, le=2000)


class FairnessRequest(BaseModel):
    model:     str = Field("rf",     examples=["rf"])
    group_col: str = Field("gender", examples=["gender"],
                           description="One of: gender, ses_index, first_gen")


class CompareRequest(BaseModel):
    model_a: str = Field("rf",     examples=["rf"])
    model_b: str = Field("logreg", examples=["logreg"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_model(name: str) -> TrainedModel:
    if name not in _MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{name}' not found. Available: {list(_MODELS.keys())}. "
                   "Train the model first using scripts/run_all.py.",
        )
    return _MODELS[name]


def _validate_features(features: StudentFeatures) -> pd.DataFrame:
    """Validate and return feature DataFrame, checking for NaN/Inf."""
    df = features.to_dataframe()
    if df.isnull().any(axis=None).any() or np.isinf(df.values).any():
        raise HTTPException(
            status_code=422,
            detail="Input features contain NaN or Inf values.",
        )
    return df


def _get_explainer(name: str, trained: TrainedModel) -> ShapExplainer:
    if name not in _EXPLAINERS:
        model = trained.pipeline
        background = None
        # Calibrated models carry their own training background; legacy pipelines don't.
        if not hasattr(model, "background_") and _X_TRAIN is not None:
            background = _X_TRAIN.sample(n=min(200, len(_X_TRAIN)), random_state=42)
        try:
            _EXPLAINERS[name] = ShapExplainer(model, background=background)
        except ValueError as e:
            raise HTTPException(status_code=503, detail=f"SHAP unavailable: {e}")
    return _EXPLAINERS[name]


def _prediction_fields(model, X: pd.DataFrame) -> Dict[str, Any]:
    """Calibrated probability, the model's threshold and the resulting decision."""
    prob      = float(model.predict_proba(X)[:, 1][0])
    threshold = decision_threshold(model)
    flagged   = prob < threshold
    return {
        "prediction":          "at-risk" if flagged else "on-track",
        "flagged_at_risk":     flagged,
        "mastery_probability": round(prob, 4),
        "at_risk_probability": round(1.0 - prob, 4),
        "decision_threshold":  round(threshold, 4),
        "risk_tier":           risk_tier(prob, threshold),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", summary="Health check and model list")
async def root() -> Dict[str, Any]:
    return {
        "status":           "ok",
        "version":          API_VERSION,
        "available_models": list(_MODELS.keys()),
        "feature_columns":  FEATURE_COLUMNS,
        "endpoints": [
            "GET  /",
            "GET  /models/metrics",
            "POST /predict",
            "POST /explain/shap",
            "POST /explain/counterfactual",
            "POST /explain/lime",
            "POST /fairness",
            "POST /models/compare",
        ],
    }


@app.get("/models/metrics", summary="Metrics for all available models on test set")
async def get_metrics() -> Dict[str, Any]:
    if _X_TEST is None:
        raise HTTPException(status_code=503, detail="Test dataset not loaded.")
    results = {}
    for name, trained in _MODELS.items():
        results[name] = evaluate_binary(trained.pipeline, _X_TEST, _Y_TEST)
    return {"metrics": results}


@app.post("/predict", summary="Predict mastery probability for a student")
async def predict(req: PredictRequest) -> Dict[str, Any]:
    trained = _get_model(req.model)
    X       = _validate_features(req.features)
    return {
        "model":    req.model,
        **_prediction_fields(trained.pipeline, X),
        "features": req.features.model_dump(),
    }


@app.post("/explain/shap", summary="SHAP explanation for a student")
async def explain_shap(req: ExplainSHAPRequest) -> Dict[str, Any]:
    """
    Exact SHAP values for the submitted features, computed live (TreeExplainer or
    LinearExplainer take milliseconds). Values are in calibrated log-odds of mastery:
    ``base_value + sum(shap_values)`` equals the model's log-odds for this student.
    """
    trained   = _get_model(req.model)
    X         = _validate_features(req.features)
    explainer = _get_explainer(req.model, trained)
    result    = explainer.explain(X)
    shap_vals = [float(v) for v in result.values[0]]
    fields    = _prediction_fields(trained.pipeline, X)

    sorted_pairs = sorted(
        zip(FEATURE_COLUMNS, shap_vals), key=lambda kv: abs(kv[1]), reverse=True
    )
    text = summarize_shap_to_text(
        FEATURE_COLUMNS, req.features.model_dump(), shap_vals,
        fields["mastery_probability"], threshold=fields["decision_threshold"],
    )

    return {
        "model":               req.model,
        **fields,
        "output_space":        result.output_space,
        "base_value":          round(float(result.base_value), 6),
        "shap_values":         {f: round(v, 6) for f, v in zip(FEATURE_COLUMNS, shap_vals)},
        "top_features":        [f for f, _ in sorted_pairs[:5]],
        "top_contributions":   [round(v, 6) for _, v in sorted_pairs[:5]],
        "student_explanation": text,
        "source":              "computed",
    }


@app.post("/explain/counterfactual",
          summary="Counterfactual — minimal edits to flip prediction")
async def explain_counterfactual(req: CounterfactualRequest) -> Dict[str, Any]:
    trained = _get_model(req.model)
    x_row   = _validate_features(req.features).iloc[0]
    result  = generate_counterfactual(trained.pipeline, x_row)
    return {"model": req.model, **result}


@app.post("/explain/lime", summary="LIME local explanation for a student")
async def explain_lime(req: LIMERequest) -> Dict[str, Any]:
    global _LIME_EXPLAINER
    trained = _get_model(req.model)

    if _X_TRAIN is None:
        raise HTTPException(
            status_code=503, detail="Training data not loaded for the LIME background."
        )

    try:
        if _LIME_EXPLAINER is None:
            # Sampling statistics come from the training split, not the test set.
            _LIME_EXPLAINER = make_lime_explainer(_X_TRAIN.to_numpy(dtype=float), FEATURE_COLUMNS)
    except ImportError:
        raise HTTPException(status_code=503, detail="lime package not installed.")

    X       = _validate_features(req.features)
    weights = lime_weights_for_row(
        _LIME_EXPLAINER, trained.pipeline, X.to_numpy()[0], FEATURE_COLUMNS,
        num_samples=req.num_samples,
    )
    sorted_lime = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    prob        = float(trained.pipeline.predict_proba(X)[:, 1][0])

    return {
        "model":               req.model,
        "mastery_probability": round(prob, 4),
        "lime_weights":        {f: round(v, 6) for f, v in weights.items()},
        "top_features":        [f for f, _ in sorted_lime[:5]],
        "top_weights":         [round(v, 6) for _, v in sorted_lime[:5]],
    }


@app.post("/fairness", summary="Group-level fairness analysis")
async def fairness(req: FairnessRequest) -> Dict[str, Any]:
    if _X_TEST is None or _DEMO_TEST is None:
        raise HTTPException(
            status_code=503,
            detail="Test dataset with demographic columns not loaded.",
        )
    if req.group_col not in _DEMO_TEST.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{req.group_col}' not found. "
                   f"Available: {list(_DEMO_TEST.columns)}",
        )
    trained = _get_model(req.model)
    result  = compute_fairness_metrics(
        trained.pipeline, _X_TEST, _Y_TEST, _DEMO_TEST, req.group_col
    )
    return {"model": req.model, **result}


@app.post("/models/compare",
          summary="McNemar significance test between two models")
async def compare_models(req: CompareRequest) -> Dict[str, Any]:
    if _X_TEST is None:
        raise HTTPException(status_code=503, detail="Test dataset not loaded.")
    trained_a = _get_model(req.model_a)
    trained_b = _get_model(req.model_b)
    result    = compare_models_mcnemar(
        trained_a.pipeline, trained_b.pipeline, _X_TEST, _Y_TEST
    )
    return {
        "model_a": req.model_a,
        "model_b": req.model_b,
        **result,
    }
