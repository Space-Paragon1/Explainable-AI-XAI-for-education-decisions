"""
app.py — FastAPI REST API for XAI-ED.

Run with:
    uvicorn app:app --reload

Interactive docs at:
    http://127.0.0.1:8000/docs

Everything lives under ``/v1``. The addresses without it are the older ones, kept for scripts
written before; they have the same rules. With ``XAI_ED_API_KEYS_FILE`` set, every request
except the health checks needs a key (``Authorization: Bearer …``), and its role decides what
it may do (``xai_ed.access``). Endpoints are plain functions, so FastAPI runs them in worker
threads and a slow explanation does not hold up the others.

The web app (``web/``) is served under ``/app/`` once it has been built (``make web``).
"""

from __future__ import annotations

import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # run from a checkout without installing

from xai_ed import screens
from xai_ed.access import Caller, RateLimiter
from xai_ed.casework import Casework, UnknownStudentError
from xai_ed.confidence import is_firm
from xai_ed.config import FEATURE_COLUMNS, MISSING_RECORDS, TARGET_COLUMN, TRUE_P_COLUMN
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.effects import group_attributions
from xai_ed.evaluate import compare_models as compare_two_models
from xai_ed.evaluate import evaluate_binary
from xai_ed.fairness import compute_fairness_metrics
from xai_ed.intake import MAX_BYTES, IntakeError, read_students
from xai_ed.lime_explain import lime_weights_for_row
from xai_ed.logs import configure_logging
from xai_ed.lti import STATE_SECONDS, LaunchError, Registration, Tool
from xai_ed.oversight import OversightError
from xai_ed.privacy import PUBLIC_RANGES
from xai_ed.recourse import STUDENT_ACTIONS
from xai_ed.service import DataNotLoadedError, ModelNotFoundError, XaiService
from xai_ed.settings import Settings
from xai_ed.study import (
    Experience,
    Institution,
    OutOfTurnError,
    Study,
    StudyError,
    UnknownParticipantError,
    Work,
)
from xai_ed.translator import describe_rule, summarize_shap_to_text
from xai_ed.web import SCREENS, JobStore, Metrics, allow, install, serve_screens

API_VERSION = "4.2.0"
logger = logging.getLogger("xai_ed.api")

# Settings used at startup; tests replace this with their own Settings object.
SETTINGS: Settings | None = None
SERVICE: XaiService | None = None
DESK: Casework | None = None
STUDY: Study | None = None
TOOL: Tool | None = None
LIMITER = RateLimiter(0)
JOBS = JobStore()
METRICS = Metrics()
_LIME = threading.Lock()  # its explainer draws from one stream of random numbers


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the read-only service (models, split, explanation stores) at startup."""
    global SERVICE, DESK, STUDY, TOOL, LIMITER
    cfg = SETTINGS if SETTINGS is not None else Settings()
    configure_logging(cfg.log_level, cfg.log_format)
    SERVICE = XaiService(cfg)
    SERVICE.models()
    DESK = Casework(SERVICE)
    if cfg.demo and TRUE_P_COLUMN not in SERVICE.require_data().test_df:  # only a simulator has it
        raise RuntimeError("A demonstration is open to everybody: use simulated students only.")
    STUDY = Study(cfg.study_dir) if cfg.study_dir is not None else None
    TOOL = Tool(Registration.read(cfg.lti_file), DESK.knows) if cfg.lti_file else None
    LIMITER = RateLimiter(cfg.rate_limit_per_minute)
    if not DESK.keys.required:
        logger.warning("open_access", extra={"reason": "no XAI_ED_API_KEYS_FILE is set"})
    logger.info(
        "api_started", extra={"models": SERVICE.model_names, "outputs": str(cfg.outputs_dir)}
    )
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="job") as pool:
        JOBS.pool = pool
        yield
    JOBS.clear()
    SERVICE = DESK = STUDY = TOOL = None


def svc() -> XaiService:
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="Service not started.")
    return SERVICE


def desk() -> Casework:
    if DESK is None:
        raise HTTPException(status_code=503, detail="Service not started.")
    return DESK


def study() -> Study:
    if STUDY is None:
        raise HTTPException(status_code=404, detail="No study is running here.")
    return STUDY


def tool() -> Tool:
    if TOOL is None:
        raise HTTPException(status_code=404, detail="No learning platform is set up here.")
    return TOOL


async def _sent(request: Request) -> dict[str, str]:
    """What a learning platform sent, in the address or as a form. A field sent twice is none."""
    text = request.url.query if request.method == "GET" else (await request.body()).decode()
    fields = parse_qs(text, keep_blank_values=True, max_num_fields=100)
    return {k: v[0] for k, v in fields.items() if len(v) == 1}


def _participant(request: Request, x_participant: Annotated[str | None, Header()] = None) -> str:
    """The code of whoever takes part in the study; it is limited like a key, but opens nothing."""
    host = request.client.host if request.client else "unknown"
    wait = LIMITER.wait(f"study:{x_participant or host}")
    if wait:
        raise HTTPException(
            status_code=429,
            detail="Too many requests; please slow down.",
            headers={"Retry-After": str(int(wait) + 1)},
        )
    return x_participant or ""


def _allow(*roles: Any) -> Any:
    return allow(desk, lambda: LIMITER, *roles)


# Results about models and groups; predictions for the features a caller sends; and the work
# with students the institution knows by ID
results = APIRouter(
    tags=["results"], dependencies=[Depends(_allow("advisor", "equity", "researcher"))]
)
students = APIRouter(tags=["predictions"], dependencies=[Depends(_allow("advisor", "researcher"))])
Staff = Annotated[Caller, Depends(_allow("advisor"))]
StaffOrSelf = Annotated[Caller, Depends(_allow("advisor", "student"))]
Watcher = Annotated[Caller, Depends(_allow("equity"))]
AnyStaff = Annotated[Caller, Depends(_allow("advisor", "equity", "researcher"))]
Worker = Annotated[Caller, Depends(_allow("advisor", "researcher"))]
Researcher = Annotated[Caller, Depends(_allow("researcher"))]
Sent = Annotated[dict[str, str], Depends(_sent)]
Participant = Annotated[str, Depends(_participant)]
Anyone = Annotated[Caller, Depends(_allow("student", "advisor", "equity", "researcher"))]

app = FastAPI(
    title="XAI-ED API",
    description=(
        "Explainable AI for Education — REST API for student performance "
        "prediction, SHAP/LIME explanations, counterfactuals, and fairness analysis. "
        "Not for grading, admission, placement or discipline."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)
install(app, METRICS, lambda: DESK)


@app.exception_handler(ModelNotFoundError)
async def _model_not_found(_: Request, exc: ModelNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": exc.args[0]})


@app.exception_handler(DataNotLoadedError)
async def _data_not_loaded(_: Request, exc: DataNotLoadedError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(UnknownStudentError)
async def _unknown_student(_: Request, exc: UnknownStudentError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": exc.args[0]})


@app.exception_handler(UnknownParticipantError)
async def _unknown_participant(_: Request, exc: UnknownParticipantError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": exc.args[0]})


@app.exception_handler(OutOfTurnError)
async def _out_of_turn(_: Request, exc: OutOfTurnError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(StudyError)
@app.exception_handler(OversightError)
@app.exception_handler(IntakeError)
async def _not_acceptable(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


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
    student_id: str | None = Field(
        None,
        description="A test student's id adds how sure each SHAP value is, when the features "
        "are the ones recorded for them",
    )


class ExplainRequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    features: StudentFeatures


class SimilarRequest(BaseModel):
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


class StudentRow(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64)
    features: StudentFeatures


class BatchRequest(BaseModel):
    model: str = Field("rf", examples=["rf"])
    students: list[StudentRow] = Field(..., min_length=1, max_length=1000)


class DecisionRequest(BaseModel):
    student_id: str
    model: str
    support: bool = Field(..., description="Does the student get support?")
    reason: str | None = Field(None, description="Needed when you decide against the model")
    note: str = ""


class ContestRequest(BaseModel):
    note: str = ""
    about: list[Literal[tuple(FEATURE_COLUMNS)]] = Field(  # type: ignore[valid-type]
        default_factory=list, description="The records that are wrong, if any"
    )


class AnswerRequest(BaseModel):
    outcome: str
    note: str


class JoinRequest(BaseModel):
    agreed: Literal[True] = Field(..., description="18 or older, has read the sheet, and agrees")
    experience: Experience
    work: Work
    institution: Institution


class StudyAnswer(BaseModel):
    step: str = Field(..., max_length=40, description="The step this answers, as it was given")
    support: bool | None = None
    sure: int | None = Field(None, ge=0, le=100)
    answers: list[int] | None = Field(None, max_length=100)


class TicketRequest(BaseModel):
    ticket: str = Field(..., max_length=100)


class WhatIfRequest(BaseModel):
    model: str
    changes: dict[str, float] = Field(
        default_factory=dict, description="Habits to try, by feature, at their new value"
    )
    with_support: bool = Field(True, description="Start from what support makes possible?")

    @field_validator("changes")
    @classmethod
    def _possible(cls, changes: dict[str, float]) -> dict[str, float]:
        for f, value in changes.items():
            if f not in STUDENT_ACTIONS:
                raise ValueError(f"{f!r} is not something a student can change.")
            low, high = PUBLIC_RANGES[f]
            if not low <= value <= high:
                raise ValueError(f"{f} must lie between {low:g} and {high:g}.")
        return changes


class Prediction(BaseModel):
    """A calibrated estimate and the decision it leads to."""

    model_config = ConfigDict(extra="allow")
    prediction: Literal["at-risk", "on-track"]
    flagged_at_risk: bool
    mastery_probability: float
    at_risk_probability: float
    decision_threshold: float
    risk_tier: str
    conformal: dict[str, Any] | None = None
    missing_features: list[str] = []
    missing_note: str | None = None


class StudentPrediction(Prediction):
    student_id: str


class BatchResponse(BaseModel):
    model: str
    predictions: list[StudentPrediction]
    problems: list[dict[str, Any]] = []
    n_rows: int
    ignored_columns: list[str] = []


class NarrativeResponse(BaseModel):
    student_id: str
    audience: str
    language: str
    text: str
    sentences: list[str]
    source: Literal["template", "writer"]


class CaseloadRow(BaseModel):
    student_id: str
    at_risk: float
    model_cannot_tell: bool
    next_step: str
    effort: float | None
    support: list[str]
    contested: bool
    today: bool


class Job(BaseModel):
    id: str
    status: Literal["waiting", "running", "done", "failed"]
    result: dict[str, Any] | None = None
    error: str | None = None


# ── Helpers ───────────────────────────────────────────────────────────────────


def _validate_features(features: StudentFeatures) -> pd.DataFrame:
    """Feature DataFrame (null → NaN, a value not recorded); infinite values are refused."""
    df = features.to_dataframe()
    if np.isinf(df.to_numpy(dtype=float)).any():
        raise HTTPException(status_code=422, detail="Input features contain infinite values.")
    return df


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/", summary="Health check and model list", response_model=dict[str, Any])
def root() -> Any:
    service = svc()
    if service.settings.demo:  # visitors come for the web app
        return RedirectResponse(f"{SCREENS}/")
    return {
        "status": "ok",
        "version": API_VERSION,
        "available_models": service.model_names,
        "model_load_errors": service.load_errors,
        "feature_columns": FEATURE_COLUMNS,
        "endpoints": [
            f"{method.upper():<4} {path}"
            for path, methods in app.openapi()["paths"].items()
            for method in sorted(methods)
            if path.startswith("/v1/")
        ],
    }


@app.get("/healthz", summary="Is the process alive?", tags=["operations"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", summary="Can it answer?", tags=["operations"])
def readyz() -> dict[str, Any]:
    """503 until the data and at least one verified model are loaded."""
    service = svc()
    if service.data() is None or not service.models():
        raise HTTPException(status_code=503, detail="No data or no model: run the pipeline first.")
    return {"status": "ready", "models": service.model_names}


@app.get(
    "/metrics",
    summary="Request counts and times for Prometheus",
    tags=["operations"],
    response_class=PlainTextResponse,
    dependencies=[Depends(_allow("researcher"))],
)
def prometheus() -> str:
    summary = desk().log.summary()
    return METRICS.render(
        {
            "models_loaded": len(svc().models()),
            "open_contests": summary["open_contests"],
            "oversight_log_intact": summary["first_broken_line"] is None,
        }
    )


@results.get("/models/metrics", summary="Metrics for all available models on test set")
def get_metrics() -> dict[str, Any]:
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


@results.get("/leaderboard", summary="The models on every dataset, simulated and public")
def get_leaderboard() -> dict[str, Any]:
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


@results.get("/explanation-quality", summary="Are the explanations and the advice right?")
def get_explanation_quality() -> dict[str, Any]:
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


@results.get("/explanation-checks", summary="Do the explanations hold up, on real students too?")
def get_explanation_checks() -> dict[str, Any]:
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


@results.get("/explanation-confidence", summary="How sure are the explanations?")
def get_explanation_confidence() -> dict[str, Any]:
    """
    For every model, how firm its explanations of the test students are, and whether the
    ranges keep their promise on simulated courses. 404 when the stage has not run.
    """
    result = svc().explanation_confidence()
    if not result:
        raise HTTPException(
            status_code=404, detail="No explanation ranges. Run `xai-ed confidence` first."
        )
    return result


@results.get("/explanation-methods", summary="Rules, a small tree and effect curves, each tested")
def get_explanation_methods() -> dict[str, Any]:
    """
    For every model: how often a short rule decides a prediction and whether it holds for new
    students, a small tree that imitates the model and its fidelity, the effect curve of each
    feature, and SHAP values that account for related features. 404 when the stage has not run.
    """
    result = svc().explanation_methods()
    if not result:
        raise HTTPException(status_code=404, detail="No results. Run `xai-ed methods` first.")
    return result


@results.get("/models/{name}/manifest", summary="Provenance of a trained model")
def get_manifest(name: str) -> dict[str, Any]:
    service = svc()
    service.model(name)  # 404 when the model is missing or failed verification
    manifest = service.manifest(name)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"No manifest for model '{name}'.")
    return manifest


@students.post(
    "/predict",
    summary="Predict mastery probability for a student",
    response_model=Prediction,
    response_model_exclude_unset=True,
)
def predict(req: PredictRequest) -> dict[str, Any]:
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


@students.post("/explain/shap", summary="SHAP explanation for a student")
def explain_shap(req: ExplainSHAPRequest) -> dict[str, Any]:
    """
    Exact SHAP values for the submitted features, computed live (TreeExplainer,
    LinearExplainer or the glass boxes' closed form take milliseconds). Values are in
    calibrated log-odds of mastery:
    ``base_value + sum(shap_values)`` equals the model's log-odds for this student.
    ``groups`` adds them up over what the student does, knows and lives with. With the
    ``student_id`` of a test student, ``confidence`` holds each value's margin (half its
    range), whether its direction is firm, and how often refitted models agree.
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
        "groups": {
            g: round(float(v), 6)
            for g, v in group_attributions(shap_vals, FEATURE_COLUMNS).iloc[0].items()
        },
        "confidence": _confidence(service, req, X, np.array(shap_vals)),
        "student_explanation": text,
        "source": "computed",
    }


def _confidence(
    service: XaiService, req: ExplainSHAPRequest, X: pd.DataFrame, values: np.ndarray
) -> dict[str, Any] | None:
    """How sure a test student's SHAP values are; None for anyone no refit has explained."""
    if req.student_id is None:
        return None
    found = service.student_confidence(req.model, req.student_id, X)
    if found is None:
        return None
    firm = is_firm(values, found.margin)
    return {
        "level": found.level,
        "n_refits": found.n_refits,
        "same_main_reason": round(found.same_main_reason, 4),
        "margins": {
            f: round(float(m), 6) for f, m in zip(FEATURE_COLUMNS, found.margin, strict=True)
        },
        "firm": {f: bool(v) for f, v in zip(FEATURE_COLUMNS, firm, strict=True)},
    }


@students.post("/explain/rule", summary="The few facts that decide a student's prediction")
def explain_rule(req: ExplainRequest) -> dict[str, Any]:
    """
    A rule of at most three conditions the student meets. ``precision`` is the share of the
    training students who meet it that the model decides the same way; ``found`` is false when
    no rule reaches 95% with confidence, and the most precise one is returned.
    """
    service = svc()
    X = _validate_features(req.features)
    service.require_data()
    rule = service.student_rule(req.model, X)
    return {
        "model": req.model,
        "flagged_at_risk": rule.flagged,
        "found": rule.found,
        "rule": describe_rule(rule),
        "conditions": [
            {
                "feature": c.feature,
                "kind": c.kind,
                "value": None if c.kind == "not recorded" else c.value,
            }
            for c in rule.conditions
        ],
        "precision": round(rule.precision, 4),
        "precision_lower": round(rule.precision_lower, 4),
        "coverage": round(rule.coverage, 4),
        "n_fitting": rule.n_fitting,
    }


@students.post("/explain/similar", summary="What similar students who succeeded did")
def explain_similar(req: SimilarRequest) -> dict[str, Any]:
    """
    Medians over the training students most like this one in what they cannot change, those who
    succeeded next to those who did not. Groups only: no individual student is described.
    """
    peers = svc().student_peers(_validate_features(req.features))
    return {
        "alike_on": peers.alike_on,
        "n_succeeded": peers.n_succeeded,
        "n_others": peers.n_others,
        "habits": [
            {
                "feature": h["feature"],
                "student": h["student"],
                "succeeded": h["succeeded"],
                "others": h["others"],
                "stands_out": bool(h["stands_out"]),
            }
            for h in peers.habits.to_dict("records")
        ],
    }


@students.post("/explain/interactions", summary="Which pairs of features matter together")
def explain_interactions(req: ExplainRequest) -> dict[str, Any]:
    """
    Exact Shapley interaction values in log-odds, strongest pair first: what a pair adds
    beyond each feature on its own. Empty for a model that adds its features up.
    """
    service = svc()
    X = _validate_features(req.features)
    service.require_data()
    values = service.student_interactions(req.model, X)
    d = len(FEATURE_COLUMNS)
    pairs = [
        {"features": [FEATURE_COLUMNS[i], FEATURE_COLUMNS[j]], "effect": round(float(v), 6)}
        for i in range(d)
        for j in range(i + 1, d)
        if abs(v := 2 * values[i, j]) > 1e-6
    ]
    return {
        "model": req.model,
        "pairs": sorted(pairs, key=lambda p: -abs(p["effect"])),
        "main_effects": {f: round(float(values[i, i]), 6) for i, f in enumerate(FEATURE_COLUMNS)},
    }


@students.post(
    "/explain/counterfactual", summary="Counterfactual — minimal edits to flip prediction"
)
def explain_counterfactual(req: CounterfactualRequest) -> dict[str, Any]:
    trained = svc().model(req.model)
    x_row = _validate_features(req.features).iloc[0]
    return {"model": req.model, **generate_counterfactual(trained.pipeline, x_row)}


@students.post("/explain/lime", summary="LIME local explanation for a student")
def explain_lime(req: LIMERequest) -> dict[str, Any]:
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
    with _LIME:
        weights = lime_weights_for_row(
            explainer,
            trained.pipeline,
            X.to_numpy()[0],
            FEATURE_COLUMNS,
            num_samples=req.num_samples,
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


@results.post("/fairness", summary="Group-level fairness analysis")
def fairness(req: FairnessRequest) -> dict[str, Any]:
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


@results.post(
    "/models/compare",
    summary="Do two models differ? DeLong's AUC test and McNemar at a matched flag rate",
)
def compare_models(req: CompareRequest) -> dict[str, Any]:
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


# ── Work with students, only under /v1 ────────────────────────────────────────

v1 = APIRouter(prefix="/v1")
ModelName = Annotated[str, Query(description="Which model", examples=["ebm"])]
Language = Annotated[Literal["en", "es", "fr"], Query()]
Audience = Annotated[Literal["student", "advisor"], Query()]


def _own(caller: Caller, student_id: str, audience: str = "student") -> None:
    """Students see their own page, in the student version, and nobody else's."""
    if not caller.may_see(student_id) or (caller.role == "student" and audience != "student"):
        raise HTTPException(status_code=403, detail="Your key does not allow this.")


def _found(result: dict[str, Any], command: str) -> dict[str, Any]:
    if not result:
        raise HTTPException(status_code=404, detail=f"No results. Run `xai-ed {command}` first.")
    return result


@v1.get("/me", summary="Whose key is this, and what may they see?", tags=["screens"])
def get_me(caller: Anyone) -> dict[str, Any]:
    """The role decides which area of the web app opens. Students are told nothing else."""
    service = svc()
    mine = {
        "name": caller.name,
        "role": caller.role,
        "student_id": caller.student_id,
        "key_needed": desk().keys.required,
        "simulated": screens.is_simulated(service),
        "demo": service.settings.demo,
        "live_model": service.settings.live_model,
    }
    return mine if caller.role == "student" else mine | screens.about(service)


@v1.post(
    "/batch",
    summary="Predict for up to 1,000 students",
    tags=["predictions"],
    response_model=BatchResponse,
    response_model_exclude_unset=True,
)
def batch(req: BatchRequest, _: Worker) -> dict[str, Any]:
    rows = [
        {"student_id": s.student_id} | svc().prediction(req.model, _validate_features(s.features))
        for s in req.students
    ]
    return {"model": req.model, "predictions": rows, "n_rows": len(rows)}


@v1.post(
    "/batch/csv",
    summary="Predict for a class list sent as CSV",
    tags=["predictions"],
    response_model=BatchResponse,
    response_model_exclude_unset=True,
)
async def batch_csv(request: Request, model: ModelName, _: Worker) -> dict[str, Any]:
    """
    The body is the file itself (``Content-Type: text/csv``) with ``student_id`` and every
    feature. Rows that cannot be used are left out and listed under ``problems``.
    """
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="The file is too large.")
    intake = await run_in_threadpool(read_students, body)
    return {
        "model": model,
        "predictions": await run_in_threadpool(desk().score, model, intake),
        "problems": intake.problems,
        "n_rows": intake.n_rows,
        "ignored_columns": intake.ignored_columns,
    }


@v1.post(
    "/jobs/lime",
    summary="A LIME explanation in the background",
    status_code=202,
    tags=["predictions"],
    response_model=Job,
    response_model_exclude_unset=True,
)
def start_lime(req: LIMERequest, caller: Worker) -> dict[str, Any]:
    """LIME takes seconds; ask ``GET /v1/jobs/{id}`` for the result."""
    svc().model(req.model)
    return JOBS.start(caller.name, lambda: explain_lime(req))


@v1.get(
    "/jobs/{job_id}",
    summary="Is a job done?",
    tags=["predictions"],
    response_model=Job,
    response_model_exclude_unset=True,
)
def get_job(job_id: str, caller: Worker) -> dict[str, Any]:
    return JOBS.get(job_id, caller.name)


@v1.get(
    "/caseload", summary="Whom to see first", tags=["students"], response_model=list[CaseloadRow]
)
def get_caseload(
    model: ModelName,
    _: Staff,
    order: Annotated[Literal["need", "reach"], Query()] = "need",
    capacity: Annotated[int | None, Query(ge=1)] = None,
) -> list[dict[str, Any]]:
    """
    The flagged students nobody has decided about yet; those who contested their flag first.
    ``order`` is ``need`` (least likely to reach mastery) or ``reach`` (least effort left).
    """
    queue = desk().caseload(model, order, capacity)
    return [
        row | {"effort": row["effort"] if np.isfinite(row["effort"]) else None}
        for row in queue.to_dict("records")
    ]


@v1.get("/queue", summary="Every flagged student and what was decided", tags=["screens"])
def get_queue(
    model: ModelName,
    _: Staff,
    order: Annotated[Literal["need", "reach"], Query()] = "need",
    capacity: Annotated[int | None, Query(ge=1)] = None,
) -> list[dict[str, Any]]:
    """
    Like ``/caseload``, but students stay in it once somebody has decided, with that decision.
    ``today`` marks the day's list, which does not change while an advisor works through it.
    """
    return screens.queue(desk(), model, order, capacity)


@v1.get("/flagged", summary="The flagged students, for research", tags=["screens"])
def get_flagged(model: ModelName, _: Researcher) -> list[dict[str, Any]]:
    """Estimates, groups and effort; nothing an advisor decided or a student said."""
    return screens.flagged(desk(), model)


@v1.get("/students/{student_id}", summary="Everything about one student", tags=["screens"])
def get_student(student_id: str, model: ModelName, caller: Worker) -> dict[str, Any]:
    """
    The record, the reasons and how firm they are, the plan and the weeks. Decisions and
    objections are added for advisors only.
    """
    return screens.student(desk(), model, student_id, people=caller.role != "researcher")


@v1.post("/students/{student_id}/what-if", summary="The estimate after a change", tags=["screens"])
def post_what_if(student_id: str, req: WhatIfRequest, _: Worker) -> dict[str, Any]:
    """Nothing is saved. A change also moves what it is known to lead to."""
    return screens.what_if(
        svc(), req.model, desk().student(student_id), req.changes, req.with_support
    )


@v1.get("/students/{student_id}/page", summary="A student's own page", tags=["screens"])
def get_my_page(student_id: str, caller: StaffOrSelf, language: Language = "en") -> dict[str, Any]:
    """From the model in use (``XAI_ED_LIVE_MODEL``); no score, label or comparison."""
    _own(caller, student_id)
    return screens.my_page(desk(), svc().settings.live_model, student_id, language)


@v1.get(
    "/students/{student_id}/narrative",
    summary="A student's explanation in sentences",
    tags=["students"],
    response_model=NarrativeResponse,
)
def get_narrative(
    student_id: str,
    model: ModelName,
    caller: StaffOrSelf,
    audience: Audience = "student",
    language: Language = "en",
) -> dict[str, Any]:
    """
    Every sentence is checked against the explanation it describes. The student version says
    nothing about circumstances a student did not choose, and gives no score.
    """
    _own(caller, student_id, audience)
    text = desk().narrative(model, student_id, audience, language)
    return {
        "student_id": student_id,
        "audience": audience,
        "language": language,
        "text": text.text,
        "sentences": list(text.sentences),
        "source": text.source,
    }


@v1.get(
    "/students/{student_id}/advice", summary="The least effort that would help", tags=["students"]
)
def get_advice(student_id: str, model: ModelName, _: Staff) -> dict[str, Any]:
    """
    Up to three plans, whether refitted models agree with them, and what the institution can
    do first. 404 for a student who is not flagged.
    """
    desk().student(student_id)
    found = svc().student_advice(model, student_id)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail="No advice for this student: not flagged by this model, or `xai-ed advice` "
            "has not run for it.",
        )
    return {"student_id": student_id, "model": model, **found}


@v1.get(
    "/students/{student_id}/report.pdf",
    summary="A student's page as PDF",
    tags=["students"],
    response_class=Response,
)
def get_student_pdf(
    student_id: str,
    model: ModelName,
    caller: StaffOrSelf,
    audience: Audience = "student",
    language: Language = "en",
) -> Response:
    _own(caller, student_id, audience)
    page = desk().student_page(model, student_id, audience, language)
    return Response(page, media_type="application/pdf")


@v1.get(
    "/class/report.pdf",
    summary="The class as PDF, naming nobody",
    tags=["results"],
    response_class=Response,
)
def get_class_pdf(model: ModelName, _: AnyStaff) -> Response:
    return Response(desk().class_page(model), media_type="application/pdf")


# ── Human oversight ───────────────────────────────────────────────────────────


@v1.post(
    "/decisions", summary="Agree with a flag or overrule it", status_code=201, tags=["oversight"]
)
def decide(req: DecisionRequest, caller: Staff) -> dict[str, Any]:
    """
    Kept in an append-only log. Deciding against the model needs one of the reasons in
    ``xai_ed.oversight.REASONS``.
    """
    fields = svc().prediction(req.model, desk().student(req.student_id))
    return desk().log.decide(
        req.student_id,
        req.model,
        fields["flagged_at_risk"],
        req.support,
        by=caller.name,
        reason=req.reason,
        note=req.note,
        mastery_probability=fields["mastery_probability"],
    )


@v1.post(
    "/students/{student_id}/contest",
    summary="This does not reflect my situation",
    status_code=201,
    tags=["oversight"],
)
def contest(student_id: str, req: ContestRequest, caller: StaffOrSelf) -> dict[str, Any]:
    """Stays open until somebody answers it, and puts the student first in the caseload."""
    _own(caller, student_id)
    desk().student(student_id)
    return desk().log.contest(student_id, req.note, req.about, by=caller.name)


@v1.get(
    "/students/{student_id}/contests",
    summary="A student's contests and the answers",
    tags=["oversight"],
)
def get_own_contests(student_id: str, caller: StaffOrSelf) -> list[dict[str, Any]]:
    _own(caller, student_id)
    return desk().log.contests(student_id)


@v1.get("/contests", summary="Every contest, with its answer if it has one", tags=["oversight"])
def get_contests(_: Staff) -> list[dict[str, Any]]:
    return desk().log.contests()


@v1.post(
    "/contests/{contest_id}/answer", summary="Answer a contest", status_code=201, tags=["oversight"]
)
def answer(contest_id: str, req: AnswerRequest, caller: Staff) -> dict[str, Any]:
    return desk().log.answer(contest_id, req.outcome, by=caller.name, note=req.note)


@v1.get("/decisions/groups", summary="How often advisors said no, by group", tags=["oversight"])
def get_decisions_by_group(model: ModelName, _: Watcher) -> dict[str, Any]:
    """A group's share is null until enough students in it have a decision."""
    return screens.decisions_by_group(desk(), model)


@v1.get("/oversight", summary="How often models are overruled, and why", tags=["oversight"])
def get_oversight(_: Watcher) -> dict[str, Any]:
    """Counts only. ``first_broken_line`` is null while the log has not been tampered with."""
    return desk().log.summary()


# ── Opened from Canvas or Moodle (LTI 1.3) ────────────────────────────────────


def _into_app(url: str, *parts: str) -> RedirectResponse:
    """To the web app. What follows the # stays in the browser and is in no server's log."""
    return RedirectResponse(f"{url}/app/#/from-course/{'/'.join(parts)}", status_code=303)


@app.exception_handler(LaunchError)
async def _not_let_in(_: Request, exc: LaunchError) -> RedirectResponse:
    logger.warning("launch_refused", extra={"problem": exc.problem, "detail": str(exc)})
    return _into_app(tool().registration.url, "problem", exc.problem)


@app.api_route(
    "/lti/login", methods=["GET", "POST"], tags=["learning platforms"], include_in_schema=False
)
def lti_login(given: Sent) -> RedirectResponse:
    """The platform begins: send the browser back there, to prove who it is."""
    address, state = tool().login(given)
    answer = RedirectResponse(address, status_code=302)
    # It has to come back with a form sent by the platform's page: hence SameSite=None
    answer.set_cookie(
        Tool.cookie(state),
        state,
        max_age=STATE_SECONDS,
        path="/lti",
        secure=True,
        httponly=True,
        samesite="none",
    )
    return answer


@app.post("/lti/launch", tags=["learning platforms"], include_in_schema=False)
def lti_launch(request: Request, given: Sent) -> RedirectResponse:
    """The platform says who has come. If that holds, open the app for them."""
    name = Tool.cookie(given.get("state", ""))
    caller = tool().launch(given, request.cookies.get(name))
    request.state.caller = caller  # for the audit log
    answer = _into_app(tool().registration.url, desk().sessions.ticket(caller))
    answer.delete_cookie(name, path="/lti", secure=True, httponly=True, samesite="none")
    return answer


@app.get("/lti/keys", tags=["learning platforms"], include_in_schema=False)
def lti_keys() -> dict[str, list[Any]]:
    """Platforms ask for this address. Nothing is ever sent to them, so there is no key."""
    tool()
    return {"keys": []}


@v1.post("/lti/session", summary="The key for a visit from a course", tags=["learning platforms"])
def lti_session(req: TicketRequest) -> dict[str, str]:
    """A ticket works once, within a minute. The key works for eight hours."""
    key = desk().sessions.key(req.ticket)
    if key is None:
        raise HTTPException(status_code=404, detail="This link has been used or is too old.")
    return {"key": key}


# ── The study ─────────────────────────────────────────────────────────────────


@v1.get("/study", summary="What the study is about", tags=["study"])
def get_study(_: Participant) -> dict[str, Any]:
    """404 unless ``XAI_ED_STUDY_DIR`` names a study. Needs no key, like the rest of the study."""
    return study().welcome()


@v1.post("/study/join", summary="Agree and take part", status_code=201, tags=["study"])
def join_study(req: JoinRequest, _: Participant) -> dict[str, str]:
    """
    The code goes into the header ``X-Participant`` from now on. It is not stored and cannot be
    looked up again.
    """
    return {"code": study().join(req.experience, req.work, req.institution)}


@v1.get("/study/now", summary="The step a participant is at", tags=["study"])
def get_study_step(code: Participant) -> dict[str, Any]:
    """The software's estimate and the explanation are only here after the first decision."""
    return study().state(code)


@v1.post("/study/answer", summary="Answer the step, and get the next", tags=["study"])
def answer_study(req: StudyAnswer, code: Participant) -> dict[str, Any]:
    """409 when the step has been answered already; ask for ``/v1/study/now`` again."""
    return study().answer(code, req.step, req.support, req.sure, req.answers)


@v1.post("/study/stop", summary="Stop taking part", tags=["study"])
def stop_study(code: Participant) -> dict[str, Any]:
    return study().stop(code)


# ── Responsible AI results ────────────────────────────────────────────────────


@v1.get(
    "/equity",
    summary="Who is missed, who is flagged without need, what would help",
    tags=["results"],
)
def get_equity(_: AnyStaff) -> dict[str, Any]:
    return _found(svc().equity(), "equity")


@v1.get(
    "/advice-quality",
    summary="Is the advice worth its effort, and whom does it burden?",
    tags=["results"],
)
def get_advice_quality(_: AnyStaff) -> dict[str, Any]:
    return _found(svc().advice(), "advice")


@v1.get(
    "/models/{name}/curves", summary="Calibration, ROC and what a threshold does", tags=["results"]
)
def get_curves(name: str, _: AnyStaff) -> dict[str, Any]:
    return screens.curves(svc(), name)


@v1.get("/advice/effort", summary="What the plans ask of each group", tags=["results"])
def get_effort(model: ModelName, _: AnyStaff) -> list[dict[str, Any]]:
    """Median effort of this class's plans, alone and once support is in place."""
    return screens.effort_by_group(desk(), model)


@v1.get("/privacy", summary="What the models give away about their students", tags=["results"])
def get_privacy(_: AnyStaff) -> dict[str, Any]:
    return _found(svc().privacy(), "privacy")


@v1.get("/monitoring", summary="Every check of a new class, oldest first", tags=["results"])
def get_monitoring(
    _: AnyStaff, model: Annotated[str | None, Query()] = None
) -> list[dict[str, Any]]:
    return desk().checks(model)


v1.include_router(results)
v1.include_router(students)
app.include_router(v1)
app.include_router(results, include_in_schema=False)  # the older addresses
app.include_router(students, include_in_schema=False)
serve_screens(app, PROJECT_ROOT / "web" / "dist")
