"""
service.py — One read-side service for the API and the dashboard.

Both front ends used to carry their own copies of "load the models, load the split,
build an explainer, look up a stored SHAP row". ``XaiService`` owns all of that:

* models are loaded once, after their file hash is checked against the manifest;
* the train/test frames come from ``outputs/splits.json``, indexed by student_id;
* SHAP and LIME stores, explainers and metrics are loaded lazily and cached.

The service only reads artifacts. ``xai_ed.pipeline`` writes them.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .coalitions import interaction_values, marginal_values
from .confidence import (
    StudentConfidence,
    confidence_store_path,
    load_confidence_store,
    lookup_confidence,
)
from .config import (
    ALL_MODELS,
    DEMOGRAPHIC_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    Paths,
)
from .conformal import ConformalRule, conformal_rule
from .data_loader import load_audit_frame, load_split_frames
from .decision import decision_threshold
from .explain import ShapExplainer, load_shap_store, lookup_student_shap, shap_store_path
from .lime_explain import lime_store_path, load_lime_store, make_lime_explainer
from .manifest import read_manifest, verify_model_file
from .recourse import CausalModel, advice_path, support
from .rules import Rule, RuleFinder, SimilarStudents, similar_students
from .settings import Settings
from .train_model import TrainedModel, missing_flags
from .translator import risk_tier

logger = logging.getLogger(__name__)

# Rows sampled from the training split when a (legacy) model carries no background
LEGACY_BACKGROUND_SIZE = 200
# Students an unknown feature is averaged over for one student's interactions
INTERACTION_BACKGROUND = 50


class ModelNotFoundError(KeyError):
    """The requested model has not been trained, or its file failed verification."""


class DataNotLoadedError(RuntimeError):
    """The dataset or the stored split is missing."""


@dataclass(frozen=True)
class SplitData:
    """The stored split, indexed by student_id. ``audit_df`` is for fairness only."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    audit_df: pd.DataFrame | None = None

    @property
    def fairness_set(self) -> str:
        """Which students the fairness report is about: "audit", or "test" without them."""
        return "test" if self.audit_df is None else "audit"

    @property
    def fairness_df(self) -> pd.DataFrame:
        return self.test_df if self.audit_df is None else self.audit_df

    @property
    def demo_fairness(self) -> pd.DataFrame | None:
        cols = [c for c in DEMOGRAPHIC_COLUMNS if c in self.fairness_df.columns]
        return self.fairness_df[cols] if cols else None

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train_df[FEATURE_COLUMNS]

    @property
    def y_train(self) -> pd.Series:
        return self.train_df[TARGET_COLUMN]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test_df[FEATURE_COLUMNS]

    @property
    def y_test(self) -> pd.Series:
        return self.test_df[TARGET_COLUMN]

    @property
    def demo_test(self) -> pd.DataFrame | None:
        cols = [c for c in DEMOGRAPHIC_COLUMNS if c in self.test_df.columns]
        return self.test_df[cols] if cols else None


class XaiService:
    """Cached, read-only access to a set of XAI-ED artifacts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else Settings()
        self.paths = Paths(data_dir=self.settings.data_dir, outputs_dir=self.settings.outputs_dir)
        self._models: dict[str, TrainedModel] | None = None
        self._load_errors: dict[str, str] = {}
        self._data: SplitData | None = None
        self._data_loaded = False
        self._data_lock = threading.Lock()
        self._shap_stores: dict[str, pd.DataFrame | None] = {}
        self._lime_stores: dict[str, pd.DataFrame | None] = {}
        self._confidence_stores: dict[str, pd.DataFrame | None] = {}
        self._rule_finders: dict[str, RuleFinder] = {}
        self._shap_explainers: dict[str, ShapExplainer] = {}
        self._lime_explainer: Any = None
        self._conformal: dict[str, ConformalRule | None] = {}
        self._weekly: pd.DataFrame | None = None
        self._weekly_loaded = False
        self._causal: CausalModel | None = None

    # ── Models ────────────────────────────────────────────────────────────────

    def model_path(self, name: str) -> Path:
        return self.paths.models_dir / f"{name}.joblib"

    def models(self) -> dict[str, TrainedModel]:
        """Every trained model whose file passes verification, by name."""
        if self._models is None:
            import joblib

            models: dict[str, TrainedModel] = {}
            for name in ALL_MODELS:
                path = self.model_path(name)
                if not path.exists():
                    continue
                try:
                    verify_model_file(path)
                    obj = joblib.load(path)
                except Exception as exc:  # a broken or tampered file must not take the app down
                    logger.error("model_load_failed", extra={"model": name, "error": str(exc)})
                    self._load_errors[name] = str(exc)
                    continue
                # Older saves stored the bare pipeline instead of the TrainedModel wrapper
                models[name] = obj if isinstance(obj, TrainedModel) else TrainedModel(name, obj)
            self._models = models
            logger.info("models_loaded", extra={"models": sorted(models)})
        return self._models

    @property
    def model_names(self) -> list[str]:
        return list(self.models())

    @property
    def load_errors(self) -> dict[str, str]:
        self.models()
        return dict(self._load_errors)

    def model(self, name: str) -> TrainedModel:
        models = self.models()
        if name not in models:
            reason = self._load_errors.get(name)
            detail = (
                f"Model '{name}' could not be loaded: {reason}"
                if reason
                else f"Model '{name}' not found. Available: {sorted(models)}. "
                "Train it first with `make train` (or `xai-ed run`)."
            )
            raise ModelNotFoundError(detail)
        return models[name]

    def manifest(self, name: str) -> dict[str, Any] | None:
        return read_manifest(self.model_path(name))

    # ── Data ──────────────────────────────────────────────────────────────────

    def data(self) -> SplitData | None:
        """The stored split, or None when the dataset has not been generated."""
        with self._data_lock:  # two first requests at once: the second waits for the data
            if not self._data_loaded:
                if self.paths.dataset_path.exists():
                    train_df, test_df = load_split_frames(
                        self.paths.dataset_path, self.paths.splits_path
                    )
                    audit_df = load_audit_frame(self.paths.dataset_path, self.paths.splits_path)
                    self._data = SplitData(train_df=train_df, test_df=test_df, audit_df=audit_df)
                self._data_loaded = True
        return self._data

    def require_data(self) -> SplitData:
        data = self.data()
        if data is None:
            raise DataNotLoadedError(
                f"No dataset at {self.paths.dataset_path}. Run `make data` (or `xai-ed data`)."
            )
        return data

    def matched_flag_rate(self) -> float:
        """
        The share of students each model flags when models are compared at one
        operating point: ``settings.matched_flag_rate``, or else the share of at-risk
        students in the training data (so the test set does not choose it).
        """
        if self.settings.matched_flag_rate is not None:
            return float(self.settings.matched_flag_rate)
        return float(np.mean(self.require_data().y_train.to_numpy() == 0))

    def metrics(self) -> dict[str, Any]:
        """``metrics/metrics.json`` written by the evaluate stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "metrics.json")

    def timeline(self) -> dict[str, Any]:
        """``metrics/timeline.json`` written by the timeline stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "timeline.json")

    def missing_data(self) -> dict[str, Any]:
        """``metrics/missing.json`` written by the missing-data stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "missing.json")

    def nested_cv(self) -> dict[str, Any]:
        """``metrics/nested_cv.json`` written by the nested stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "nested_cv.json")

    def explanation_quality(self) -> dict[str, Any]:
        """``metrics/explanation_quality.json`` written by the quality stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "explanation_quality.json")

    def explanation_checks(self) -> dict[str, Any]:
        """``metrics/explanation_checks.json`` written by the checks stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "explanation_checks.json")

    def explanation_confidence(self) -> dict[str, Any]:
        """``metrics/explanation_confidence.json`` written by the confidence stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "explanation_confidence.json")

    def explanation_methods(self) -> dict[str, Any]:
        """``metrics/explanation_methods.json`` written by the methods stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "explanation_methods.json")

    def equity(self) -> dict[str, Any]:
        """``metrics/equity.json`` written by the equity stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "equity.json")

    def advice(self) -> dict[str, Any]:
        """``metrics/advice.json`` written by the advice stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "advice.json")

    def privacy(self) -> dict[str, Any]:
        """``metrics/privacy.json`` written by the privacy stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "privacy.json")

    def student_advice(self, model_name: str, student_id: str) -> dict[str, Any] | None:
        """
        The least-effort advice stored for a flagged test student, or None: not flagged, not a
        test student, or the stage has not run for this model as it is now.
        """
        found: dict[str, Any] | None = self.all_advice(model_name).get(str(student_id))
        return found

    def all_advice(self, model_name: str) -> dict[str, Any]:
        """The stored advice by student ID; {} when it was made for another model or threshold."""
        stored = self._read_json(advice_path(self.paths.explanations_dir, model_name))
        if stored.get("threshold") != float(self.model(model_name).pipeline.threshold_):
            return {}
        students: dict[str, Any] = stored["students"]
        return students

    def benchmarks(self) -> dict[str, Any]:
        """``metrics/benchmarks.json`` written by the benchmark stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "benchmarks.json")

    def leaderboard(self) -> list[dict[str, Any]]:
        """Every dataset's board, the simulated course first (``xai_ed.benchmark``)."""
        from .benchmark import leaderboard

        return leaderboard(self.metrics(), self.fairness_report(), self.benchmarks())

    def weekly(self, student_id: str) -> pd.DataFrame | None:
        """
        A student's weekly records up to the prediction week, or None when there are none
        (the legacy simulator) or they do not add up to the dataset.
        """
        weekly = self._all_weeks()
        if weekly is None:
            return None
        rows = weekly[weekly[ID_COLUMN] == student_id]
        rows = rows[rows["week"] <= self.settings.prediction_week]
        return rows.set_index("week") if len(rows) else None

    def weekly_typical(self) -> pd.DataFrame | None:
        """Every week's medians over all the students, up to the prediction week."""
        weekly = self._all_weeks()
        if weekly is None:
            return None
        weekly = weekly[weekly["week"] <= self.settings.prediction_week]
        return weekly.drop(columns=ID_COLUMN).groupby("week").median()

    def _all_weeks(self) -> pd.DataFrame | None:
        if not self._weekly_loaded:
            self._weekly, self._weekly_loaded = self._load_weekly(), True
        return self._weekly

    def _load_weekly(self) -> pd.DataFrame | None:
        from .timeline import load_weekly, weekly_matches

        data = self.data()
        if data is None or not self.paths.weekly_path.exists():
            return None
        weekly = load_weekly(self.paths.weekly_path)
        full = pd.concat([data.train_df, data.test_df])
        if not weekly_matches(full, weekly, self.settings.prediction_week):
            logger.warning(
                "weekly_records_mismatch",
                extra={"path": str(self.paths.weekly_path), "week": self.settings.prediction_week},
            )
            return None
        return weekly

    def fairness_report(self) -> dict[str, Any]:
        """``metrics/fairness.json`` written by the fairness stage, or {}."""
        return self._read_json(self.paths.metrics_dir / "fairness.json")

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    # ── Explanations ──────────────────────────────────────────────────────────

    def shap_store(self, name: str) -> pd.DataFrame | None:
        if name not in self._shap_stores:
            self._shap_stores[name] = load_shap_store(
                shap_store_path(self.paths.explanations_dir, name)
            )
        return self._shap_stores[name]

    def lime_store(self, name: str) -> pd.DataFrame | None:
        if name not in self._lime_stores:
            self._lime_stores[name] = load_lime_store(
                lime_store_path(self.paths.explanations_dir, name)
            )
        return self._lime_stores[name]

    def shap_explainer(self, name: str) -> ShapExplainer:
        """Exact SHAP explainer for a model (raises ValueError if SHAP cannot explain it)."""
        if name not in self._shap_explainers:
            model = self.model(name).pipeline
            background = None
            # Calibrated models carry their own training background; legacy pipelines don't.
            data = self.data()
            if not hasattr(model, "background_") and data is not None:
                n = min(LEGACY_BACKGROUND_SIZE, len(data.X_train))
                background = data.X_train.sample(n=n, random_state=self.settings.random_state)
            self._shap_explainers[name] = ShapExplainer(model, background=background)
        return self._shap_explainers[name]

    def lime_explainer(self) -> Any:
        """LIME explainer whose sampling statistics come from the training split."""
        if self._lime_explainer is None:
            X_train = self.require_data().X_train
            self._lime_explainer = make_lime_explainer(
                X_train.to_numpy(dtype=float),
                FEATURE_COLUMNS,
                random_state=self.settings.random_state,
            )
        return self._lime_explainer

    def student_shap(
        self, name: str, student_id: str, x_row: pd.DataFrame
    ) -> tuple[np.ndarray, float, str]:
        """
        Full SHAP vector for one student: the stored row for ``student_id`` when it was
        produced by this model, else computed live. Returns (values, base_value, source).
        """
        values, base_value, source = lookup_student_shap(
            self.shap_store(name), self.shap_explainer(name), student_id, x_row, FEATURE_COLUMNS
        )
        return np.asarray(values, dtype=float), float(base_value), str(source)

    def student_confidence(
        self, name: str, student_id: str, x_row: pd.DataFrame
    ) -> StudentConfidence | None:
        """
        How sure the student's SHAP values are (``xai_ed.confidence``), for a test student
        with their recorded features; None for anyone else, whom no refit has explained.
        """
        if name not in self._confidence_stores:
            self._confidence_stores[name] = load_confidence_store(
                confidence_store_path(self.paths.explanations_dir, name)
            )
        output = float(self.shap_explainer(name).model_output(x_row[FEATURE_COLUMNS])[0])
        store = self._confidence_stores[name]
        return lookup_confidence(store, student_id, output, FEATURE_COLUMNS)

    def student_rule(self, name: str, x_row: pd.DataFrame) -> Rule:
        """The short rule that decides this student's prediction (``xai_ed.rules``)."""
        model = self.model(name).pipeline
        threshold = decision_threshold(model)

        def flagged(X: pd.DataFrame) -> np.ndarray:
            return np.asarray(model.predict_proba(X)[:, 1] < threshold)

        if name not in self._rule_finders:
            X_train = self.require_data().X_train
            self._rule_finders[name] = RuleFinder(X_train, flagged(X_train))
        x_row = x_row[FEATURE_COLUMNS]
        return self._rule_finders[name].find(x_row.iloc[0], bool(flagged(x_row)[0]))

    def student_peers(self, x_row: pd.DataFrame) -> SimilarStudents:
        """What similar training students who succeeded did (``xai_ed.rules``)."""
        data = self.require_data()
        return similar_students(data.X_train, data.y_train, x_row[FEATURE_COLUMNS].iloc[0])

    def student_interactions(self, name: str, x_row: pd.DataFrame) -> np.ndarray:
        """
        Shapley interaction values (features × features) against a few background students:
        a pair's effect is split between its two cells (``xai_ed.coalitions``).
        """
        model = self.model(name).pipeline
        background = getattr(model, "background_", None)
        if background is None:
            background = self.require_data().X_train
        background = background[FEATURE_COLUMNS].iloc[:INTERACTION_BACKGROUND]
        output = self.shap_explainer(name).model_output
        v = marginal_values(output, x_row[FEATURE_COLUMNS], background)
        return np.asarray(interaction_values(v)[0])

    def student_lime(self, name: str, student_id: str, p_mastery: float) -> np.ndarray | None:
        """Stored LIME weights for one student, or None if absent or from another model."""
        store = self.lime_store(name)
        if store is None or student_id not in store.index:
            return None
        if "p_mastery" in store.columns:
            stored_p = store.loc[student_id, ["p_mastery"]].to_numpy(dtype=float)[0]
            if abs(stored_p - p_mastery) > 1e-6:
                return None  # computed with a different model
        return np.asarray(store.loc[student_id, FEATURE_COLUMNS].to_numpy(dtype=float))

    # ── What if ───────────────────────────────────────────────────────────────

    def _follow(self, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
        """``after`` with what the changes cause, as the advice stage counts it."""
        if self._causal is None:
            self._causal = CausalModel(self.require_data().X_train)
        values = self._causal.follow(before.to_numpy(float), after.to_numpy(float))
        return pd.DataFrame(values, index=after.index, columns=after.columns)

    def with_support(self, x: pd.DataFrame) -> pd.DataFrame:
        """The students once the institution has done its part (``xai_ed.recourse.support``)."""
        x = x[FEATURE_COLUMNS].astype(float)
        return self._follow(x, support(x)[0])

    def with_changes(self, x: pd.DataFrame, changes: Mapping[str, float]) -> pd.DataFrame:
        """The students after ``changes`` to their habits, and what those lead to."""
        x = x[FEATURE_COLUMNS].astype(float)
        return self._follow(x, x.assign(**{str(f): float(v) for f, v in changes.items()}))

    # ── Decisions ─────────────────────────────────────────────────────────────

    def conformal(self, name: str) -> ConformalRule | None:
        """
        The model's conformal rule at ``settings.conformal_alpha``, from its out-of-fold
        training predictions; None for a (legacy) model without them.
        """
        if name not in self._conformal:
            try:
                rule: ConformalRule | None = conformal_rule(
                    self.model(name).pipeline, self.settings.conformal_alpha
                )
            except ValueError:
                rule = None
            self._conformal[name] = rule
        return self._conformal[name]

    def prediction(self, name: str, X: pd.DataFrame) -> dict[str, Any]:
        """
        Calibrated probability, threshold and decision for the first row of ``X``, with
        the conformal prediction set and whether to refer the student to a human.
        ``missing_features`` lists the values not recorded (NaN); ``missing_note`` warns
        when the model never saw one of them missing in training, so it has no flag for
        it and treats the student as typical there.
        """
        model = self.model(name).pipeline
        prob = float(model.predict_proba(X)[:, 1][0])
        threshold = decision_threshold(model)
        flagged = prob < threshold
        out: dict[str, Any] = {
            "prediction": "at-risk" if flagged else "on-track",
            "flagged_at_risk": flagged,
            "mastery_probability": round(prob, 4),
            "at_risk_probability": round(1.0 - prob, 4),
            "decision_threshold": round(threshold, 4),
            "risk_tier": risk_tier(prob, threshold),
        }
        rule = self.conformal(name)
        if rule is not None:
            out["conformal"] = rule.for_student(prob)
        row = X.iloc[0]
        missing = [f for f in FEATURE_COLUMNS if f in row.index and pd.isna(row[f])]
        out["missing_features"] = missing
        has_flag = {FEATURE_COLUMNS[j] for j in missing_flags(model)}
        unseen = [f for f in missing if f not in has_flag]
        if unseen:
            out["missing_note"] = (
                f"The model never saw {', '.join(unseen)} missing in training, so it filled "
                f"{'it' if len(unseen) == 1 else 'them'} with the training median and treats "
                "the student as typical there."
            )
        return out
