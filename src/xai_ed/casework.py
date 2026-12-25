"""
casework.py — What the API and the dashboard need to work with students, in one place.

``Casework`` puts the read-only artifacts (``XaiService``) together with what people add to
them: decisions and contests (``xai_ed.oversight``), monitoring checks (``xai_ed.monitoring``)
and access keys (``xai_ed.access``). Everything it writes is append-only and lies under
``outputs/oversight``, ``outputs/monitoring`` and ``outputs/audit``.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .access import Caller, KeyRing, Sessions
from .caseload import Order, build_caseload
from .config import FEATURE_COLUMNS, TARGET_COLUMN
from .equity import INTERSECTION, group_labels, ses_cuts
from .intake import Intake
from .monitoring import check_batch, history, record
from .narrative import Audience, Facts, Narrative, gather, narrate
from .oversight import OversightLog
from .pdf import class_pdf, student_pdf
from .service import XaiService
from .writer import writer_from

KEPT_TEXTS = 5000  # texts of a writer that are remembered


class UnknownStudentError(KeyError):
    """No test student has this ID."""


class Casework:
    """Students, the people who work with them, and the record of what they decided."""

    def __init__(self, service: XaiService) -> None:
        self.service = service
        cfg = service.settings
        # People from outside come to a study or from a learning platform. Then nothing else is
        # open, even without a key file
        outside = cfg.study_dir is not None or cfg.lti_file is not None
        self.keys = KeyRing(cfg.api_keys_file, closed=outside)
        self.sessions = Sessions()
        self.log = OversightLog(cfg.outputs_dir / "oversight" / "log.jsonl")
        self.monitoring_path = cfg.outputs_dir / "monitoring" / "history.jsonl"
        self.audit_path = cfg.outputs_dir / "audit" / "requests.jsonl"
        self.writer = writer_from(cfg)
        self._texts: dict[tuple[Facts, str, str], Narrative] = {}
        self._audit_lock = threading.Lock()

    def caller(self, key: str | None) -> Caller | None:
        """Who holds ``key``, their own or the one for a visit from a learning platform."""
        return self.keys.caller(key) or self.sessions.caller(key)

    # ── One student ───────────────────────────────────────────────────────────

    def student(self, student_id: str) -> pd.DataFrame:
        """A test student's recorded features, as one row."""
        X = self.service.require_data().X_test
        if student_id not in X.index:
            raise UnknownStudentError(f"There is no student {student_id!r}.")
        return X.loc[[student_id]]

    def knows(self, student_id: str) -> bool:
        """Is this a student of the class?"""
        return student_id in self.service.require_data().X_test.index

    def facts(self, model: str, student_id: str, audience: Audience) -> Facts:
        """What may be said about a student to this audience."""
        x = self.student(student_id)
        shap, _, _ = self.service.student_shap(model, student_id, x)
        fields = self.service.prediction(model, x)
        sure = self.service.student_confidence(model, student_id, x)
        return gather(
            _plain(x),
            shap,
            fields["flagged_at_risk"],
            audience,
            advice=self.service.student_advice(model, student_id),
            margin=None if sure is None else sure.margin,
            probability=fields["mastery_probability"],
            threshold=fields["decision_threshold"],
        )

    def narrative(
        self, model: str, student_id: str, audience: Audience, language: str = "en"
    ) -> Narrative:
        """
        The student's explanation in sentences, checked against the facts. A writer words the
        same facts once: a student who opens the page again reads the same text.
        """
        facts = self.facts(model, student_id, audience)
        if self.writer is None:
            return narrate(facts, audience, language)
        known = self._texts.get((facts, audience, language))
        if known is None:
            known = narrate(facts, audience, language, self.writer)
            if not any("the writer failed" in reason for reason in known.rejected_for):
                if len(self._texts) >= KEPT_TEXTS:
                    self._texts.clear()
                self._texts[facts, audience, language] = known
        return known

    def student_page(
        self, model: str, student_id: str, audience: Audience, language: str = "en"
    ) -> bytes:
        """The student's page as a PDF."""
        x = self.student(student_id)
        shap, _, _ = self.service.student_shap(model, student_id, x)
        return student_pdf(
            student_id,
            self.narrative(model, student_id, audience, language),
            audience,
            _plain(x),
            shap,
            FEATURE_COLUMNS,
            self.service.prediction(model, x),
            language=language,
        )

    # ── The class ─────────────────────────────────────────────────────────────

    def groups(self) -> pd.DataFrame | None:
        """The demographic groups of the test students, with the training students' SES thirds."""
        data = self.service.require_data()
        if data.demo_test is None or "ses_index" not in data.train_df:
            return None
        return group_labels(data.demo_test, ses_cuts(data.train_df["ses_index"]))

    def caseload(
        self, model: str, order: Order = "need", capacity: int | None = None
    ) -> pd.DataFrame:
        """The students of the test class who need attention, most pressing first."""
        pipeline = self.service.model(model).pipeline
        X = self.service.require_data().X_test
        p = pd.Series(pipeline.predict_proba(X)[:, 1], index=X.index.astype(str))
        rule = self.service.conformal(model)
        uncertain = pd.Series(
            [rule is not None and rule.for_student(v)["refer_to_human"] for v in p], index=p.index
        )
        return build_caseload(
            p,
            float(pipeline.threshold_),
            self.service.all_advice(model),
            uncertain,
            decisions=self.log.latest_decisions(),
            contested={c["student_id"] for c in self.log.contests() if c["answer"] is None},
            order=order,
            capacity=capacity if capacity is not None else self.service.settings.advisor_capacity,
        )

    def class_page(self, model: str) -> bytes:
        """The test class as a PDF, naming nobody."""
        data = self.service.require_data()
        pipeline = self.service.model(model).pipeline
        checks, groups = self.checks(model), self.groups()
        return class_pdf(
            "Class report",
            pipeline.predict_proba(data.X_test)[:, 1],
            float(pipeline.threshold_),
            None if groups is None else groups.drop(columns=INTERSECTION),
            checks[-1]["findings"] if checks else (),
            model,
        )

    def score(self, model: str, intake: Intake) -> list[dict[str, Any]]:
        """The prediction for every usable row of a class list."""
        self.service.model(model)
        X = intake.students
        return [
            {"student_id": str(sid)} | self.service.prediction(model, X.iloc[[i]])
            for i, sid in enumerate(X.index)
        ]

    # ── Monitoring ────────────────────────────────────────────────────────────

    def check(
        self,
        model: str,
        X_new: pd.DataFrame,
        label: str,
        y_new: pd.Series | None = None,
        groups: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Compare a new class with the training students, and keep the result."""
        data = self.service.require_data()
        saved = self.service.metrics().get(model, {}).get("metrics", {})
        explainer = self.service.shap_explainer(model)
        result = check_batch(
            self.service.model(model).pipeline,
            data.X_train,
            X_new,
            lambda X: explainer.explain(X[FEATURE_COLUMNS]).values,
            y_new,
            groups,
            {k: saved[k] for k in ("roc_auc", "at_risk_recall") if k in saved},
        )
        return record(result, self.monitoring_path, label, model)

    def check_file(self, model: str, path: str | Path, label: str) -> dict[str, Any]:
        """``check`` for a CSV, whose outcome and group columns are used when it has them."""
        from .intake import read_students

        intake = read_students(path)
        if not len(intake.students):
            raise ValueError("No row of the file can be used.")
        extra = pd.read_csv(path, dtype={"student_id": str}).set_index("student_id")
        extra = extra.loc[intake.students.index]
        y = extra.get(TARGET_COLUMN)
        groups = None
        train = self.service.require_data().train_df
        if {"ses_index", "first_gen", "gender"} <= set(extra) and "ses_index" in train:
            groups = group_labels(extra, ses_cuts(train["ses_index"]))
        return self.check(model, intake.students, label, y, groups)

    def checks(self, model: str | None = None) -> list[dict[str, Any]]:
        """Every monitoring check so far, oldest first."""
        return [c for c in history(self.monitoring_path) if model in (None, c["model"])]

    # ── Audit ─────────────────────────────────────────────────────────────────

    def audit(self, **fields: Any) -> None:
        """One line per request: who asked for what, and when. Never the answer."""
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"at": datetime.now(UTC).isoformat(timespec="milliseconds"), **fields})
        with self._audit_lock, self.audit_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _plain(x: pd.DataFrame) -> dict[str, float | None]:
    """A row as numbers, with None for what was not recorded."""
    row = x[FEATURE_COLUMNS].iloc[0].astype(float)
    return {str(f): None if np.isnan(v) else float(v) for f, v in row.items()}
