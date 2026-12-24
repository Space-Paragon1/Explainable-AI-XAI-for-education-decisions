"""
screens.py — What each screen of the web app needs, in one answer.

``web/`` holds the screens. They only show what comes from here, so every number on them is
computed in one place and tested in Python. Two rules shape the answers:

* A student's page carries no score, label or rank, and nothing about circumstances they did
  not choose; there is no field that a careless screen could show by mistake.
* Counts about a few people are withheld (``MIN_DECISIONS``), because they could name someone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .caseload import Order, build_caseload
from .casework import Casework
from .confidence import is_firm
from .config import (
    FEATURE_COLUMNS,
    GLASS_BOX_MODELS,
    MODEL_LABELS,
    STRUCTURAL_FEATURES,
    TRUE_P_COLUMN,
)
from .narrative import T
from .service import XaiService

DAY = 10  # students an advisor sees in a day when XAI_ED_ADVISOR_CAPACITY is not set
MIN_DECISIONS = 10  # decisions a group needs before its share is shown
AXES = ("ses_index", "first_gen")
WEEKLY = {  # the weekly file's name for each record a chart can show
    "study_time_min": "study_time_min",
    "avg_quiz_score": "quiz_score",
    "attendance_rate": "attendance_rate",
    "practice_completion_rate": "practice_completion_rate",
}
SWEEP = np.round(np.arange(0.02, 1.0, 0.02), 2)


def _number(v: Any, digits: int = 4) -> float | None:
    """A float for JSON, with None for what is missing or infinite."""
    return round(float(v), digits) if v is not None and np.isfinite(float(v)) else None


def _entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A log entry without the chain that protects it."""
    return {k: v for k, v in entry.items() if k not in ("previous", "hash")}


def about(service: XaiService) -> dict[str, Any]:
    """What the staff's screens need before they can start."""
    cfg = service.settings
    return {
        "models": [
            {"name": m, "label": MODEL_LABELS[m], "glass_box": m in GLASS_BOX_MODELS}
            for m in service.model_names
        ],
        "capacity": cfg.advisor_capacity or DAY,
        "prediction_week": cfg.prediction_week,
    }


def is_simulated(service: XaiService) -> bool:
    """Are the students made up? Only a simulator can write down their true chances."""
    data = service.data()
    legacy = service.settings.scenario == "legacy"  # the first simulator did not
    return legacy or data is None or TRUE_P_COLUMN in data.test_df


# ── The advisor ───────────────────────────────────────────────────────────────


def queue(
    desk: Casework, model: str, order: Order = "need", capacity: int | None = None
) -> list[dict[str, Any]]:
    """
    Every flagged student, with the last decision about them, if any. ``today`` marks the
    day's list: it keeps the students decided today, so nobody moves up while an advisor works.
    """
    service = desk.service
    pipeline = service.model(model).pipeline
    X = service.require_data().X_test
    p = pd.Series(pipeline.predict_proba(X)[:, 1], index=X.index.astype(str))
    rule = service.conformal(model)
    unsure = [rule is not None and rule.for_student(v)["refer_to_human"] for v in p]
    decisions = desk.log.latest_decisions()
    contested = {c["student_id"] for c in desk.log.contests() if c["answer"] is None}
    rows = build_caseload(
        p,
        float(pipeline.threshold_),
        service.all_advice(model),
        pd.Series(unsure, index=p.index),
        contested=contested,
        order=order,
    ).to_dict("records")
    free = capacity or service.settings.advisor_capacity or DAY
    now = datetime.now().astimezone().date()
    out = []
    for row in rows:
        decision = decisions.get(row["student_id"])
        made_today = (
            decision is not None
            and datetime.fromisoformat(decision["at"]).astimezone().date() == now
        )
        today = free > 0 and (decision is None or made_today or row["contested"])
        free -= today
        out.append(
            {
                **{str(k): v for k, v in row.items()},
                "effort": _number(row["effort"], 1),
                "today": today,
                "decision": None if decision is None else _entry(decision),
            }
        )
    return out


def student(desk: Casework, model: str, student_id: str, people: bool = True) -> dict[str, Any]:
    """
    One student for staff: the record, the reasons, the plan and the weeks. ``people`` adds
    what advisors decided and what the student said, which researchers do not see.
    """
    service = desk.service
    x = desk.student(student_id)
    typical = service.require_data().X_train.median()
    shap, _, _ = service.student_shap(model, student_id, x)
    sure = service.student_confidence(model, student_id, x)
    firm = None if sure is None else is_firm(shap, sure.margin)
    helped = service.with_support(x)
    out: dict[str, Any] = {
        "student_id": student_id,
        "model": model,
        "prediction": service.prediction(model, x),
        "record": [
            {
                "feature": f,
                "value": _number(x[f].iloc[0]),
                "typical": _number(typical[f]),
                "with_support": _number(helped[f].iloc[0]),
            }
            for f in FEATURE_COLUMNS
        ],
        "reasons": [
            {
                "feature": FEATURE_COLUMNS[i],
                "effect": round(float(shap[i]), 4),
                "firm": None if firm is None else bool(firm[i]),
                "margin": None if sure is None else round(float(sure.margin[i]), 4),
            }
            for i in np.argsort(-np.abs(shap))
        ],
        "advice": service.student_advice(model, student_id),
        "weeks": weeks(service, student_id),
    }
    if people:
        mine = [e for e in desk.log.entries() if e.get("student_id") == student_id]
        out["decisions"] = [_entry(e) for e in reversed(mine) if e["kind"] == "decision"]
        out["contests"] = contests(desk, student_id)
    return out


def contests(desk: Casework, student_id: str | None = None) -> list[dict[str, Any]]:
    """What students objected to, newest first, without the log's own fields."""
    return [
        _entry(c) | {"answer": None if c["answer"] is None else _entry(c["answer"])}
        for c in reversed(desk.log.contests(student_id))
    ]


def weeks(service: XaiService, student_id: str) -> list[dict[str, Any]]:
    """The student's weeks next to the typical student's; [] without weekly records."""
    own, typical = service.weekly(student_id), service.weekly_typical()
    if own is None or typical is None:
        return []
    typical = typical.reindex(own.index)
    return [
        {
            "week": int(week),
            "student": {f: _number(own[c].iloc[i]) for f, c in WEEKLY.items()},
            "typical": {f: _number(typical[c].iloc[i]) for f, c in WEEKLY.items()},
        }
        for i, week in enumerate(own.index)
    ]


def what_if(
    service: XaiService, model: str, x: pd.DataFrame, changes: Mapping[str, float], support: bool
) -> dict[str, Any]:
    """
    The estimate after ``changes`` and everything they cause, as the stored plans count it.
    ``enough`` means this model would no longer flag the student.
    """
    start = service.with_support(x) if support else x[FEATURE_COLUMNS].astype(float)
    after = service.with_changes(start, changes)
    fields = service.prediction(model, after)
    return {
        "enough": not fields["flagged_at_risk"],
        "at_risk_probability": fields["at_risk_probability"],
        "decision_threshold": fields["decision_threshold"],
        "refer_to_human": bool((fields.get("conformal") or {}).get("refer_to_human")),
        "record": {f: _number(after[f].iloc[0]) for f in FEATURE_COLUMNS},
    }


# ── The student ───────────────────────────────────────────────────────────────


def my_page(desk: Casework, model: str, student_id: str, language: str) -> dict[str, Any]:
    """
    A student's own page: the checked sentences sorted by what they are for, the records they
    can recognise and correct, and the conversation with their advisor.
    """
    facts = desk.facts(model, student_id, "student")
    text = desk.narrative(model, student_id, "student", language)
    steps = {f: (a, b) for f, a, b in facts.actions}
    close = {"kind": "close", "text": T[language]["close"]}
    parts: list[dict[str, Any]] = []
    for i, (sentence, (feature, way)) in enumerate(zip(text.sentences, text.about, strict=True)):
        if way == "action":
            parts.append({"kind": "step", "text": sentence, "feature": feature})
            if feature in steps:
                parts[-1] |= {"from": steps[feature][0], "to": steps[feature][1]}
        elif way is not None:
            parts.append({"kind": "strength", "text": sentence, "feature": feature})
        elif i == 0:
            parts.append({"kind": "open", "text": sentence})
        elif sentence != close["text"]:
            parts.append({"kind": "support", "text": sentence})
    parts.append(close)  # always: an outside writer may leave it out
    x = desk.student(student_id).iloc[0]
    return {
        "student_id": student_id,
        "language": language,
        "parts": parts,
        "record": [
            {"feature": f, "value": _number(x[f])}
            for f in FEATURE_COLUMNS
            if f not in STRUCTURAL_FEATURES
        ],
        "contests": contests(desk, student_id),
    }


# ── The equity officer ────────────────────────────────────────────────────────


def effort_by_group(desk: Casework, model: str) -> list[dict[str, Any]]:
    """
    What the plans ask of the flagged students of each group. The two efforts are medians over
    the same students, those with a plan both before and after support, so they can be compared.
    """
    groups = desk.groups()
    if groups is None:
        return []
    rows = []
    for sid, advice in desk.service.all_advice(model).items():
        after = advice["after_support"]
        alone = advice["options"][0]["effort"] if advice["options"] else np.nan
        left = alone if after is None else np.nan  # nothing to offer: all of it is left
        if after is not None:
            left = 0.0 if after["enough"] else (after["option"] or {}).get("effort", np.nan)
        rows.append({"student_id": sid, "alone": alone, "left": left})
    if not rows:
        return []
    table = pd.DataFrame(rows).set_index("student_id").join(groups.rename(index=str))
    out = []
    for axis in AXES:
        for name, own in table.groupby(axis, sort=False):
            both = own.dropna(subset=["alone", "left"])
            enough = len(both) >= MIN_DECISIONS
            out.append(
                {
                    "axis": axis,
                    "group": str(name),
                    "flagged": len(own),
                    "with_plan": len(both),
                    "no_plan": int(own[["alone", "left"]].isna().all(axis=1).sum()),
                    "effort": _number(both["alone"].median(), 1) if enough else None,
                    "effort_left": _number(both["left"].median(), 1) if enough else None,
                }
            )
    return out


def decisions_by_group(desk: Casework, model: str) -> dict[str, Any]:
    """
    How often advisors said no to a student the model flagged, and why, by group. Each student
    counts once, with the last decision. No advisor is named.
    """
    last = [d for d in desk.log.latest_decisions().values() if d["model"] == model and d["flagged"]]
    refused = [d for d in last if not d["support"]]
    reasons = pd.Series([d["reason"] for d in refused], dtype=object).value_counts()
    groups, rows = desk.groups(), []
    if groups is not None:
        own = groups.rename(index=str)
        table = pd.DataFrame(
            {"no": [not d["support"] for d in last]}, index=[d["student_id"] for d in last]
        ).join(own, how="inner")
        for axis in AXES:
            for name in own[axis].unique():
                no = table.loc[table[axis] == name, "no"].astype(float)
                shown = len(no) >= MIN_DECISIONS
                rows.append(
                    {
                        "axis": axis,
                        "group": str(name),
                        "decided": len(no) if shown else None,
                        "said_no": _number(no.mean()) if shown else None,
                    }
                )
    return {
        "decided": len(last),
        "said_no": len(refused),
        "reasons": {str(k): int(v) for k, v in reasons.items()},
        "groups": rows,
        "min_decisions": MIN_DECISIONS,
    }


# ── The researcher ────────────────────────────────────────────────────────────


def flagged(desk: Casework, model: str) -> list[dict[str, Any]]:
    """The flagged students with their groups, and nothing anybody decided or said."""
    service, groups = desk.service, desk.groups()
    named = None if groups is None else groups.rename(index=str)
    threshold = float(service.model(model).pipeline.threshold_)
    out = []
    for row in queue(desk, model):
        p = 1 - row["at_risk"]
        out.append(
            {
                "student_id": row["student_id"],
                "p_mastery": round(p, 4),
                "below_by": round(threshold - p, 4),
                "effort": row["effort"],
                "next_step": row["next_step"],
                "model_cannot_tell": row["model_cannot_tell"],
                "groups": []
                if named is None
                else [str(named.loc[row["student_id"], a]) for a in AXES],
            }
        )
    return sorted((r for r in out if r["below_by"] > 0), key=lambda r: r["p_mastery"])


def curves(service: XaiService, model: str, bins: int = 10) -> dict[str, Any]:
    """
    The test students behind three charts: is a stated chance the share that happens
    (``calibration``, equal-sized bins), what every threshold would do (``sweep``), and how
    well the model tells students apart (``roc``).
    """
    from sklearn.metrics import roc_curve

    data, pipeline = service.require_data(), service.model(model).pipeline
    p = pipeline.predict_proba(data.X_test)[:, 1]
    y = data.y_test.to_numpy(int)
    needless, caught, _ = roc_curve(1 - y, 1 - p)
    parts: Sequence[np.ndarray] = np.array_split(np.argsort(p, kind="stable"), bins)
    threshold = float(pipeline.threshold_)

    def harms(t: float) -> dict[str, float]:
        below = p < t
        return {
            "threshold": round(t, 4),
            "missed_support": round(float((~below)[y == 0].mean()), 4),
            "needless_flag": round(float(below[y == 1].mean()), 4),
        }

    return {
        "model": model,
        "n": len(y),
        "calibration": [
            {"said": round(float(p[i].mean()), 4), "happened": round(float(y[i].mean()), 4)}
            for i in parts
            if len(i)
        ],
        "roc": [
            {"needless": round(float(a), 4), "caught": round(float(b), 4)}
            for a, b in zip(needless, caught, strict=True)
        ],
        "sweep": [harms(float(t)) for t in SWEEP],
        "in_use": harms(threshold),
    }
