"""
translator.py — Human-friendly explanation text for XAI-ED.

Two audience modes:
  - summarize_shap_to_text()  : Student view. Asset-based and growth-oriented: what is
                                working, and what could help most this week. It never
                                mentions circumstances a student does not choose
                                (stress, device reliability) and never shows a raw score.
  - summarize_for_instructor(): Instructor/advisor view. Calibrated probability, the
                                decision threshold, the conformal prediction set (refer
                                to a human when the model cannot tell), SHAP magnitudes,
                                structural factors with institutional responses, and the
                                counterfactual.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import COURSE_WEEKS, MISSING_RECORDS, STRUCTURAL_FEATURES


@dataclass(frozen=True)
class ExplanationConfig:
    # How many strengths / suggestions to mention in the student view
    top_k: int = 3


# Friendly names (instructor view, charts)
FRIENDLY_NAMES: dict[str, str] = {
    "study_time_min": "study time",
    "practice_completion_rate": "practice completion",
    "avg_quiz_score": "average quiz score",
    "quiz_attempts": "quiz attempts",
    "hint_usage_rate": "hint usage",
    "attendance_rate": "attendance",
    "days_since_last_activity": "days since last activity",
    "stress_index": "stress level",
    "prereq_mastery": "prerequisite mastery",
    "device_reliability": "device reliability",
}

# Student view: how a helpful factor is named ("What's working for you")
STUDENT_STRENGTHS: dict[str, str] = {
    "study_time_min": "the time you put into studying",
    "practice_completion_rate": "your practice work",
    "avg_quiz_score": "your quiz results",
    "quiz_attempts": "your quiz practice",
    "hint_usage_rate": "working through problems on your own",
    "attendance_rate": "your attendance",
    "days_since_last_activity": "your steady activity",
    "prereq_mastery": "your grasp of the prerequisite topics",
}

# Student view: one concrete, small next step per factor ("What could help most")
STUDENT_SUGGESTIONS: dict[str, str] = {
    "study_time_min": "add one short extra study session",
    "practice_completion_rate": "finish a few more practice problems",
    "avg_quiz_score": "revisit the quiz questions you found tricky",
    "quiz_attempts": "try a low-stakes practice quiz",
    "hint_usage_rate": "try each problem on your own first, then check a hint",
    "attendance_rate": "join the next few class sessions",
    "days_since_last_activity": "log in for a short session every couple of days",
    "prereq_mastery": "review the prerequisite topics",
}

# Instructor view: institutional responses to structural factors
# When the record behind a feature is missing, the helpful step is to complete it
STUDENT_SUGGESTIONS_MISSING: dict[str, str] = {
    "avg_quiz_score": (
        "take this week's quiz, even if you don't feel ready: it shows you and your "
        "instructor where to focus"
    ),
    "prereq_mastery": "take the placement check, so your instructor can point you to the right review",
}
STRUCTURAL_RESPONSES: dict[str, str] = {
    "device_reliability": "offer a loaner device or offline materials; allow flexible deadlines",
    "stress_index": "a supportive check-in; referral to student support services if wanted",
}

# Units / display suffixes for instructor view
FEATURE_UNITS: dict[str, str] = {
    "study_time_min": "min/wk",
    "practice_completion_rate": "",
    "avg_quiz_score": "/100",
    "quiz_attempts": "attempts",
    "hint_usage_rate": "",
    "attendance_rate": "",
    "days_since_last_activity": "days",
    "stress_index": "",
    "prereq_mastery": "",
    "device_reliability": "",
}

RISK_TIER_ORDER = ["High risk", "Elevated risk", "On track"]


def risk_tier(prob_mastery: float, threshold: float = 0.5) -> str:
    """
    Risk tier from the calibrated probability of mastery and the model's threshold.

    - High risk     : flagged, and more likely than not to miss mastery (P < 0.5)
    - Elevated risk : flagged (P < threshold), but P >= 0.5
    - On track      : not flagged

    Tiers always agree with the flag: every flagged student is High or Elevated risk.
    """
    if prob_mastery < threshold:
        return "High risk" if prob_mastery < 0.5 else "Elevated risk"
    return "On track"


# Backward-compatible alias
_risk_tier = risk_tier


def _as_pairs(feature_names: Sequence[str], shap_values) -> list[tuple[str, float]]:
    """(feature, SHAP) pairs from a sequence aligned with feature_names, or a mapping."""
    if isinstance(shap_values, Mapping):
        return [(f, float(np.ravel(shap_values.get(f, 0.0))[0])) for f in feature_names]
    return [(f, float(np.ravel(s)[0])) for f, s in zip(feature_names, shap_values, strict=True)]


def _is_missing(feature_values: Mapping[str, Any], feat: str) -> bool:
    """A value given as not recorded (NaN or None); an absent key says nothing."""
    if feat not in feature_values:
        return False
    value = feature_values[feat]
    if value is None:
        return True
    try:
        return bool(np.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def _value(feature_values: Mapping[str, Any], feat: str) -> str:
    if _is_missing(feature_values, feat):
        return "not recorded"
    return f"{float(feature_values.get(feat, float('nan'))):.2f}"


# Features recorded as a share of 0–1, shown as percentages
SHARES = (
    "practice_completion_rate",
    "hint_usage_rate",
    "attendance_rate",
    "prereq_mastery",
    "device_reliability",
)


def describe_value(feat: str, value: float) -> str:
    """A feature's value with its unit: ``72%``, ``180 min/wk``, ``0.40``."""
    if np.isnan(value):
        return "not recorded"
    if feat in SHARES:
        return f"{value:.0%}"
    unit = FEATURE_UNITS.get(feat, "")
    text = f"{value:.2f}" if feat == "stress_index" else f"{value:.0f}"
    return f"{text}{'' if unit.startswith('/') else ' '}{unit}".strip()


def describe_rule(rule: Any) -> str:
    """The conditions of a ``xai_ed.rules.Rule`` in words."""
    parts = []
    for c in rule.conditions:
        name = FRIENDLY_NAMES.get(c.feature, c.feature)
        if c.kind == "not recorded":
            parts.append(f"{name} not recorded")
        else:
            verb = "at most" if c.kind == "at most" else "above"
            parts.append(f"{name} {verb} {describe_value(c.feature, c.value)}")
    return _join(parts)


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def summarize_shap_to_text(
    feature_names: list[str],
    feature_values: dict[str, float],
    shap_values,
    predicted_prob_mastery: float,
    cfg: ExplanationConfig | None = None,
    threshold: float = 0.5,
) -> str:
    """
    Student-facing explanation built from SHAP contributions.

    Only behaviours a student can act on are mentioned; structural factors are
    left to the instructor view. A value that was not recorded (NaN in
    ``feature_values``) is never praised, and when its absence lowers the estimate the
    suggestion is to complete the record (take the quiz, the placement check).
    """
    cfg = cfg or ExplanationConfig()
    pairs = [
        (f, s)
        for f, s in _as_pairs(feature_names, shap_values)
        if f not in STRUCTURAL_FEATURES and f in STUDENT_SUGGESTIONS
    ]
    by_size = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)
    strengths = [
        STUDENT_STRENGTHS[f] for f, s in by_size if s > 0 and not _is_missing(feature_values, f)
    ][: cfg.top_k]
    suggestions = [
        STUDENT_SUGGESTIONS_MISSING.get(f, STUDENT_SUGGESTIONS[f])
        if _is_missing(feature_values, f)
        else STUDENT_SUGGESTIONS[f]
        for f, s in by_size
        if s < 0
    ][: cfg.top_k]

    if predicted_prob_mastery < threshold:
        parts = [
            "You're building toward mastery, and a little extra support now "
            "can make a real difference."
        ]
    else:
        parts = ["You're on track for mastery. Keep going!"]

    if strengths:
        parts.append(f"What's working for you: {_join(strengths)}.")
    if suggestions:
        parts.append("What could help most this week: " + "; ".join(suggestions) + ".")
    elif predicted_prob_mastery >= threshold:
        parts.append("What could help most this week: keep up your current routine.")

    parts.append(
        "This is an estimate based on patterns in past course data, not a judgement "
        "about you. Your instructor is happy to help you make a plan."
    )
    return " ".join(parts)


def _conformal_lines(conformal: Mapping[str, Any] | None) -> list[str]:
    """The prediction-set line of the instructor report (none without a conformal rule)."""
    if not conformal:
        return []
    outcomes = list(conformal.get("prediction_set", []))
    level = float(conformal["level"])
    shown = "{" + ", ".join(outcomes) + "}"
    verdict = "the model can decide" if len(outcomes) == 1 else "cannot tell, refer to a human"
    return [f"Conformal set: {shown} at {level:.0%} ({verdict})"]


def _confidence_lines(confidence: Any) -> list[str]:
    """How often refitted models agree on the main reason (none without refits)."""
    if confidence is None:
        return []
    n = confidence.n_refits
    return [
        f"Confidence   : same main factor in {round(confidence.same_main_reason * n)} of {n} "
        f"models trained on other halves of the students; ± is the {confidence.level:.0%} range"
    ]


def _missing_lines(feature_names: Sequence[str], feature_values: Mapping[str, Any]) -> list[str]:
    missing = [f for f in feature_names if _is_missing(feature_values, f)]
    if not missing:
        return []
    records = dict.fromkeys(MISSING_RECORDS.get(f, FRIENDLY_NAMES.get(f, f)) for f in missing)
    return [f"Not recorded : {', '.join(records)} (the absence is part of the estimate)"]


def summarize_for_instructor(
    feature_names: list[str],
    feature_values: dict[str, float],
    shap_values,
    predicted_prob_mastery: float,
    model_name: str,
    counterfactual: dict | None = None,
    cfg: ExplanationConfig | None = None,
    threshold: float = 0.5,
    output_space: str = "calibrated log-odds of mastery",
    conformal: Mapping[str, Any] | None = None,
    prediction_week: int | None = None,
    confidence: Any = None,
) -> str:
    """
    Technical explanation for instructors / academic advisors.

    Includes the risk tier, calibrated probability and threshold, the conformal
    prediction set when given (``XaiService.prediction(...)["conformal"]``), the top
    SHAP factors, structural factors with institutional responses, a recommended
    action, and the counterfactual summary. A student the conformal set cannot decide
    is referred to an advisor before any automatic action. ``prediction_week`` adds when
    the data was recorded (the end of that week of the course). Values that were not
    recorded (NaN) are shown as such, with the records they come from. ``confidence`` (a
    ``xai_ed.confidence.StudentConfidence``) adds the range of each top factor, and says
    which of them might as well point the other way.
    """
    tier = risk_tier(predicted_prob_mastery, threshold)
    flagged = predicted_prob_mastery < threshold
    pairs = _as_pairs(feature_names, shap_values)
    top_factors = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)[:5]

    lines = [
        f"=== INSTRUCTOR REPORT (Model: {model_name.upper()}) ===",
        *(
            [f"Data as of   : end of week {prediction_week} of {COURSE_WEEKS}"]
            if prediction_week
            else []
        ),
        f"Risk tier    : {tier}{' (flagged for support)' if flagged else ''}",
        f"P(mastery)   : {predicted_prob_mastery:.3f} (calibrated; flagged below {threshold:.3f})",
        *_conformal_lines(conformal),
        *_missing_lines(feature_names, feature_values),
        f"SHAP units   : {output_space} (+ = toward on track)",
        *_confidence_lines(confidence),
        "",
        "Top 5 influential features (SHAP):",
    ]

    margins = {} if confidence is None else dict(zip(feature_names, confidence.margin, strict=True))
    for rank, (feat, sv) in enumerate(top_factors, start=1):
        unit = "" if _is_missing(feature_values, feat) else FEATURE_UNITS.get(feat, "")
        direction = "raises" if sv > 0 else "lowers"
        spread = f" ±{margins[feat]:.4f}" if feat in margins else ""
        doubt = "; uncertain" if feat in margins and abs(sv) <= margins[feat] else ""
        lines.append(
            f"  {rank}. {FRIENDLY_NAMES.get(feat, feat):<28}"
            f"value={_value(feature_values, feat)} {unit:<10}"
            f"SHAP={sv:+.4f}{spread}  ({direction} the estimate{doubt})"
        )

    lines.append("")
    lines.append("Structural factors (circumstances, not student choices):")
    structural = [(f, s) for f, s in pairs if f in STRUCTURAL_FEATURES and s < 0]
    if structural:
        for feat, sv in sorted(structural, key=lambda kv: kv[1]):
            if _is_missing(feature_values, feat):
                lines.append(
                    f"  - {FRIENDLY_NAMES.get(feat, feat)} (not recorded: no "
                    f"{MISSING_RECORDS.get(feat, 'record')}, SHAP {sv:+.4f}) lowers the "
                    "estimate. Consider: ask the student directly in a supportive check-in."
                )
                continue
            lines.append(
                f"  - {FRIENDLY_NAMES.get(feat, feat)} (value {_value(feature_values, feat)}, SHAP {sv:+.4f}) "
                f"lowers the estimate. Consider: {STRUCTURAL_RESPONSES.get(feat, 'institutional support')}."
            )
    else:
        lines.append("  - None of them lowers this estimate.")

    lines.append("")
    if conformal and conformal.get("refer_to_human"):
        rec = (
            "Refer to an advisor: the model cannot tell this student's outcome at "
            f"{float(conformal['level']):.0%} confidence, so a person should decide."
        )
    elif tier == "High risk":
        rec = "Reach out within 48 hours and offer a 1-on-1 support conversation."
    elif tier == "Elevated risk":
        rec = "Check in this week; review practice and attendance trends together."
    else:
        rec = "No action needed; acknowledge the student's progress."
    lines.append(f"Recommended action: {rec}")

    if counterfactual:
        lines.append("")
        status = counterfactual.get("status", "unknown")
        if status == "already_on_track":
            lines.append("Counterfactual: Student is already predicted on track.")
        elif status == "flipped":
            edits = counterfactual.get("edits", {})
            new_prob = counterfactual.get("new_prob", 0.0)
            edit_str = ", ".join(f"{FRIENDLY_NAMES.get(k, k)} -> {v:.2f}" for k, v in edits.items())
            lines.append(
                f"Counterfactual: Prediction moves to on track (p={new_prob:.2f}) with: {edit_str}."
            )
        elif status == "not_flipped":
            new_prob = counterfactual.get("new_prob", 0.0)
            lines.append(
                f"Counterfactual: Student-controllable changes alone do not reach on track "
                f"(best p={new_prob:.2f}). Structural support is likely needed."
            )

    return "\n".join(lines)
