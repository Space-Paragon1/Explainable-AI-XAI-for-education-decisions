"""Instructor Report page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ui.context import get_context, get_service, student_confidence, student_shap
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.translator import (
    summarize_for_instructor,
)

ctx = get_context()
selected_model_name, trained, model_pipeline = ctx.model_name, ctx.trained, ctx.pipeline
df_train, df_test, X_test, y_test, demo_test = (
    ctx.df_train,
    ctx.df_test,
    ctx.X_test,
    ctx.y_test,
    ctx.demo_test,
)
n_students, test_ids, threshold = ctx.n_students, ctx.test_ids, ctx.threshold
student_id, student_df, student_row = ctx.student_id, ctx.student_df, ctx.student_row
student_true, student_prob = ctx.student_true, ctx.student_prob
student_pred, student_tier = ctx.student_pred, ctx.student_tier
all_models = get_service().models()

st.subheader(f"Instructor Report — Student {student_id}")

shap_vals_r, shap_base_r, shap_source_r = student_shap(selected_model_name, student_id, student_df)
with st.spinner("Generating counterfactual for instructor report..."):
    cf = generate_counterfactual(model_pipeline, student_row.copy())

confidence_r = student_confidence(selected_model_name, student_id, student_df)
explainer_r = get_service().shap_explainer(selected_model_name)
report = summarize_for_instructor(
    FEATURE_COLUMNS,
    student_row.to_dict(),
    shap_vals_r,
    student_prob,
    model_name=selected_model_name,
    counterfactual=cf,
    threshold=threshold,
    output_space=explainer_r.output_space,
    conformal=ctx.student_conformal,
    prediction_week=get_service().settings.prediction_week,
    confidence=confidence_r,
)
st.code(report, language=None)
st.caption(f"SHAP values for student {student_id} ({shap_source_r}).")

report_json = {
    "student_id": student_id,
    "model": selected_model_name,
    "mastery_probability": student_prob,
    "decision_threshold": threshold,
    "risk_tier": student_tier,
    "conformal": ctx.student_conformal,
    "predicted": "on-track" if student_pred else "at-risk",
    "true_label": "on-track" if student_true else "at-risk",
    # null: not recorded (NaN is not valid JSON)
    "feature_values": {
        k: None if pd.isna(v) else float(v) for k, v in student_row.to_dict().items()
    },
    "shap_output_space": explainer_r.output_space,
    "shap_base_value": float(shap_base_r),
    "shap_values": {f: float(v) for f, v in zip(FEATURE_COLUMNS, shap_vals_r, strict=True)},
    # Half the width of each value's range; null when no refit has explained this student
    "shap_margins": None
    if confidence_r is None
    else {f: float(m) for f, m in zip(FEATURE_COLUMNS, confidence_r.margin, strict=True)},
    "same_main_reason": None if confidence_r is None else confidence_r.same_main_reason,
    "counterfactual": cf,
    "instructor_report": report,
}
st.download_button(
    label="📥 Download JSON Report",
    data=json.dumps(report_json, indent=2),
    file_name=f"student_{student_id}_report.json",
    mime="application/json",
)
