"""Student Overview page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    FRIENDLY,
)
from ui.context import get_context, get_service, student_shap
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.translator import (
    summarize_shap_to_text,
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

st.subheader(f"Student {student_id} — Overview")

col_badge, col_prob, col_true = st.columns(3)
with col_badge:
    if student_pred == 1:
        st.markdown('<span class="risk-badge-on">ON TRACK</span>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="risk-badge-off">FLAGGED FOR SUPPORT</span>', unsafe_allow_html=True
        )
    st.caption(f"Risk tier: **{student_tier}**")
    conformal = ctx.student_conformal
    if conformal and conformal["refer_to_human"]:
        st.warning(
            f"**Refer to an advisor.** At {conformal['level']:.0%} confidence the model "
            "cannot tell whether this student will reach mastery.",
            icon="🧑‍🏫",
        )
with col_prob:
    st.metric(
        "P(mastery), calibrated",
        f"{student_prob:.3f}",
        help=f"Flagged for support when below {threshold:.3f}, a threshold chosen on "
        "training data to catch most students who end up needing help.",
    )
with col_true:
    st.metric("True Label", "On Track" if student_true == 1 else "At Risk")

st.markdown("---")
col_table, col_text = st.columns([1, 1])

with col_table:
    st.markdown("**Feature Values**")
    feat_df = pd.DataFrame(
        {
            "Feature": [FRIENDLY.get(f, f) for f in FEATURE_COLUMNS],
            "Value": [round(float(student_row[f]), 3) for f in FEATURE_COLUMNS],
        }
    )
    st.dataframe(feat_df, width="stretch", hide_index=True)

with col_text:
    st.markdown("**What the student sees**")
    shap_vals, _, shap_source = student_shap(selected_model_name, student_id, student_df)
    explanation = summarize_shap_to_text(
        FEATURE_COLUMNS,
        student_row.to_dict(),
        shap_vals,
        student_prob,
        threshold=threshold,
    )
    st.info(explanation)
    st.caption(f"Built from SHAP values for student {student_id} ({shap_source}).")
