"""Student Overview page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ui.components import (
    CHART_LAYOUT,
    FRIENDLY,
)
from ui.context import get_context, get_service, student_shap
from xai_ed.config import FEATURE_COLUMNS, MISSING_RECORDS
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
            "Value": [
                "not recorded" if pd.isna(student_row[f]) else f"{float(student_row[f]):.3g}"
                for f in FEATURE_COLUMNS
            ],
        }
    )
    st.dataframe(feat_df, width="stretch", hide_index=True)
    gaps = [f for f in FEATURE_COLUMNS if pd.isna(student_row[f])]
    if gaps:
        records = dict.fromkeys(MISSING_RECORDS.get(f, FRIENDLY.get(f, f)) for f in gaps)
        st.caption(
            f"Not recorded: {', '.join(records)}. The model fills a gap with the training "
            "median and, when it learned from such gaps, a was-missing flag; its SHAP value "
            "is the effect of the gap."
        )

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

# ── Week by week ──────────────────────────────────────────────────────────────

weekly = get_service().weekly(student_id)
if weekly is not None:
    week_now = get_service().settings.prediction_week
    st.markdown("---")
    st.markdown(f"**Week by week** (what had been recorded by the end of week {week_now})")
    # (weekly column, title, its mean is the feature)
    panels = [
        ("study_time_min", "Study (min)", True),
        ("practice_completion_rate", "Practice done", True),
        ("quiz_score", "Quiz score", True),
        ("days_since_last_activity", "Days inactive", False),
    ]
    fig = make_subplots(
        rows=1, cols=len(panels), subplot_titles=[t for _, t, _ in panels], horizontal_spacing=0.07
    )
    for i, (col, _, is_mean) in enumerate(panels, start=1):
        fig.add_trace(
            go.Scatter(
                x=weekly.index,
                y=weekly[col],
                mode="lines+markers",
                line={"color": "#3987e5"},
                showlegend=False,
            ),
            row=1,
            col=i,
        )
        if is_mean:
            fig.add_hline(
                y=float(weekly[col].mean()),
                line={"dash": "dot", "color": "gray", "width": 1},
                row=1,
                col=i,
            )
        fig.update_xaxes(tickmode="linear", dtick=1, title_text="week", row=1, col=i)
    fig.update_layout(height=260, margin={"t": 40, "b": 30}, **CHART_LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The features above are these weeks summarized: the mean of each weekly value (dotted), "
        "total quiz attempts, and the days since last activity at the end of the last week."
    )
