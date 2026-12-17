"""What-If Simulator page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    DARK_LAYOUT,
    FEATURE_RANGES,
    FRIENDLY,
)
from ui.context import get_context, get_service
from xai_ed.config import FEATURE_COLUMNS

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

st.subheader("What-If Simulator")
st.markdown("Adjust sliders to see how the prediction changes in real time.")

sim_cols = st.columns(2)
sim_values = {}
for i, feat in enumerate(FEATURE_COLUMNS):
    col = sim_cols[i % 2]
    lo, hi, step = FEATURE_RANGES[feat]
    default_val = float(round(student_row[feat], 2))
    default_val = max(lo, min(hi, default_val))
    sim_values[feat] = col.slider(
        FRIENDLY.get(feat, feat),
        min_value=float(lo),
        max_value=float(hi),
        value=default_val,
        step=float(step),
        key=f"sim_{feat}",
    )

sim_df = pd.DataFrame([sim_values])
sim_prob = float(model_pipeline.predict_proba(sim_df)[:, 1][0])
sim_pred = int(sim_prob >= threshold)

st.markdown("---")
res_col1, res_col2 = st.columns(2)

with res_col1:
    if sim_pred == 1:
        st.markdown('<span class="risk-badge-on">ON TRACK</span>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="risk-badge-off">FLAGGED FOR SUPPORT</span>', unsafe_allow_html=True
        )
    st.metric(
        "Simulated P(mastery), calibrated",
        f"{sim_prob:.3f}",
        delta=f"{sim_prob - student_prob:+.3f}",
    )

with res_col2:
    diffs = {FRIENDLY.get(f, f): sim_values[f] - float(student_row[f]) for f in FEATURE_COLUMNS}
    nonzero_diffs = {k: v for k, v in diffs.items() if abs(v) > 1e-6}
    if nonzero_diffs:
        fig_diff = go.Figure(
            go.Bar(
                x=list(nonzero_diffs.values()),
                y=list(nonzero_diffs.keys()),
                orientation="h",
                marker_color=["#42a5f5" if v > 0 else "#ef5350" for v in nonzero_diffs.values()],
            )
        )
        fig_diff.update_layout(
            title="Feature Changes vs. Original",
            height=300,
            margin={"l": 180, "r": 10, "t": 40, "b": 30},
            **DARK_LAYOUT,
        )
        st.plotly_chart(fig_diff, width="stretch")
    else:
        st.info("No changes from original student values yet.")
