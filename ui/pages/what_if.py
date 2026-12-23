"""What-If Simulator page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    CHART_LAYOUT,
    FEATURE_RANGES,
    FRIENDLY,
)
from ui.context import get_context, get_service
from xai_ed.config import FEATURE_COLUMNS, MISSING_RECORDS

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
medians = X_test.median()
for i, feat in enumerate(FEATURE_COLUMNS):
    col = sim_cols[i % 2]
    lo, hi, step = FEATURE_RANGES[feat]
    missing = bool(pd.isna(student_row[feat]))
    if feat in MISSING_RECORDS:
        # a value that can go unrecorded: say whether it is, then give it a value
        recorded = col.checkbox(
            f"{FRIENDLY.get(feat, feat)}: recorded ({MISSING_RECORDS[feat]})",
            value=not missing,
            key=f"sim_rec_{feat}",
        )
        if not recorded:
            sim_values[feat] = float("nan")
            continue
    start = medians[feat] if missing else student_row[feat]
    default_val = max(lo, min(hi, float(round(start, 2))))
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
    # changes between two recorded values (a value added or removed is listed below)
    diffs = {FRIENDLY.get(f, f): sim_values[f] - float(student_row[f]) for f in FEATURE_COLUMNS}
    nonzero_diffs = {k: v for k, v in diffs.items() if pd.notna(v) and abs(v) > 1e-6}
    now_recorded = [
        FRIENDLY.get(f, f)
        for f in FEATURE_COLUMNS
        if pd.isna(student_row[f]) and pd.notna(sim_values[f])
    ]
    now_missing = [
        FRIENDLY.get(f, f)
        for f in FEATURE_COLUMNS
        if pd.notna(student_row[f]) and pd.isna(sim_values[f])
    ]
    if nonzero_diffs:
        fig_diff = go.Figure(
            go.Bar(
                x=list(nonzero_diffs.values()),
                y=list(nonzero_diffs.keys()),
                orientation="h",
                marker_color=["#3987e5" if v > 0 else "#d95926" for v in nonzero_diffs.values()],
            )
        )
        fig_diff.update_layout(
            title="Feature Changes vs. Original",
            height=300,
            margin={"l": 180, "r": 10, "t": 40, "b": 30},
            **CHART_LAYOUT,
        )
        st.plotly_chart(fig_diff, width="stretch")
    elif not (now_recorded or now_missing):
        st.info("No changes from original student values yet.")
    if now_recorded:
        st.caption(f"Now recorded: {', '.join(now_recorded)}.")
    if now_missing:
        st.caption(f"Now not recorded: {', '.join(now_missing)}.")
