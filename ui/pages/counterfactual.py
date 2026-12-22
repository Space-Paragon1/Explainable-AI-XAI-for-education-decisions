"""Counterfactual page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    FRIENDLY,
)
from ui.context import advice_note, get_context, get_service
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.counterfactual import CounterfactualConfig, generate_counterfactual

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

st.subheader("Counterfactual Explanation")
st.markdown(
    f"Shows small changes across {len(CounterfactualConfig().step_sizes)} behaviours a "
    f"student can choose to change that would move a flagged prediction to on track "
    f"(P(mastery) ≥ {threshold:.3f}). Stress and device access are circumstances, so "
    "they are never suggested here; see the Instructor Report."
)

with st.spinner("Computing counterfactual..."):
    cf = generate_counterfactual(model_pipeline, student_row.copy())

status = cf["status"]
base_prob = cf["base_prob"]
new_prob = cf["new_prob"]
edits = cf.get("edits", {})

col_status, col_before, col_after, col_steps = st.columns(4)
with col_status:
    if status == "already_on_track":
        st.success("Already **ON TRACK**. No changes needed.")
    elif status == "flipped":
        st.success(f"Moves to on track. New probability: **{new_prob:.3f}**")
    else:
        st.warning(
            f"Student-controllable changes alone do not reach on track "
            f"(best: **{new_prob:.3f}**). Structural support is likely needed."
        )
with col_before:
    st.metric("Original Probability", f"{base_prob:.3f}")
with col_after:
    st.metric("After Changes", f"{new_prob:.3f}", delta=f"{new_prob - base_prob:+.3f}")
with col_steps:
    st.metric("Steps Taken", cf.get("steps_taken", "—"))

if edits:
    st.markdown("**Suggested changes:**")
    edit_rows = []
    for feat, new_val in edits.items():
        old_val = float(student_row.get(feat, 0))
        edit_rows.append(
            {
                "Feature": FRIENDLY.get(feat, feat),
                "Current Value": round(old_val, 3),
                "Suggested Value": round(new_val, 3),
                "Change": f"{new_val - old_val:+.3f}",
                "Direction": "↑ Increase" if new_val > old_val else "↓ Decrease",
            }
        )
    st.dataframe(pd.DataFrame(edit_rows), width="stretch", hide_index=True)
if edits and (note := advice_note(selected_model_name)):
    st.info(note)
gaps = [FRIENDLY.get(f, f) for f in FEATURE_COLUMNS if pd.isna(student_row[f])]
if gaps:
    st.caption(f"Not recorded, so left as they are: {', '.join(gaps)}.")
if not edits and status != "already_on_track":
    st.info("No edits were applied (student may already be at feature bounds).")
