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
from xai_ed.recourse import INSTITUTION_ACTIONS
from xai_ed.translator import describe_value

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

# ── The advice stage: least effort, holds for other models, what the institution can do ──
advice = get_service().student_advice(selected_model_name, student_id)
if advice:
    st.markdown("#### The least effort that would help")
    st.caption(
        "Effort counts places in the class (percentile points; prerequisites count double). Every "
        "plan counts what one habit does to the others and was tried on models trained on other "
        "halves of the class. It is a profile that real students have, unless it says otherwise."
    )
    if advice["support"]:
        labels = [INSTITUTION_ACTIONS[s].label for s in advice["support"]]
        enough = advice["after_support"]["enough"]
        st.info(
            f"**What the institution can do first:** {'; '.join(labels)}. "
            + ("That alone is enough." if enough else "It makes the rest easier, not unnecessary.")
        )
    if advice["options"]:
        st.dataframe(
            pd.DataFrame(
                {
                    "Plan": i,
                    "What changes": "; ".join(
                        f"{FRIENDLY[f]} {describe_value(f, c['from'])} → {describe_value(f, c['to'])}"
                        for f, c in option["changes"].items()
                    )
                    + ("" if option["plausible"] else " (few students look like this)"),
                    "Effort": round(option["effort"]),
                }
                for i, option in enumerate(advice["options"], start=1)
            ),
            hide_index=True,
            width="stretch",
        )
        if advice["holds"]:
            st.caption("At least 90% of the refitted models agree with each of these plans.")
        else:
            st.warning("These plans convince this model only: refitted ones disagree.")
    else:
        st.warning(
            "No plan the student could follow alone is enough: "
            + ("support is needed first." if advice["support"] else "talk to the student.")
        )
    st.divider()
    st.markdown("#### Step by step, for comparison")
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
