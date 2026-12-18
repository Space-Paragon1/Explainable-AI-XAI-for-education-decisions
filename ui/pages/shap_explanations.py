"""SHAP Explanations page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    FRIENDLY,
    lime_bar_chart,
    shap_bar_chart,
    top_k,
)
from ui.context import get_context, get_service, student_lime, student_shap
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.lime_explain import lime_weights_for_row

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

st.subheader("SHAP & LIME Explanations")

# ── Global plots side by side ────────────────────────────────────────────
st.markdown("#### Global Feature Importance")
gcol1, gcol2 = st.columns(2)

with gcol1:
    st.markdown("**SHAP Summary (all test students)**")
    summary_png = get_service().paths.explanations_dir / f"{selected_model_name}_shap_summary.png"
    if summary_png.exists():
        st.image(str(summary_png), width="stretch")
    else:
        st.warning(f"No SHAP summary for **{selected_model_name}**. Run `scripts/run_all.py`.")

with gcol2:
    st.markdown("**LIME Global Feature Importance**")
    lime_png = get_service().paths.explanations_dir / f"{selected_model_name}_lime_summary.png"
    if lime_png.exists():
        st.image(str(lime_png), width="stretch")
    else:
        st.info("LIME summary not yet generated. Run `scripts/run_all.py`.")

# ── Local explanations side by side ─────────────────────────────────────
st.markdown("---")
st.markdown(f"#### Local Explanations — Student {student_id}")
lcol1, lcol2 = st.columns(2)

shap_vals, shap_base, shap_source = student_shap(selected_model_name, student_id, student_df)
lime_vals = student_lime(selected_model_name, student_id, student_prob)

with lcol1:
    shap_pairs = top_k(shap_vals, k=len(FEATURE_COLUMNS))
    fig = shap_bar_chart(
        [FRIENDLY.get(f, f) for f, _ in shap_pairs],
        [v for _, v in shap_pairs],
        title=f"SHAP — Student {student_id}",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"All {len(FEATURE_COLUMNS)} features, {shap_source}. Base value {shap_base:+.3f} "
        f"+ sum of SHAP values = this student's calibrated log-odds of mastery."
    )

gaps = [FRIENDLY.get(f, f) for f in FEATURE_COLUMNS if pd.isna(student_row[f])]
with lcol2:
    if gaps:
        # LIME samples values around the student's own: nothing to sample around a gap
        st.info(
            f"LIME needs every value recorded; not recorded for this student: {', '.join(gaps)}. "
            "SHAP (left) explains the gap itself."
        )
    elif lime_vals is None and st.button("Compute LIME for this student", key="lime_live"):
        weights = lime_weights_for_row(
            get_service().lime_explainer(),
            model_pipeline,
            student_row.to_numpy(),
            FEATURE_COLUMNS,
        )
        lime_vals = np.array([weights.get(f, 0.0) for f in FEATURE_COLUMNS])
    if lime_vals is not None:
        lime_pairs = top_k(lime_vals, k=len(FEATURE_COLUMNS))
        fig = lime_bar_chart(
            [FRIENDLY.get(f, f) for f, _ in lime_pairs],
            [v for _, v in lime_pairs],
            title=f"LIME — Student {student_id}",
        )
        st.plotly_chart(fig, width="stretch")
    elif not gaps:
        st.info(
            "LIME is precomputed for a sample of test students and this one is not in it. "
            "Use the button above to compute it now (a few seconds)."
        )

# ── Feature agreement table ──────────────────────────────────────────────
if lime_vals is not None:
    st.markdown("---")
    st.markdown("#### SHAP vs LIME — Top Feature Agreement")
    feats_s = [f for f, _ in top_k(shap_vals)]
    feats_l = [f for f, _ in top_k(lime_vals)]
    lime_set = set(feats_l)
    overlap = set(feats_s) & lime_set
    st.metric("Top-5 Feature Overlap", f"{len(overlap)}/5 ({len(overlap) / 5:.0%})")
    agree_df = pd.DataFrame(
        {
            "SHAP Top 5": [FRIENDLY.get(f, f) for f in feats_s],
            "LIME Top 5": [FRIENDLY.get(f, f) for f in feats_l],
            "Agrees?": ["✅" if f in lime_set else "❌" for f in feats_s],
        }
    )
    st.dataframe(agree_df, width="stretch", hide_index=True)
