"""SHAP Explanations page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    FRIENDLY,
    group_chart,
    lime_bar_chart,
    shap_bar_chart,
    top_k,
)
from ui.context import (
    confidence_note,
    explanation_note,
    get_context,
    get_service,
    student_confidence,
    student_lime,
    student_shap,
)
from xai_ed.agreement import compare
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.effects import group_attributions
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
confidence = student_confidence(selected_model_name, student_id, student_df)
margin_of = {} if confidence is None else dict(zip(FEATURE_COLUMNS, confidence.margin, strict=True))

with lcol1:
    shap_pairs = top_k(shap_vals, k=len(FEATURE_COLUMNS))
    fig = shap_bar_chart(
        [FRIENDLY.get(f, f) for f, _ in shap_pairs],
        [v for _, v in shap_pairs],
        title=f"SHAP — Student {student_id}",
        margins=[float(margin_of[f]) for f, _ in shap_pairs] if margin_of else None,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"All {len(FEATURE_COLUMNS)} features, {shap_source}. Base value {shap_base:+.3f} "
        f"+ sum of SHAP values = this student's calibrated log-odds of mastery."
    )

if confidence is not None:
    st.info(confidence_note(confidence, shap_vals))
if note := explanation_note(selected_model_name):
    st.info(note)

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

# ── The same reasons in three groups ─────────────────────────────────────────
st.markdown("---")
st.markdown("#### The same reasons, in groups")
groups = group_attributions(shap_vals, FEATURE_COLUMNS).iloc[0]
st.plotly_chart(group_chart(groups), width="stretch")
st.caption(
    "The SHAP values above, added up. What the student does can change this week; what the "
    "student knows takes longer; circumstances call for support, not for effort."
)

# ── Feature agreement table ──────────────────────────────────────────────
if lime_vals is not None:
    st.markdown("---")
    st.markdown("#### Do SHAP and LIME agree about this student?")
    k = get_service().settings.quality_top_k
    agreement = {m: float(v[0]) for m, v in compare(shap_vals, lime_vals, k).items()}
    a1, a2, a3 = st.columns(3)
    a1.metric("Same ranking (Kendall's τ)", f"{agreement['rank_agreement']:.2f}")
    a2.metric(f"Same top {k} (Jaccard)", f"{agreement['top_k_jaccard']:.2f}")
    a3.metric("Same direction", f"{agreement['sign_agreement']:.0%}")
    lime_of = dict(zip(FEATURE_COLUMNS, lime_vals, strict=True))
    lime_rank = {f: i + 1 for i, (f, _) in enumerate(top_k(lime_vals, k=len(FEATURE_COLUMNS)))}
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": FRIENDLY.get(f, f),
                "Rank in SHAP": i + 1,
                "Rank in LIME": lime_rank[f],
                "SHAP says": "helps" if v > 0 else "hurts" if v < 0 else "no effect",
                "LIME says": "helps"
                if lime_of[f] > 0
                else "hurts"
                if lime_of[f] < 0
                else "no effect",
            }
            for i, (f, v) in enumerate(top_k(shap_vals, k=len(FEATURE_COLUMNS)))
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "τ: 1 is the same ranking, 0 no relation. Same direction: of SHAP's "
        f"{k} main reasons, the share LIME pushes the same way."
    )
