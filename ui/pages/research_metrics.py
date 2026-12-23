"""Research Metrics page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    CHART_LAYOUT,
    MODEL_LABELS,
)
from ui.context import get_context, get_service, load_metrics
from xai_ed.agreement import compare
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.counterfactual import generate_counterfactuals
from xai_ed.translator import (
    RISK_TIER_ORDER,
    risk_tier,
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

st.subheader("Research Metrics")
st.markdown(
    "Deep-dive analytics for assessing explanation quality, stability, and coverage "
    "across the full test set."
)

# ── Cross-validation stability ───────────────────────────────────────────
st.markdown("#### Cross-Validation Stability (from saved metrics.json)")
saved_metrics = load_metrics()
cv_rows = []
for mname in list(all_models):
    if "roc_auc" in saved_metrics.get(mname, {}).get("cross_validation", {}):
        cv = saved_metrics[mname]["cross_validation"]
        cv_rows.append(
            {
                "Model": MODEL_LABELS.get(mname, mname),
                "CV AUC Mean": f"{cv['roc_auc']['mean']:.4f}",
                "CV AUC Std": f"{cv['roc_auc']['std']:.4f}",
                "CV F1 Mean": f"{cv['f1']['mean']:.4f}",
                "CV F1 Std": f"{cv['f1']['std']:.4f}",
                "CV MCC Mean": f"{cv['mcc']['mean']:.4f}",
                "CV Brier Mean": f"{cv['brier_score']['mean']:.4f}",
            }
        )
if cv_rows:
    st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)
    st.caption(
        "Low CV Std → stable model. High Std → potentially overfitting or sensitive to data splits."
    )
else:
    st.info("No cross-validation data found. Run `scripts/run_all.py` to generate.")

# ── Brier score decomposition ─────────────────────────────────────────────
decomposition = [
    {
        "Model": MODEL_LABELS.get(mname, mname),
        "Brier score": f"{m['brier_score']:.4f}",
        "Reliability (lower is better)": f"{m['brier_reliability']:.4f}",
        "Resolution (higher is better)": f"{m['brier_resolution']:.4f}",
        "Uncertainty": f"{m['brier_uncertainty']:.4f}",
    }
    for mname in all_models
    if "brier_reliability" in (m := saved_metrics.get(mname, {}).get("metrics", {}))
]
if decomposition:
    st.markdown("#### Brier Score Decomposition (test set)")
    st.dataframe(pd.DataFrame(decomposition), width="stretch", hide_index=True)
    st.caption(
        "Brier ≈ reliability − resolution + uncertainty (Murphy, 1973; exact when predictions "
        "within each of the 10 bins are equal). Reliability is calibration error; resolution "
        "is how far the model's groups of students move away from the base rate; uncertainty "
        "is the base rate's own variance, the same for every model."
    )

# ── SHAP vs LIME agreement across all students ────────────────────────────
st.markdown("---")
st.markdown("#### Do SHAP and LIME agree? (every student explained by both)")
shap_store_r = get_service().shap_store(selected_model_name)
lime_store_r = get_service().lime_store(selected_model_name)

if (
    shap_store_r is not None
    and lime_store_r is not None
    and (set(shap_store_r.index) & set(lime_store_r.index))
):
    # Join on student_id: only students explained by both methods are compared.
    common_ids = sorted(set(shap_store_r.index) & set(lime_store_r.index))
    k = get_service().settings.quality_top_k
    agreement = compare(
        shap_store_r.loc[common_ids, FEATURE_COLUMNS],
        lime_store_r.loc[common_ids, FEATURE_COLUMNS],
        k,
    )
    a1, a2, a3 = st.columns(3)
    a1.metric("Same ranking (Kendall's τ)", f"{np.nanmean(agreement['rank_agreement']):.2f}")
    a2.metric(f"Same top {k} (Jaccard)", f"{np.nanmean(agreement['top_k_jaccard']):.2f}")
    a3.metric("Same direction", f"{np.nanmean(agreement['sign_agreement']):.0%}")

    fig_agree = go.Figure(
        go.Histogram(x=agreement["rank_agreement"], nbinsx=20, marker_color="#3987e5")
    )
    fig_agree.update_layout(
        title=f"SHAP–LIME rank agreement, one value per student — "
        f"{MODEL_LABELS.get(selected_model_name)}",
        xaxis={"title": "Kendall's τ (1: same ranking, 0: unrelated)", "range": [-1, 1]},
        yaxis_title="# Students",
        height=320,
        **CHART_LAYOUT,
    )
    st.plotly_chart(fig_agree, width="stretch")
    st.caption(
        f"{len(common_ids)} students explained by both. Same direction: of SHAP's {k} main "
        "reasons, the share LIME pushes the same way. Agreeing is not being right: see "
        "Explanation Quality for both methods against the truth."
    )
else:
    st.info("SHAP and LIME values not found for this model. Run `make explain` for both.")

# ── Counterfactual flip rate by risk tier ────────────────────────────────
st.markdown("---")
st.markdown("#### Counterfactual Flip Rate by Risk Tier")

n_sample_cf = st.slider(
    "Students to sample",
    min_value=20,
    max_value=200,
    value=50,
    step=10,
    key="cf_sample_size",
)

if st.button("Run Counterfactual Flip Analysis"):
    sample_idx = np.random.default_rng(0).choice(len(X_test), size=n_sample_cf, replace=False)
    found = generate_counterfactuals(model_pipeline, X_test.iloc[sample_idx])
    cf_df = pd.DataFrame(
        {
            "tier": [risk_tier(p, threshold) for p in found.before],
            "status": np.select(
                [found.before >= threshold, found.after >= threshold],
                ["already_on_track", "flipped"],
                "not_flipped",
            ),
        }
    )
    at_risk = cf_df[cf_df["status"] != "already_on_track"]
    if len(at_risk) > 0:
        flip_rate = (at_risk["status"] == "flipped").mean()
        st.metric("Overall Flip Rate (among flagged students)", f"{flip_rate:.1%}")

        tier_order = [t for t in RISK_TIER_ORDER if t != "On track"]
        tier_rows = []
        for tier in tier_order:
            t_sub = at_risk[at_risk["tier"] == tier]
            if len(t_sub) == 0:
                continue
            tier_rows.append(
                {
                    "Risk Tier": tier,
                    "# Students Sampled": len(t_sub),
                    "Flip Rate": f"{(t_sub['status'] == 'flipped').mean():.1%}",
                    "Not Flipped": f"{(t_sub['status'] == 'not_flipped').mean():.1%}",
                }
            )
        if tier_rows:
            st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)
            st.caption(
                "Higher flip rate = more actionable interventions available. "
                "'Not Flipped' students may need structural support beyond behavioral changes."
            )
    else:
        st.success("All sampled students are already on track!")
else:
    st.info("Click **Run Counterfactual Flip Analysis** to compute flip rates.")
