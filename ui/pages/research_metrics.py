"""Research Metrics page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    DARK_LAYOUT,
    MODEL_LABELS,
    top_k,
)
from ui.context import get_context, get_service, load_metrics
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.counterfactual import generate_counterfactual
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
st.markdown("#### SHAP vs LIME Top-5 Agreement (across test set)")
shap_store_r = get_service().shap_store(selected_model_name)
lime_store_r = get_service().lime_store(selected_model_name)

if (
    shap_store_r is not None
    and lime_store_r is not None
    and (set(shap_store_r.index) & set(lime_store_r.index))
):
    # Join on student_id: only students explained by both methods are compared.
    common_ids = sorted(set(shap_store_r.index) & set(lime_store_r.index))
    agree_counts = []
    for sid in common_ids:
        s_feats = {f for f, _ in top_k(shap_store_r.loc[sid, FEATURE_COLUMNS].to_numpy(float))}
        l_feats = {f for f, _ in top_k(lime_store_r.loc[sid, FEATURE_COLUMNS].to_numpy(float))}
        agree_counts.append(len(s_feats & l_feats))
    st.caption(f"{len(common_ids)} students explained by both SHAP and LIME.")

    agree_arr = np.array(agree_counts)
    a1, a2, a3 = st.columns(3)
    with a1:
        st.metric("Mean Agreement", f"{agree_arr.mean():.2f} / 5 features")
    with a2:
        st.metric("Full Agreement (5/5)", f"{(agree_arr == 5).mean():.1%} of students")
    with a3:
        st.metric("Low Agreement (≤ 2/5)", f"{(agree_arr <= 2).mean():.1%} of students")

    fig_agree = go.Figure(
        go.Histogram(
            x=agree_counts,
            nbinsx=6,
            marker_color="#42a5f5",
            opacity=0.8,
        )
    )
    fig_agree.update_layout(
        title=f"Distribution of SHAP–LIME Top-5 Agreement — {MODEL_LABELS.get(selected_model_name)}",
        xaxis={"title": "# Features in common (out of 5)", "tickvals": list(range(6))},
        yaxis_title="# Students",
        height=320,
        **DARK_LAYOUT,
    )
    st.plotly_chart(fig_agree, width="stretch")
else:
    st.info(
        "SHAP and LIME CSVs not found for this model. Run `scripts/run_all.py` to generate both."
    )

# ── Counterfactual flip rate by risk tier ────────────────────────────────
st.markdown("---")
st.markdown("#### Counterfactual Flip Rate by Risk Tier")

n_sample_cf = st.slider(
    "Students to sample for CF analysis (higher = slower)",
    min_value=20,
    max_value=200,
    value=50,
    step=10,
    key="cf_sample_size",
)

if st.button("Run Counterfactual Flip Analysis"):
    sample_idx = np.random.default_rng(0).choice(len(X_test), size=n_sample_cf, replace=False)
    cf_results = []
    prog = st.progress(0)
    for ii, idx_i in enumerate(sample_idx):
        row_i = X_test.iloc[int(idx_i)]
        prob_i = float(model_pipeline.predict_proba(pd.DataFrame([row_i]))[:, 1][0])
        tier_i = risk_tier(prob_i, threshold)
        cf_i = generate_counterfactual(model_pipeline, row_i.copy())
        cf_results.append(
            {
                "tier": tier_i,
                "status": cf_i["status"],
                "base_prob": cf_i["base_prob"],
            }
        )
        prog.progress((ii + 1) / n_sample_cf)

    cf_df = pd.DataFrame(cf_results)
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
