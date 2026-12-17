"""Home page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    MODEL_LABELS,
)
from ui.context import get_context, get_service, load_metrics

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
available = list(all_models)

st.title("🎓 XAI-ED: Explainable AI for Educational Decision-Making")
st.markdown(
    """
    **XAI-ED** is a research-grade, end-to-end pipeline that predicts student academic
    mastery and provides transparent, human-understandable explanations at every level —
    from global feature importance to individual student counterfactuals.
    """
)

# st.metric truncates long values, so the tiles hold counts and the names go below.
col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    st.metric("Students in Dataset", f"{len(df_train) + len(df_test):,}")
    st.caption(f"{len(df_train):,} train · {len(df_test):,} test")
with col_b:
    st.metric("XAI Methods", "3")
    st.caption("SHAP · LIME · counterfactuals")
with col_c:
    st.metric("Models Trained", str(len(available)))
    st.caption(" · ".join(MODEL_LABELS.get(m, m) for m in available))
with col_d:
    st.metric("Fairness Axes", "3")
    st.caption("Gender · SES · first-generation")

st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Research Contributions")
    st.markdown(
        """
        1. **Dual-Audience Explanations** — The same SHAP computation generates
           student-friendly actionable text *and* a technical instructor report with
           risk tiers, intervention urgency, and counterfactual summaries.

        2. **Multi-Method XAI** — exact SHAP (TreeExplainer, LinearExplainer, or a
           closed form for the glass boxes) in one output space, calibrated log-odds,
           for every model, plus LIME for cross-method agreement analysis.

        3. **Equity-Aware Evaluation** — Demographic features (gender, SES, first-gen)
           are generated with realistic equity gaps and evaluated with Disparate Impact
           Ratio, Equal Opportunity Gap, and Demographic Parity Gap.

        4. **Counterfactual Guidance** — Greedy hill-climbing over student-controllable
           behaviours suggests small, concrete next steps. Circumstances such as stress
           and device access are routed to instructors as structural factors.
        """
    )

with col_right:
    st.subheader("System Architecture")
    st.markdown(
        """
        ```
        ┌─────────────────────────────────────┐
        │          data_gen.py                │
        │  Synthetic dataset (3,000 students) │
        │  with realistic equity gaps         │
        └──────────────┬──────────────────────┘
                       │
        ┌──────────────▼──────────────────────┐
        │         train_model.py              │
        │  4 Pipelines: LogReg · RF · XGB     │
        │              · LightGBM             │
        └──────────────┬──────────────────────┘
                       │
           ┌───────────┴───────────┐
           │                       │
        ┌──▼──────────┐   ┌────────▼────────┐
        │  explain.py │   │ lime_explain.py │
        │  SHAP       │   │ LIME            │
        └──┬──────────┘   └────────┬────────┘
           │                       │
        ┌──▼───────────────────────▼────────┐
        │         translator.py             │
        │  Student view  |  Instructor view │
        └──────────────┬────────────────────┘
                       │
        ┌──────────────▼──────────────────────┐
        │  counterfactual.py + fairness.py    │
        │  Prescriptive advice + Bias audit   │
        └──────────────┬──────────────────────┘
                       │
           ┌───────────┴──────────┐
        ┌──▼─────────┐   ┌────────▼──────┐
        │ dashboard  │   │   app.py      │
        │ (Streamlit)│   │   (FastAPI)   │
        └────────────┘   └───────────────┘
        ```
        """
    )

st.markdown("---")
st.subheader("Technology Stack")
techs = [
    "Python 3",
    "scikit-learn",
    "XGBoost",
    "LightGBM",
    "SHAP 0.46",
    "LIME",
    "Streamlit",
    "FastAPI",
    "Plotly",
    "pandas",
    "numpy",
]
chips = "".join(f'<span class="home-chip">{t}</span>' for t in techs)
st.markdown(chips, unsafe_allow_html=True)

st.markdown("---")
st.subheader("Quick Model Snapshot")
saved = load_metrics()
if saved:
    rows = []
    for mname in list(all_models):
        if mname in saved and "metrics" in saved[mname]:
            m = saved[mname]["metrics"]
            cv = saved[mname].get("cross_validation", {})
            auc_str = f"{m.get('roc_auc', 0):.3f}" + (
                f" ± {cv['roc_auc']['std']:.3f}" if "roc_auc" in cv else ""
            )
            rows.append(
                {
                    "Model": MODEL_LABELS.get(mname, mname),
                    "ROC-AUC": auc_str,
                    "F1": f"{m.get('f1', 0):.3f}",
                    "MCC": f"{m.get('mcc', 0):.3f}",
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.info("Run `python scripts/run_all.py` to generate model metrics.")
