"""Model Comparison page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    DARK_LAYOUT,
    MODEL_LABELS,
)
from ui.context import get_context, get_service, load_metrics
from xai_ed.evaluate import evaluate_binary, get_calibration_data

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

st.subheader("Model Comparison")

saved_metrics = load_metrics()
rows = []
roc_fig = go.Figure()
cal_fig = go.Figure()

for mname in available:
    m = all_models[mname]
    metrics = evaluate_binary(m.pipeline, X_test, y_test)

    # Pull CV data from saved metrics if available
    cv_auc_str = ""
    if "roc_auc" in saved_metrics.get(mname, {}).get("cross_validation", {}):
        cv = saved_metrics[mname]["cross_validation"]
        cv_auc_str = f"{cv['roc_auc']['mean']:.3f}±{cv['roc_auc']['std']:.3f}"

    rows.append(
        {
            "Model": MODEL_LABELS.get(mname, mname),
            "At-risk recall": f"{metrics['at_risk_recall']:.3f}",
            "At-risk precision": f"{metrics['at_risk_precision']:.3f}",
            "At-risk PR-AUC": f"{metrics['at_risk_pr_auc']:.3f}",
            "ROC-AUC": f"{metrics['roc_auc']:.3f}",
            "CV ROC-AUC": cv_auc_str or "—",
            "ECE": f"{metrics['ece']:.3f}",
            "Brier Score": f"{metrics['brier_score']:.3f}",
            "Threshold": f"{metrics['threshold']:.3f}",
            "Flag rate": f"{metrics['flag_rate']:.1%}",
        }
    )

    from sklearn.metrics import roc_curve

    proba = m.pipeline.predict_proba(X_test)[:, 1]
    fpr_arr, tpr_arr, _ = roc_curve(y_test, proba)
    roc_fig.add_trace(
        go.Scatter(
            x=fpr_arr,
            y=tpr_arr,
            mode="lines",
            name=f"{MODEL_LABELS.get(mname, mname)} (AUC={metrics['roc_auc']:.3f})",
        )
    )

    cal_data = get_calibration_data(m.pipeline, X_test, y_test)
    cal_fig.add_trace(
        go.Scatter(
            x=cal_data["mean_predicted_value"],
            y=cal_data["fraction_of_positives"],
            name=MODEL_LABELS.get(mname, mname),
            mode="lines+markers",
        )
    )

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.caption(
    "At-risk metrics treat *needing support* as the positive class. Each model flags a "
    "student when calibrated P(mastery) is below its threshold, chosen on out-of-fold "
    "training predictions to catch about 80% of at-risk students. ECE = expected "
    "calibration error (lower is better)."
)

# McNemar results if available
if "mcnemar_tests" in saved_metrics:
    with st.expander("📐 McNemar Significance Tests"):
        mc_rows = []
        for mc in saved_metrics["mcnemar_tests"]:
            mc_rows.append(
                {
                    "Model A": MODEL_LABELS.get(mc["model_a"], mc["model_a"]),
                    "Model B": MODEL_LABELS.get(mc["model_b"], mc["model_b"]),
                    "p-value": mc["p_value"],
                    "Significant (α=0.05)": "✅ Yes" if mc["significant"] else "❌ No",
                }
            )
        st.dataframe(pd.DataFrame(mc_rows), width="stretch", hide_index=True)

st.markdown("---")
col_roc, col_cal = st.columns(2)

with col_roc:
    roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
    roc_fig.update_layout(
        title="ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=380,
        **DARK_LAYOUT,
    )
    st.plotly_chart(roc_fig, width="stretch")

with col_cal:
    cal_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
    cal_fig.update_layout(
        title="Calibration Curves (calibrated P(mastery))",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Fraction of Positives",
        height=380,
        **DARK_LAYOUT,
    )
    st.plotly_chart(cal_fig, width="stretch")
