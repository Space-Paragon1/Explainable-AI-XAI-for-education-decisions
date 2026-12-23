"""Fairness Analysis page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    CHART_LAYOUT,
)
from ui.context import get_context, get_service
from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN
from xai_ed.fairness import compute_fairness_metrics, undecided

ctx = get_context()
df, demo = ctx.data.fairness_df, ctx.data.demo_fairness

st.subheader("Fairness & Bias Analysis")
if ctx.data.fairness_set == "audit":
    st.caption(
        f"Measured on the {len(df)} audit students. They are held out for this report alone: "
        "no model, threshold or comparison has seen them, and they are not in the student list."
    )
else:
    st.caption(f"Measured on the {len(df)} test students: this run has no audit set.")

if demo is None:
    st.warning(
        "Demographic columns not found. "
        "Re-run `python -m xai_ed.data_gen` to regenerate the dataset."
    )
else:
    group_options = {
        "Gender (Female / Male / Non-binary)": "gender",
        "First-Generation Student": "first_gen",
        "Socioeconomic Status (Low/Med/High)": "ses_index",
    }
    selected_group_label = st.selectbox("Analyze fairness by:", list(group_options.keys()))
    group_col = group_options[selected_group_label]

    settings = get_service().settings
    fairness = compute_fairness_metrics(
        ctx.pipeline,
        df[FEATURE_COLUMNS],
        df[TARGET_COLUMN],
        demo,
        group_col,
        tolerances=settings.fairness,
        n_boot=settings.bootstrap_samples,
        level=settings.ci_level,
        seed=settings.random_state,
    )
    ci = fairness["confidence_intervals"]
    open_rules = undecided(fairness)

    def verdict(rule: str, ok: bool) -> str:
        return "❔" if rule in open_rules else ("✅" if ok else "❌")

    if fairness.get("is_binned"):
        st.info(
            f"**{group_col}** is a continuous variable and has been "
            "automatically binned into Low / Medium / High terciles."
        )

    flags = fairness["fairness_flags"]
    tol = fairness["tolerances"]
    col_f1, col_f2, col_f3 = st.columns(3)

    with col_f1:
        di = fairness["disparate_impact_ratio"]
        icon = verdict("disparate_impact_ratio", flags["disparate_impact_ok"])
        st.metric(
            f"{icon} Disparate Impact Ratio",
            f"{di:.3f}",
            help=f"≥ {tol['disparate_impact_min']:.2f} required. Ratio of min/max positive prediction rate.",
        )
        st.caption("[{:.3f}, {:.3f}]".format(*ci["disparate_impact_ratio"]))
    with col_f2:
        eo_gap = fairness["equal_opportunity_gap"]
        icon = verdict("equal_opportunity_gap", flags["equal_opportunity_ok"])
        st.metric(
            f"{icon} Equal Opportunity Gap",
            f"{eo_gap:.3f}",
            help=f"Max - Min TPR across groups. Should be ≤ {tol['equal_opportunity_max_gap']:.2f}.",
        )
        st.caption("[{:.3f}, {:.3f}]".format(*ci["equal_opportunity_gap"]))
    with col_f3:
        dp_gap = fairness["demographic_parity_gap"]
        icon = verdict("demographic_parity_gap", flags["demographic_parity_ok"])
        st.metric(
            f"{icon} Demographic Parity Gap",
            f"{dp_gap:.3f}",
            help=f"Max - Min positive rate across groups. Should be ≤ {tol['demographic_parity_max_gap']:.2f}.",
        )
        st.caption("[{:.3f}, {:.3f}]".format(*ci["demographic_parity_gap"]))

    st.caption(
        f"Brackets: {settings.ci_level:.0%} bootstrap confidence intervals. ✅ passes, ❌ fails, "
        "❔ undecided: the interval holds the limit itself, so another group of students of this "
        "size could change the verdict. A gap cannot be negative and chance only widens it, so "
        "its interval leans upward."
    )
    st.markdown("---")
    group_data = fairness["group_metrics"]
    group_labels = fairness["groups"]

    metric_choices = ["accuracy", "tpr", "fpr", "precision", "positive_rate"]
    metric_labels = {
        "accuracy": "Accuracy",
        "tpr": "True Positive Rate (Equal Opportunity)",
        "fpr": "False Positive Rate",
        "precision": "Precision (Predictive Parity)",
        "positive_rate": "Positive Rate (Demographic Parity)",
    }
    selected_metric = st.selectbox(
        "Show metric:",
        metric_choices,
        format_func=lambda m: metric_labels[m],
    )

    gender_map = {"0": "Female", "1": "Male", "2": "Non-binary"}
    first_gen_map = {"0": "Continuing", "1": "First-Gen"}

    def label_group(g):
        if group_col == "gender":
            return gender_map.get(g, g)
        if group_col == "first_gen":
            return first_gen_map.get(g, g)
        return g  # for ses_index binned groups: "Low" / "Medium" / "High"

    display_labels = [label_group(g) for g in group_labels]
    vals = [group_data[g].get(selected_metric, 0.0) for g in group_labels]
    ns = [group_data[g].get("n", 0) for g in group_labels]
    bounds = [fairness["group_intervals"][g][selected_metric] for g in group_labels]

    bar_fig = go.Figure(
        go.Bar(
            x=display_labels,
            y=vals,
            text=[f"{v:.3f} (n={n})" for v, n in zip(vals, ns, strict=True)],
            textposition="inside",
            insidetextanchor="start",
            marker_color=["#3987e5"] * len(vals),
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [max(0.0, hi - v) for v, (_, hi) in zip(vals, bounds, strict=True)],
                "arrayminus": [max(0.0, v - lo) for v, (lo, _) in zip(vals, bounds, strict=True)],
                "color": "#cfd8dc",
            },
        )
    )
    bar_fig.update_layout(
        title=f"{metric_labels[selected_metric]} by {selected_group_label}",
        yaxis={"range": [0, 1.15]},
        height=380,
        **CHART_LAYOUT,
    )
    st.plotly_chart(bar_fig, width="stretch")

    with st.expander("View raw group metrics table"):
        table_rows = []
        for g in group_labels:
            row = {"Group": label_group(g)}
            row.update({metric_labels.get(k, k): round(v, 4) for k, v in group_data[g].items()})
            table_rows.append(row)
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
