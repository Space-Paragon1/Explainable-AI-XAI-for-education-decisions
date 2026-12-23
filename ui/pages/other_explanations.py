"""Other Explanations page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import CHART_LAYOUT, FRIENDLY, MODEL_LABELS, NEUTRAL
from ui.context import get_context, get_service
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.translator import describe_rule, describe_value

ctx = get_context()
service = get_service()
name, label = ctx.model_name, MODEL_LABELS.get(ctx.model_name, ctx.model_name)
methods = service.explanation_methods()
measured: dict[str, Any] = methods.get("models", {}).get(name, {})
sid, row = ctx.student_id, ctx.student_df

st.subheader("Other Explanations")
st.caption(
    "Bars are not the only way to explain a prediction. Each of these answers a different "
    "question, and each says how far it can be trusted."
)
for_student, for_model = st.tabs([f"Student {sid}", f"The whole model ({label})"])


# ── One student ───────────────────────────────────────────────────────────────

with for_student:
    st.markdown("#### Which few facts decide this prediction?")
    rule = service.student_rule(name, row)
    decision = "flagged as at risk" if rule.flagged else "predicted on track"
    if rule.found:
        st.success(
            f"Students with **{describe_rule(rule)}** are {decision} **{rule.precision:.0%}** of "
            "the time, whatever else is true of them."
        )
    else:
        st.warning(
            f"No short rule decides this prediction. The closest: students with "
            f"**{describe_rule(rule)}** are {decision} {rule.precision:.0%} of the time"
            + (
                f", but only {rule.n_fitting} fit it, too few to be sure"
                if rule.too_few_fit
                else ""
            )
            + ". This "
            "student's prediction depends on several features at once."
        )
    checked = measured.get("rules", {})
    holds = checked.get("precision_test")
    st.caption(
        f"Counted over {rule.n_fitting} training students who fit it ({rule.coverage:.0%} of "
        "all)."
        + (
            f" This model has such a rule for {checked['found']:.0%} of students, and the rules "
            f"held for {holds:.0%} of the test students they apply to."
            if holds is not None
            else ""
        )
    )

    st.markdown("---")
    st.markdown("#### What did similar students who succeeded do?")
    peers = service.student_peers(row)
    alike = ", ".join(FRIENDLY.get(f, f).lower() for f in peers.alike_on)
    st.caption(
        f"The {peers.n_succeeded} training students most like this one in {alike} who succeeded, "
        f"next to the {peers.n_others} most like them who did not. Medians of groups, never one "
        "person."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Habit": FRIENDLY.get(str(h.feature), str(h.feature)),
                "This student": describe_value(str(h.feature), float(str(h.student))),
                "Similar, succeeded": describe_value(str(h.feature), float(str(h.succeeded))),
                "Similar, did not": describe_value(str(h.feature), float(str(h.others))),
                "Stands out": "yes" if h.stands_out else "",
            }
            for h in peers.habits.itertuples()
        ),
        width="stretch",
        hide_index=True,
    )
    if not peers.habits["stands_out"].any():
        st.info(
            "Nothing stands out: in every habit that set the successful ones apart, this student "
            "already does about as well."
        )
    similar = (methods.get("similar") or {}).get(name)
    st.caption(
        "Stands out: those who succeeded did better at it than those who did not, and than this "
        "student. It goes together with success; that does not prove it caused it."
        + (
            f" On the simulated students this model flags, doing the same truly raised "
            f"P(mastery) by {100 * similar['metrics']['true_gain']:.0f} points."
            if similar and similar.get("metrics")
            else ""
        )
    )

    st.markdown("---")
    st.markdown("#### Which features matter together?")
    pairs = service.student_interactions(name, row)
    d = len(FEATURE_COLUMNS)
    found = sorted(
        ((2 * pairs[i, j], i, j) for i in range(d) for j in range(i + 1, d)),
        key=lambda p: -abs(p[0]),
    )
    shown = [(v, i, j) for v, i, j in found[:5] if abs(v) > 1e-6]
    if not shown:
        st.info(
            f"{label} adds its features up: none changes what another does, so there is nothing "
            "to show here."
        )
    else:
        fig = go.Figure(
            go.Bar(
                x=[v for v, _, _ in shown],
                y=[
                    f"{FRIENDLY.get(FEATURE_COLUMNS[i], FEATURE_COLUMNS[i])} × "
                    f"{FRIENDLY.get(FEATURE_COLUMNS[j], FEATURE_COLUMNS[j])}"
                    for _, i, j in shown
                ],
                orientation="h",
                marker_color=["#d95926" if v < 0 else "#3987e5" for v, _, _ in shown],
                hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
            )
        )
        fig.update_layout(
            height=90 + 34 * len(shown),
            margin={"l": 10, "r": 20, "t": 10, "b": 40},
            xaxis_title="What the pair adds beyond each on its own (log-odds)",
            yaxis={"autorange": "reversed", "automargin": True},
            **CHART_LAYOUT,
        )
        st.plotly_chart(fig, width="stretch")
        everything = float(np.abs(pairs).sum())
        off = float(np.abs(pairs).sum() - np.abs(np.diag(pairs)).sum())
        st.caption(
            f"The strongest pairs (exact Shapley interaction values). By absolute size, all pairs "
            f"together are {off / everything:.0%} of this explanation; the rest is each feature on "
            "its own."
        )


# ── The whole model ───────────────────────────────────────────────────────────


def _tree_lines(node: dict[str, Any], threshold: float, depth: int = 0) -> list[str]:
    pad = "    " * depth
    if "score" in node:
        verdict = "flagged" if node["score"] < threshold else "on track"
        p = 1 / (1 + np.exp(-node["score"]))
        return [f"{pad}→ {verdict} (P(mastery) about {p:.2f}; {node['share']:.0%} of students)"]
    feature, cut = node["feature"], node["at_most"]
    shown = f"{FRIENDLY.get(feature, feature)} at most {describe_value(feature, cut)}?"
    return [
        f"{pad}{shown}",
        f"{pad}  yes:",
        *_tree_lines(node["yes"], threshold, depth + 1),
        f"{pad}  no:",
        *_tree_lines(node["no"], threshold, depth + 1),
    ]


with for_model:
    if not measured:
        st.info("Nothing measured yet. Run `xai-ed methods`.")
        st.stop()

    st.markdown("#### How does the prediction change with one feature?")
    feature = st.selectbox(
        "Feature", FEATURE_COLUMNS, format_func=lambda f: FRIENDLY.get(f, f), key="curve_feature"
    )
    c = measured["curves"][feature]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[*c["grid"], *c["grid"][::-1]],
            y=[*c["ice_high"], *c["ice_low"][::-1]],
            fill="toself",
            fillcolor="rgba(57,135,229,0.18)",
            line={"width": 0},
            hoverinfo="skip",
            name="80% of students",
        )
    )
    fig.add_trace(
        go.Scatter(x=c["grid"], y=c["ale"], line={"color": "#3987e5", "width": 2}, name=label)
    )
    truth = methods.get("truth_curves")
    if truth:
        fig.add_trace(
            go.Scatter(
                x=truth[feature]["grid"],
                y=truth[feature]["ale"],
                line={"color": NEUTRAL, "width": 2, "dash": "dash"},
                name="The truth",
            )
        )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 20, "t": 30, "b": 40},
        xaxis={"title": FRIENDLY.get(feature, feature), "gridcolor": "#2a2f3a"},
        yaxis={"title": "Effect on the log-odds of mastery", "gridcolor": "#2a2f3a"},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
        **CHART_LAYOUT,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The line is the accumulated local effect: how the average prediction moves as the "
        "feature does, among students who really have about that value. The band holds the "
        "middle 80% of students' own curves; a wide band means the effect depends on the student."
    )

    st.markdown("---")
    st.markdown("#### The model as a small tree")
    tree = measured["tree"]
    fit = tree["fidelity"][str(tree["leaves"])]
    threshold = float(np.log(ctx.threshold / (1 - ctx.threshold)))
    a, b = st.columns(2)
    a.metric("Of the model's predictions explained", f"{fit['variance_explained']:.0%}")
    b.metric(
        "Same decision as the model",
        f"{fit['same_decision']:.0%}",
        help=f"Always giving the more common decision: {fit['same_decision_baseline']:.0%}",
    )
    st.code("\n".join(_tree_lines(tree["splits"], threshold)), language=None)
    st.caption(
        "A tree trained to imitate the model. It is a sketch, not the model: the figures above, "
        "for test students, say how much it leaves out."
    )

    related = measured.get("related")
    if related:
        st.markdown("---")
        st.markdown("#### What the model uses, and what a feature tells us")
        size = related["importance"]
        order = sorted(FEATURE_COLUMNS, key=lambda f: size["interventional"][f])
        fig = go.Figure()
        for kind, title, color, shape in (
            ("interventional", "What the model does with it", "#3987e5", "circle"),
            ("conditional", "What it tells us about the student", "#d95926", "square"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=[size[kind][f] for f in order],
                    y=[FRIENDLY.get(f, f) for f in order],
                    mode="markers",
                    marker={"color": color, "size": 11, "symbol": shape},
                    name=title,
                    hovertemplate="%{y}: %{x:.3f}<extra></extra>",
                )
            )
        fig.update_layout(
            height=400,
            margin={"l": 10, "r": 20, "t": 30, "b": 40},
            xaxis={
                "title": "Mean size of the SHAP value (log-odds)",
                "gridcolor": "#2a2f3a",
                "rangemode": "tozero",
            },
            yaxis={"automargin": True, "gridcolor": "#2a2f3a"},
            legend={"orientation": "h", "y": 1.1, "x": 0},
            **CHART_LAYOUT,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Two kinds of SHAP value for {related['n_students']} test students. Where features go "
            "together, one the model hardly uses can still tell us a lot. To decide what to "
            "change, use the first; the rest of this dashboard does."
        )
