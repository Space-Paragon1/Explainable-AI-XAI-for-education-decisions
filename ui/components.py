"""
components.py — Constants, styling and chart builders shared by the dashboard pages.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from xai_ed.config import FEATURE_COLUMNS, MODEL_LABELS

__all__ = [
    "CHART_LAYOUT",
    "FEATURE_RANGES",
    "FRIENDLY",
    "KINDS",
    "MODEL_LABELS",
    "NEUTRAL",
    "inject_css",
    "lime_bar_chart",
    "shap_bar_chart",
    "top_k",
]

FRIENDLY = {
    "study_time_min": "Study Time (min/wk)",
    "practice_completion_rate": "Practice Completion",
    "avg_quiz_score": "Avg Quiz Score",
    "quiz_attempts": "Quiz Attempts",
    "hint_usage_rate": "Hint Usage Rate",
    "attendance_rate": "Attendance Rate",
    "days_since_last_activity": "Days Since Last Activity",
    "stress_index": "Stress Index",
    "prereq_mastery": "Prereq Mastery",
    "device_reliability": "Device Reliability",
}

FEATURE_RANGES = {
    "study_time_min": (0.0, 900.0, 1.0),
    "practice_completion_rate": (0.0, 1.0, 0.01),
    "avg_quiz_score": (0.0, 100.0, 0.5),
    "quiz_attempts": (0.0, 25.0, 1.0),
    "hint_usage_rate": (0.0, 1.0, 0.01),
    "attendance_rate": (0.0, 1.0, 0.01),
    "days_since_last_activity": (0.0, 30.0, 0.5),
    "stress_index": (0.0, 1.0, 0.01),
    "prereq_mastery": (0.0, 1.0, 0.01),
    "device_reliability": (0.0, 1.0, 0.01),
}

# Glass box or black box: two hues that stay apart for colour-blind readers on a light and
# a dark background, and two marker shapes that say the same without colour
KINDS = {True: ("Glass box", "#3987e5", "circle"), False: ("Black box", "#d95926", "square")}

# No colours of its own: background and text follow the reader's light or dark theme
CHART_LAYOUT = {"plot_bgcolor": "rgba(0,0,0,0)", "paper_bgcolor": "rgba(0,0,0,0)"}
NEUTRAL = "#8a8984"  # lines that must be seen on either


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .risk-badge-on  { background:#1b5e20; color:white; border-radius:8px;
                          padding:6px 18px; font-size:1.1rem; font-weight:700; }
        .risk-badge-off { background:#b71c1c; color:white; border-radius:8px;
                          padding:6px 18px; font-size:1.1rem; font-weight:700; }
        .metric-card    { background:rgba(128,128,128,0.14); border-radius:10px; padding:14px; margin:6px; }
        .section-header { font-size:1.15rem; font-weight:600; margin-top:1rem; }
        .home-chip      { display:inline-block; background:rgba(57,135,229,0.16); border:1px solid #3987e5;
                          border-radius:20px; padding:4px 14px; margin:3px;
                          font-size:0.85rem; font-weight:600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def shap_bar_chart(feature_names, shap_vals, title="Local SHAP Contributions", margins=None):
    """One bar per feature; ``margins`` adds each value's range and fades the uncertain ones."""
    colors = ["#d95926" if v < 0 else "#3987e5" for v in shap_vals]
    fig = go.Figure(
        go.Bar(
            x=shap_vals,
            y=feature_names,
            orientation="h",
            marker_color=colors,
            **_bar_labels(shap_vals, margins),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP value (log-odds; + = toward on track)",
        height=380,
        margin={"l": 180, "r": 30, "t": 40, "b": 30},
        yaxis={"autorange": "reversed"},
        **CHART_LAYOUT,
    )
    return fig


def _bar_labels(values, margins):
    if margins is None:
        return {"text": [f"{v:+.4f}" for v in values], "textposition": "outside"}
    firm = [abs(v) > m for v, m in zip(values, margins, strict=True)]
    return {
        # Labels at the end of a bar would sit on top of its range
        "marker_opacity": [1.0 if f else 0.4 for f in firm],
        "error_x": {"type": "data", "array": margins, "color": NEUTRAL, "thickness": 1.5},
        "customdata": [
            [m, "holds" if f else "may point the other way"]
            for m, f in zip(margins, firm, strict=True)
        ],
        "hovertemplate": "%{y}: %{x:+.3f} ± %{customdata[0]:.3f}<br>"
        "Direction %{customdata[1]}<extra></extra>",
    }


def lime_bar_chart(feature_names, lime_vals, title="Local LIME Contributions"):
    colors = ["#d95926" if v < 0 else "#3987e5" for v in lime_vals]
    reach = 1.45 * max(1e-9, *(abs(v) for v in lime_vals))  # room for the numbers
    fig = go.Figure(
        go.Bar(
            x=lime_vals,
            y=feature_names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in lime_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis={"title": "LIME weight (+ = toward on track)", "range": [-reach, reach]},
        height=380,
        margin={"l": 180, "r": 30, "t": 40, "b": 30},
        yaxis={"autorange": "reversed"},
        **CHART_LAYOUT,
    )
    return fig


def group_chart(groups):
    """One bar per group of reasons (``xai_ed.effects.group_attributions``)."""
    fig = go.Figure(
        go.Bar(
            x=list(groups.values),
            y=list(groups.index),
            orientation="h",
            marker_color=["#d95926" if v < 0 else "#3987e5" for v in groups.values],
            text=[f"{v:+.2f}" for v in groups.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    reach = max(abs(float(v)) for v in groups.values) * 1.25 or 1.0
    fig.update_layout(
        xaxis={"title": "Sum of SHAP values (+ = toward on track)", "range": [-reach, reach]},
        yaxis={"autorange": "reversed", "automargin": True},
        height=210,
        margin={"l": 10, "r": 30, "t": 10, "b": 40},
        **CHART_LAYOUT,
    )
    return fig


def top_k(values, k=5):
    """[(feature, value)] sorted by |value|, largest first."""
    pairs = sorted(
        zip(FEATURE_COLUMNS, values, strict=True), key=lambda kv: abs(kv[1]), reverse=True
    )
    return pairs[:k]
