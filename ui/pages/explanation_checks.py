"""Explanation Checks page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import CHART_LAYOUT, KINDS, MODEL_LABELS
from ui.context import get_service
from xai_ed.config import GLASS_BOX_MODELS
from xai_ed.explanation_checks import CHECK_LABELS

checks = get_service().explanation_checks()

st.subheader("Explanation Checks")
st.caption(
    "Nobody knows why a real student is at risk, so nobody can say whether an explanation is "
    "right. It can still be checked: do the reasons given drive the model's prediction, and "
    "does the student keep them when the model is trained on other students?"
)
if not checks:
    st.warning("No results yet. Run `xai-ed checks`.")
    st.stop()

ev, datasets = checks["evaluation"], checks["datasets"]
k, level = ev["top_k"], ev["ci_level"]
chosen = st.radio(
    "Students of", list(datasets), format_func=lambda d: datasets[d]["title"], horizontal=True
)
data = datasets[chosen]
models: dict[str, dict[str, Any]] = data["models"]
names = sorted(models, key=lambda m: m not in GLASS_BOX_MODELS)
labels = [MODEL_LABELS.get(n, n) for n in names]
st.caption(
    f"{data['point']}: {data['n_students']} test students explained, {data['n_reasons']} "
    f"possible reasons, models trained on {data['n_train']:,} students."
)


def with_interval(part: dict[str, Any], key: str, form: str = ".2f") -> str:
    lo, hi = part["confidence_intervals"][key]
    return f"{part['metrics'][key]:{form}} [{lo:{form}}, {hi:{form}}]"


def layout(fig: go.Figure, title: str, rows: list[str]) -> None:
    fig.update_layout(
        height=110 + 36 * len(rows),
        margin={"l": 10, "r": 20, "t": 30, "b": 40},
        xaxis={"title": title, "gridcolor": "#2a2f3a"},
        yaxis={"categoryorder": "array", "categoryarray": rows[::-1], "automargin": True},
        legend={"orientation": "h", "y": 1.14, "x": 0},
        **CHART_LAYOUT,
    )


# ── Stable ────────────────────────────────────────────────────────────────────

st.markdown("#### Would other training students have given the same reasons?")
fig = go.Figure()
for glass, (kind, color, symbol) in KINDS.items():
    mine = [n for n in names if (n in GLASS_BOX_MODELS) == glass]
    values = [models[n]["stability"]["metrics"]["rank_agreement"] for n in mine]
    ci = [models[n]["stability"]["confidence_intervals"]["rank_agreement"] for n in mine]
    fig.add_trace(
        go.Scatter(
            x=values,
            y=[MODEL_LABELS[n] for n in mine],
            mode="markers",
            name=kind,
            marker={"color": color, "symbol": symbol, "size": 13},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [hi - v for v, (_, hi) in zip(values, ci, strict=True)],
                "arrayminus": [v - lo for v, (lo, _) in zip(values, ci, strict=True)],
                "color": color,
                "width": 0,
            },
            hovertemplate="%{y}, after a refit: %{x:.2f}<extra></extra>",
        )
    )
fig.add_trace(
    go.Scatter(
        x=[models[n]["stability"]["metrics"]["like_everyone"] for n in names],
        y=labels,
        mode="markers",
        name="Like everyone's",
        marker={
            "color": "#c3c2b7",
            "symbol": "line-ns-open",
            "size": 16,
            "line": {"width": 3},
        },
        hovertemplate="%{y}, like everyone's: %{x:.2f}<extra></extra>",
    )
)
layout(fig, "Agreement between two rankings of the reasons (Kendall's τ)", labels)
fig.update_xaxes(range=[0, 1])
st.plotly_chart(fig, width="stretch")
st.caption(
    f"Each model was trained on {ev['refits']} random halves of the training students. The dot: "
    "how alike the resulting explanations of one student are (1: the same ranking, 0: "
    "unrelated). The bar: how alike a student's ranking is to the average student's. A bar "
    "near 1 means everyone is told much the same, which is stable but not about them."
)
st.dataframe(
    pd.DataFrame(
        {
            "Model": MODEL_LABELS[n],
            "Kind": KINDS[n in GLASS_BOX_MODELS][0],
            "Same ranking (τ)": with_interval(models[n]["stability"], "rank_agreement"),
            f"Same top {k}": with_interval(models[n]["stability"], "top_k_jaccard"),
            "Same main reason": with_interval(models[n]["stability"], "same_main_reason", ".0%"),
            "Almost identical student (τ)": with_interval(
                models[n]["stability"], "nudged_rank_agreement"
            ),
        }
        for n in names
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    f"Same top {k}: reasons both explanations name, over those either names. Almost identical "
    f"student: every value moved by at most {ev['nudge_width']:.0%} of the ranking of all "
    f"students. Brackets: {level:.0%} intervals over the students."
)

# ── Faithful ──────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Do the reasons drive the prediction?")
st.dataframe(
    pd.DataFrame(
        {
            "Model": MODEL_LABELS[n],
            "Reasons taken away": with_interval(models[n]["faithfulness"], "deletion"),
            "One list for everyone": f"{models[n]['faithfulness']['metrics']['deletion_one_list']:.2f}",
            "Reasons put back": with_interval(models[n]["faithfulness"], "insertion"),
            "Sums of attributions": with_interval(models[n]["faithfulness"], "sensitivity_n"),
        }
        for n in names
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "How fast the prediction moves when the reasons are taken away (or put back) in the order "
    "the explanation gives: 0 is no better than a random order, 1 the best order there is. "
    "Sums: the correlation between the attributions of a few reasons, added up, and what "
    "taking those away does. High numbers mean the explanation describes the model well, not "
    "that the model is right."
)

# ── Remove and retrain ────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Do the important reasons carry the information?")
rows = []
for n in names:
    row = {
        "Model": MODEL_LABELS[n],
        "All reasons": f"{models[n]['retrained'][0]['auc_full']:.3f}",
    }
    for r in models[n]["retrained"]:
        lo, hi = r["extra_loss_ci"]
        row[f"Without its top {r['dropped']}"] = f"{r['auc_top']:.3f}"
        row[f"Without {r['dropped']} at random"] = f"{r['auc_random']:.3f}"
        row[f"Extra loss ({r['dropped']})"] = f"{r['extra_loss']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    rows.append(row)
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.caption(
    "ROC-AUC of the model trained again without the reasons it calls most important, and "
    f"without as many others (mean of {ev['random_sets']} random sets). If the important ones "
    "carried nothing special, the extra loss would be zero. When other reasons say much the "
    "same, they can stand in for the missing ones and the loss stays small."
)

# ── What the checks are worth ─────────────────────────────────────────────────

validity = checks["validity"]
if validity and validity["checks"]:
    st.markdown("---")
    st.markdown("#### What are these checks worth?")
    ranked = sorted(
        ((c, r) for c, r in validity["checks"].items() if r), key=lambda x: -x[1]["mean"]
    )
    rows_ = [CHECK_LABELS[c] for c, _ in ranked]
    spread = [r.get("interval", [r["mean"]] * 2) for _, r in ranked]
    fig = go.Figure(
        go.Scatter(
            x=[r["mean"] for _, r in ranked],
            y=rows_,
            mode="markers",
            marker={"color": "#3987e5", "size": 12},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [hi - r["mean"] for (_, r), (_, hi) in zip(ranked, spread, strict=True)],
                "arrayminus": [
                    r["mean"] - lo for (_, r), (lo, _) in zip(ranked, spread, strict=True)
                ],
                "color": "#3987e5",
                "width": 0,
            },
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        )
    )
    layout(fig, "Correlation with being right", rows_)
    fig.update_xaxes(range=[min(0.0, *(lo for lo, _ in spread)), 1])
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Measured on {validity['n_courses']} simulated courses, where the true reasons are "
        f"known: over {validity['n_models_compared']} models, does a better score on the check "
        "go with explanations that are closer to the truth? 1: the check puts the models in "
        "the right order. 0: it says nothing."
    )
    version = validity["hyperparameters"][0]
    known = validity["models"][version]
    st.dataframe(
        pd.DataFrame(
            {
                "Model": MODEL_LABELS[n],
                "Wrong reason, least stable third": f"{known[n]['wrong_reason_least_stable']['mean']:.0%}",
                "Wrong reason, most stable third": f"{known[n]['wrong_reason_most_stable']['mean']:.0%}",
                "Stability and being right (Spearman)": f"{known[n]['within']['mean']:.2f}"
                if known[n]["within"]
                else "—",
            }
            for n in names
            if n in known
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "The same question for the students of one model: how many get a wrong reason among "
        f"their top {k}, for those whose explanation changes most after a refit and those "
        "whose explanation changes least."
    )
