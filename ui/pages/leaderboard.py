"""Leaderboard page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import DARK_LAYOUT, MODEL_LABELS
from ui.context import get_service

# Glass boxes and black boxes: two hues that stay apart for colour-blind readers on the
# dark background, and two marker shapes that say the same without colour
KINDS = {True: ("Glass box", "#3987e5", "circle"), False: ("Black box", "#d95926", "square")}

service = get_service()
boards = service.leaderboard()
saved = service.benchmarks()
datasets: dict[str, Any] = saved.get("datasets", {})
level = saved.get("ci_level") or service.settings.ci_level


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def text(value: float, ci: list[float] | None, sign: str = "") -> str:
    out = f"{value:{sign}.3f}"
    return f"{out} [{ci[0]:{sign}.3f}, {ci[1]:{sign}.3f}]" if ci else out


def p_text(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


st.subheader("Leaderboard")
st.caption(
    "The same models, hyperparameters, calibration and decision policy on simulated students "
    "and on real ones. Where it can, each benchmark trains on earlier students and tests on "
    "later ones."
)

absent = [d for d in datasets.values() if d["status"] != "evaluated"]
if absent or not datasets:
    names = ", ".join(f"**{d['title']}** (`{d['how_to_get']}`)" for d in absent)
    st.info(
        f"Not evaluated on this computer: {names}. Then run `xai-ed benchmark`."
        if names
        else "No public dataset has been evaluated. Run `xai-ed fetch oulad`, then "
        "`xai-ed benchmark`."
    )

if not boards:
    st.warning("No results yet. Run `make all`.")
    st.stop()

# ── One dataset ───────────────────────────────────────────────────────────────

titles = {b["dataset"]: b["title"] for b in boards}
default = "oulad" if "oulad" in titles else next(iter(titles))
left, right = st.columns(2)
dataset = left.selectbox(
    "Dataset", list(titles), index=list(titles).index(default), format_func=titles.__getitem__
)
points = {b["point"]: b for b in boards if b["dataset"] == dataset}
point = right.selectbox(
    "Prediction made at",
    list(points),
    index=len(points) - 1,
    format_func=lambda k: points[k]["label"],
)
board = points[point]
before = board["at_risk_rate_train"]
trained_on = f"{board['n_train']:,} trained on"
if before is not None:
    trained_on = f"{before:.1%} of the {board['n_train']:,} trained on"
st.markdown(
    f"**At risk** here means: {board['at_risk']} ({board['at_risk_rate']:.1%} of the "
    f"{board['n_test']:,} students tested; {trained_on}). {board['design']}."
)

rows = board["rows"]
fig = go.Figure()
for glass, (kind, color, symbol) in KINDS.items():
    mine = [r for r in rows if r["glass_box"] == glass]
    if not mine:
        continue
    auc = [r["metrics"]["roc_auc"] for r in mine]
    ci = [r["confidence_intervals"]["roc_auc"] for r in mine]
    fig.add_trace(
        go.Scatter(
            x=auc,
            y=[label(r["model"]) for r in mine],
            mode="markers",
            name=kind,
            marker={"color": color, "symbol": symbol, "size": 11},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [hi - a for a, (_, hi) in zip(auc, ci, strict=True)],
                "arrayminus": [a - lo for a, (lo, _) in zip(auc, ci, strict=True)],
                "color": color,
                "thickness": 2,
                "width": 0,
            },
            customdata=ci,
            hovertemplate="%{y}: %{x:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
            "<extra></extra>",
        )
    )
fig.update_layout(
    height=90 + 36 * len(rows),
    margin={"l": 10, "r": 20, "t": 30, "b": 40},
    xaxis={"title": f"ROC-AUC with {level:.0%} confidence interval", "gridcolor": "#2a2f3a"},
    yaxis={
        "categoryorder": "array",
        "categoryarray": [label(r["model"]) for r in reversed(rows)],
        "automargin": True,
    },
    legend={"orientation": "h", "y": 1.12, "x": 0},
    **DARK_LAYOUT,
)
st.plotly_chart(fig, width="stretch")

shown = {
    "ROC-AUC": "roc_auc",
    "At-risk recall": "at_risk_recall",
    "At-risk precision": "at_risk_precision",
    "ECE": "ece",
    "At-risk PR-AUC": "at_risk_pr_auc",
}
st.dataframe(
    pd.DataFrame(
        {
            "Model": label(r["model"]),
            "Kind": KINDS[r["glass_box"]][0],
            "Fairness": ", ".join(f"{n} {k}" for k, n in r["fairness"].items() if n),
            **{
                title: text(r["metrics"][k], r["confidence_intervals"].get(k))
                for title, k in shown.items()
            },
        }
        for r in rows
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    f"Brackets: {level:.0%} confidence intervals. Fairness: on how many audit axes (such as "
    "gender or deprivation) the model passes, fails, or stays undecided because its intervals "
    "hold a limit."
)

# ── Glass box against black box ───────────────────────────────────────────────

tested = [b for b in boards if b["glass_vs_black"]]
if tested:
    st.markdown("#### Does a readable model cost accuracy?")
    st.caption(
        "The best glass box against the best black box on every dataset, both picked on "
        "training data only. A positive difference favours the glass box. p-values are "
        "Holm-adjusted across a dataset's prediction points."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Dataset": b["title"],
                "Prediction made at": b["label"],
                "Glass box": label(t["glass_box"]),
                "Black box": label(t["black_box"]),
                "ROC-AUC difference": text(
                    t["difference"], [t["difference_lower"], t["difference_upper"]], "+"
                ),
                "p (Holm)": p_text(t.get("p_holm", t["p_value"])),
            }
            for b in tested
            for t in [b["glass_vs_black"]]
        ),
        width="stretch",
        hide_index=True,
    )

# ── How early ─────────────────────────────────────────────────────────────────

same = datasets.get(dataset, {}).get("same_students")
if same:
    st.markdown("#### How early can we predict?")
    st.caption(
        f"The group above changes from one point to the next, as students leave. This table "
        f"follows the same {same['n']:,} students, present at every point "
        f"({same['at_risk_rate']:.1%} at risk)."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Model": label(name),
                **{
                    points[k]["label"]: text(m["roc_auc"][k], m["roc_auc_ci"][k])
                    for k in m["roc_auc"]
                },
                "Gain, first to last": text(m["gain"], m["gain_ci"], "+"),
            }
            for name, m in same["models"].items()
        ),
        width="stretch",
        hide_index=True,
    )

info = datasets.get(dataset)
if info:
    with st.expander("About this dataset"):
        st.markdown(info["summary"])
        for note in info["notes"]:
            st.markdown(f"- {note}")
        if info["citation"]:
            st.markdown(f"Source: [{info['citation']}]({info['url']}) Licence: {info['licence']}.")
