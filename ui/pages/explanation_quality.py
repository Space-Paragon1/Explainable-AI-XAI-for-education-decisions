"""Explanation Quality page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import DARK_LAYOUT, FRIENDLY, MODEL_LABELS
from ui.context import get_service
from xai_ed.config import GLASS_BOX_MODELS
from xai_ed.quality import VERSION_LABELS

# The leaderboard's colours: two hues that stay apart for colour-blind readers on the dark
# background, and two marker shapes that say the same without colour
KINDS = {True: ("Glass box", "#3987e5", "circle"), False: ("Black box", "#d95926", "square")}
REFERENCE = {"color": "#c3c2b7", "symbol": "line-ns-open", "size": 16, "line": {"width": 3}}

quality = get_service().explanation_quality()

st.subheader("Explanation Quality")
st.caption(
    "On real students nobody knows the true reasons, so an explanation can sound right and be "
    "wrong. The simulated course knows them: here every explanation and every piece of advice "
    "is scored against what is true."
)
if not quality:
    st.warning(
        "No results yet. Run `xai-ed quality`. It needs the simulator's complete records of "
        "the whole window (`XAI_ED_MISSING_DATA=none`, `XAI_ED_PREDICTION_WEEK=6`)."
    )
    st.stop()

ev, models = quality["evaluation"], quality["models"]
n_courses, k, level = ev["courses"]["n"], ev["top_k"], ev["ci_level"]
names = sorted(models, key=lambda m: m not in GLASS_BOX_MODELS)
labels = [MODEL_LABELS.get(n, n) for n in names]
if not n_courses:
    st.warning("Run without fresh courses (`XAI_ED_QUALITY_COHORTS=0`): nothing to compare here.")
    st.stop()

versions = ev["courses"]["hyperparameters"]
version = versions[0]
if len(versions) > 1:
    version = st.radio(
        "Models with", versions, format_func=VERSION_LABELS.__getitem__, horizontal=True
    )
courses: dict[str, dict[str, Any]] = {n: models[n]["courses"][version] for n in names}


def mean_text(entry: dict[str, Any] | None, percent: bool = False) -> str:
    if not entry:
        return "—"
    form = ".0%" if percent else ".2f"
    text = f"{entry['mean']:{form}}"
    if "interval" in entry:
        text += f" [{entry['interval'][0]:{form}}, {entry['interval'][1]:{form}}]"
    return text


def layout(fig: go.Figure, title: str) -> None:
    fig.update_layout(
        height=110 + 36 * len(names),
        margin={"l": 10, "r": 20, "t": 30, "b": 40},
        xaxis={"title": title, "gridcolor": "#2a2f3a"},
        yaxis={
            "categoryorder": "array",
            "categoryarray": list(reversed(labels)),
            "automargin": True,
        },
        legend={"orientation": "h", "y": 1.14, "x": 0},
        **DARK_LAYOUT,
    )


# ── Are the reasons right? ────────────────────────────────────────────────────

st.markdown("#### Are the reasons right?")
fig = go.Figure()
for glass, (kind, color, symbol) in KINDS.items():
    mine = [n for n in names if (n in GLASS_BOX_MODELS) == glass]
    dots = [(v, MODEL_LABELS[n]) for n in mine for v in courses[n]["rank_correlation"]["values"]]
    fig.add_trace(
        go.Scatter(
            x=[x for x, _ in dots],
            y=[y for _, y in dots],
            mode="markers",
            marker={"color": color, "symbol": symbol, "size": 7, "opacity": 0.35},
            showlegend=False,
            hovertemplate="%{y}, one course: %{x:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[courses[n]["rank_correlation"]["mean"] for n in mine],
            y=[MODEL_LABELS[n] for n in mine],
            mode="markers",
            name=kind,
            marker={"color": color, "symbol": symbol, "size": 13},
            hovertemplate="%{y}, mean: %{x:.2f}<extra></extra>",
        )
    )
fig.add_trace(
    go.Scatter(
        x=[courses[n]["same_for_everyone"]["mean"] for n in names],
        y=labels,
        mode="markers",
        name="One list for everyone",
        marker=REFERENCE,
        hovertemplate="%{y}, one list for everyone: %{x:.2f}<extra></extra>",
    )
)
layout(fig, "Agreement with the true ranking of the features (Kendall's τ)")
st.plotly_chart(fig, width="stretch")
st.caption(
    f"Each model fitted on {n_courses} freshly simulated courses: a small dot per course, a "
    "large one for the mean. τ is 1 when an explanation ranks the features as the truth does "
    "and 0 when the two are unrelated. The bar is the score of giving every student the "
    "model's average ranking: an explanation that does not beat it says nothing particular "
    "about the student."
)
st.dataframe(
    pd.DataFrame(
        {
            "Model": MODEL_LABELS[n],
            "Kind": KINDS[n in GLASS_BOX_MODELS][0],
            "Ranking (τ)": mean_text(courses[n]["rank_correlation"]),
            f"Top {k} right": mean_text(courses[n]["top_k_precision"], percent=True),
            "Students given a wrong reason": mean_text(courses[n]["wrong_reason"], percent=True),
        }
        for n in names
    ),
    width="stretch",
    hide_index=True,
)
null = ", ".join(FRIENDLY.get(f, f) for f in quality["truth"]["null_features"])
st.caption(
    f"Brackets: {level:.0%} intervals for the mean over courses. Wrong reason: among the {k} "
    "main reasons given, at least one truly pushes the other way or has no effect "
    f"({null} never has a direct one)."
)

# ── Does the advice work? ─────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Does the advice work?")
advised = [n for n in names if "promised" in courses[n]]
fig = go.Figure()
for n in advised:
    c = courses[n]
    fig.add_trace(
        go.Scatter(
            x=[c["true_gain"]["mean"], c["promised"]["mean"]],
            y=[MODEL_LABELS[n]] * 2,
            mode="lines",
            line={"color": "#5b6270", "width": 3},
            showlegend=False,
            hoverinfo="skip",
        )
    )
for key, name, marker in (
    ("promised", "Promised by the model", {"symbol": "circle-open", "line": {"width": 2}}),
    ("true_gain", "True", {"symbol": "circle"}),
    ("random_gain", "Random advice", REFERENCE),
):
    fig.add_trace(
        go.Scatter(
            x=[courses[n][key]["mean"] for n in advised],
            y=[MODEL_LABELS[n] for n in advised],
            mode="markers",
            name=name,
            marker={"color": "#3987e5", "size": 13, **marker},
            hovertemplate=f"%{{y}}, {name.lower()}: %{{x:.3f}}<extra></extra>",
        )
    )
layout(fig, "Mean rise in P(mastery) of the flagged students advised")
fig.update_xaxes(rangemode="tozero")
st.plotly_chart(fig, width="stretch")
st.dataframe(
    pd.DataFrame(
        {
            "Model": MODEL_LABELS[n],
            "Delivered": mean_text(courses[n]["delivered"], percent=True),
            "Delivered, with knock-on effects": mean_text(
                courses[n]["delivered_knock_on"], percent=True
            ),
            "Advice with no real gain": mean_text(courses[n]["no_real_gain"], percent=True),
            "Rise from the best possible advice": f"{courses[n]['best_gain']['mean']:.2f}",
        }
        for n in advised
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "Delivered: the true rise over the promised one, everything else held where it was. "
    "Knock-on effects add what the changes cause in turn: more practice also raises the quiz "
    "score. No real gain: the true P(mastery) rises by less than one point. The best possible "
    "advice takes as many steps, chosen by someone who knows the true model."
)

# ── Glass box against black box ───────────────────────────────────────────────

test = quality["glass_vs_black"].get(version)
if test:
    st.markdown("---")
    st.markdown("#### Does a readable model explain itself better?")
    questions = {
        "rank_correlation": "Ranking of the features (τ)",
        "wrong_reason": "Students given a wrong reason",
        "delivered": "Share of the promised rise delivered",
    }
    st.dataframe(
        pd.DataFrame(
            {
                "Measure": questions[m],
                "Glass box − black box": f"{t['difference']:+.2f} "
                f"[{t['lower']:+.2f}, {t['upper']:+.2f}]",
                "p (Holm)": "< 0.0001" if t["p_holm"] < 1e-4 else f"{t['p_holm']:.4f}",
            }
            for m, t in test["tests"].items()
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"{MODEL_LABELS[test['glass_box']]} against {MODEL_LABELS[test['black_box']]}: the best "
        "of each kind at predicting, not at explaining, paired by course."
    )

# ── SHAP or LIME ──────────────────────────────────────────────────────────────

compared = [n for n in names if models[n]["methods"]]
if compared:
    st.markdown("---")
    st.markdown("#### SHAP or LIME?")
    rows = []
    for n in compared:
        scores = models[n]["methods"]["scores"]
        gap = scores["lime"]["rank_correlation_minus_shap"]
        lo, hi = gap["confidence_interval"]
        exact = scores.get("shap_interventional")
        rows.append(
            {
                "Model": MODEL_LABELS[n],
                "SHAP (τ)": f"{scores['shap']['metrics']['rank_correlation']:.2f}",
                "LIME (τ)": f"{scores['lime']['metrics']['rank_correlation']:.2f}",
                "LIME − SHAP": f"{gap['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                "Interventional SHAP (τ)": f"{exact['metrics']['rank_correlation']:.2f}"
                if exact
                else "same as SHAP",
                "SHAP with LIME (τ)": f"{models[n]['shap_vs_lime']['metrics']['rank_agreement']:.2f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        f"The pipeline's own models on the same {models[compared[0]]['methods']['n_students']} "
        "test students. τ: agreement with the true ranking, and in the last column of the two "
        "methods with each other. LIME fits a smooth line through a model's predictions, which averages "
        "out the noise of an overfitted one and blurs a good one."
    )

# ── Interactions ──────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Do the models find the true interaction?")
true_pair = quality["truth"]["interactions"]["strongest"][0]["features"]


def pair_text(features: list[str]) -> str:
    return " × ".join(FRIENDLY.get(f, f) for f in features)


st.dataframe(
    pd.DataFrame(
        {
            "Model": MODEL_LABELS[n],
            "Pairs it makes interact": i["n_pairs"],
            "Rank of the true pair": str(i["true_pair_rank"] or "—"),
            "Its strongest pair": pair_text(i["strongest"][0]["features"])
            if i["strongest"]
            else "—",
        }
        for n in names
        for i in [models[n]["interactions"]]
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    f"One pair truly interacts: {pair_text(true_pair)}. Logistic regression, the sparse GAM and "
    "the scorecard add their features up, so they can hold no interaction at all."
)
