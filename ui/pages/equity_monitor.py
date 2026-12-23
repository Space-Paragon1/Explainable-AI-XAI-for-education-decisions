"""Equity Monitor page of the XAI-ED dashboard: harms, burden, drift and oversight."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import CHART_LAYOUT, KINDS, MODEL_LABELS
from ui.context import get_context, get_desk, get_service
from xai_ed.equity import AXIS_LABELS, HARM_LABELS, HARMS
from xai_ed.monitoring import VERDICTS
from xai_ed.oversight import REASONS
from xai_ed.responsible_report import real_harms

svc, desk, model = get_service(), get_desk(), get_context().model_name
result, advice = svc.equity(), svc.advice()
st.title("Equity Monitor")
if not result:
    st.info("No results yet. Run `xai-ed equity` first.")
    st.stop()

harms, tradeoff, burden, drift, oversight = st.tabs(
    ["Who is harmed", "What would help", "Whose effort", "New classes", "People's decisions"]
)

with harms:
    ev = result["evaluation"]
    st.markdown(
        "Two ways to go wrong: **missed support** (at risk, but not flagged) and a **needless "
        f"flag** (on track, but flagged). On the {ev['n_audit']} audit students, whom no model has "
        "seen."
    )
    axis = st.selectbox("Groups", list(AXIS_LABELS), format_func=AXIS_LABELS.__getitem__)
    found = result["models"][model]["axes"][axis]
    for harm in HARMS:
        g = found["gaps"][harm]
        if g is None:
            text = f"too few students per group to judge (fewer than {ev['min_group']})"
        else:
            sure = "more than chance explains" if g["p_value"] < 0.05 else "chance could explain it"
            text = (
                f"{g['worst']} has {100 * g['gap']:.0f} points more than {g['best']} "
                f"[{100 * g['interval'][0]:.0f}, {100 * g['interval'][1]:.0f}]: {sure}"
            )
        st.markdown(f"- **{HARM_LABELS[harm]}**: {text}.")
    rows = [
        {"Group": g, "Students": r["n"]}
        | {HARM_LABELS[h]: "too few" if r[h] is None else f"{r[h]:.0%}" for h in HARMS}
        for g, r in found["groups"].items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if real := real_harms(svc.benchmarks()):
        st.markdown("**On real students** (each public dataset's best model)")
        st.dataframe(
            pd.DataFrame(
                {
                    "Dataset": r["dataset"],
                    "Groups": r["label"],
                    "Missed support: gap": f"{r['missed_support']:.0%}",
                    "Most missed": r["most_missed"],
                    "Needless flags: gap": f"{r['stigma']:.0%}",
                    "Most flagged without need": r["most_needless"],
                }
                for r in real
            ),
            hide_index=True,
        )

with tradeoff:
    courses = result["mitigation"]["courses"]
    if not courses:
        st.info("What would help is tested on simulated courses, which these data are not.")
    else:
        name = model if model in courses else next(iter(courses))
        points = courses[name]
        st.markdown(
            f"Every remedy tried on {MODEL_LABELS[name]}, over {result['evaluation']['courses']} "
            "simulated courses. Left is fairer, down is more accurate. Which trade to make is the "
            "institution's decision, and should be written down."
        )
        fig = go.Figure()
        for front in (False, True):
            label, color, symbol = KINDS[front]
            own = [p for p in points if p["on_front"] == front]
            fig.add_scatter(
                x=[100 * p["gap_ses_index"]["mean"] for p in own],
                y=[100 * p["mean_harm"]["mean"] for p in own],
                mode="markers",
                name="Nothing beats it" if front else "Something is better on both",
                marker={"color": color, "symbol": symbol, "size": 12},
                text=[
                    result["methods"][p["method"]]
                    + ("" if p["method"] == "none" else f" ({p['strength']:g})")
                    for p in own
                ],
                hovertemplate="%{text}<br>gap %{x:.1f}, harm %{y:.1f}<extra></extra>",
            )
        fig.update_layout(
            xaxis_title="Gap between SES thirds, points",
            yaxis_title="Mean harm, points",
            height=420,
            legend={"orientation": "h", "y": 1.08},
            **CHART_LAYOUT,
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            pd.DataFrame(
                {
                    "Remedy": result["methods"][p["method"]],
                    "Strength": "" if p["method"] == "none" else f"{p['strength']:g}",
                    "Uses the group to decide": "yes" if p["needs_group"] else "no",
                    "SES gap": 100 * p["gap_ses_index"]["mean"],
                    "First-gen gap": 100 * p["gap_first_gen"]["mean"],
                    "Mean harm": 100 * p["mean_harm"]["mean"],
                    "Nothing beats it": "●" if p["on_front"] else "",
                }
                for p in points
            ).round(1),
            hide_index=True,
        )

with burden:
    if model not in advice.get("models", {}):
        st.info("No results for this model. Run `xai-ed advice` on simulated data first.")
    else:
        b = advice["models"][model]["burden"]
        alone, helped = b["alone"], b["supported"]
        st.markdown(
            "Advice asks for effort, and some groups are asked for more. Effort is counted in places "
            "in the class (percentile points), averaged over everyone in the group."
        )
        cols = st.columns(3)
        gap = alone["gaps"]["ses"]["burden"]["mean"]
        left = helped["gaps"]["ses"]["burden"]["mean"]
        cols[0].metric("Low SES is asked for", f"{gap:.0f} more", help="than high SES students")
        cols[1].metric(
            "Once the institution helps", f"{left:.0f} more", f"{left - gap:.0f}", "inverse"
        )
        cols[2].metric(
            "Flagged students with support to offer",
            f"{advice['models'][model]['support']['any']['mean']:.0%}",
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Group": g,
                    "Flagged": f"{r['flag_rate']['mean']:.0%}",
                    "Effort asked": round(r["burden"]["mean"]),
                    "With support": round(helped["groups"][g]["burden"]["mean"]),
                }
                for g, r in alone["groups"].items()
            ),
            hide_index=True,
        )

with drift:
    checks = desk.checks(model)
    if not checks:
        st.info(
            "No new class has been checked. Run `xai-ed monitor class.csv --model " + model + "`."
        )
    for c in reversed(checks):
        with st.container(border=True):
            mark = {"ok": "✅", "watch": "👀", "retrain": "🛑"}[c["verdict"]]
            st.markdown(
                f"{mark} **{c['label']}** ({c['at'][:10]}, {c['n']} students): {VERDICTS[c['verdict']]}."
            )
            for f in c["findings"]:
                st.markdown(f"- {f['text']}")
            if c["groups"]:
                st.caption(
                    "Flagged: "
                    + " · ".join(
                        f"{g} {r['flag_rate']:.0%}" for g, r in c["groups"].items() if "," not in g
                    )
                )

with oversight:
    s = desk.log.summary()
    if s["first_broken_line"] is not None:
        st.error(f"The log was changed after the fact, from line {s['first_broken_line']} on.")
    cols = st.columns(3)
    cols[0].metric("Decisions recorded", sum(m["decisions"] for m in s["models"].values()))
    cols[1].metric("Objections", s["contests"])
    cols[2].metric("Still open", s["open_contests"])
    for name, m in s["models"].items():
        st.markdown(
            f"**{MODEL_LABELS.get(name, name)}**: advisors overruled {m['overruled']} of "
            f"{m['decisions']} decisions (support added {m['support_added']}, withheld "
            f"{m['support_withheld']})."
        )
        for reason, n in m["reasons"].items():
            st.markdown(f"- {REASONS[reason]}: {n}")
