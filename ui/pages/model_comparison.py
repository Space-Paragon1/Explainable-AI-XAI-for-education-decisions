"""Model Comparison page of the XAI-ED dashboard (``streamlit run dashboard.py``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from ui.components import CHART_LAYOUT, MODEL_LABELS, NEUTRAL
from ui.context import get_context, get_service, load_metrics
from xai_ed.decision import mastery_proba
from xai_ed.evaluate import binary_metrics, evaluate_binary, get_calibration_data
from xai_ed.policy import (
    DECISION_CURVE_THRESHOLDS,
    at_capacity,
    cost_threshold,
    implied_cost_ratio,
    net_benefit,
    net_benefit_flag_all,
)
from xai_ed.train_model import CalibratedModel

ctx = get_context()
X_test, y_test = ctx.X_test, ctx.y_test
y = np.asarray(y_test).astype(int)
all_models = get_service().models()
saved = load_metrics()
ev: dict[str, Any] = saved.get("evaluation", {})
level = ev.get("ci_level")


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def with_ci(name: str, key: str, value: float) -> str:
    """``0.804 [0.781, 0.826]`` when the evaluate stage saved an interval for it."""
    ci = saved.get(name, {}).get("confidence_intervals", {}).get(key)
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{value:.3f}"


def p_text(p: float | None) -> str:
    return "—" if p is None else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


st.subheader("Model Comparison")

# ── Test metrics ──────────────────────────────────────────────────────────────

p_test = {name: mastery_proba(m.pipeline, X_test) for name, m in all_models.items()}
rows = []
for name, m in all_models.items():
    metrics = evaluate_binary(m.pipeline, X_test, y_test)
    cv = saved.get(name, {}).get("cross_validation", {}).get("roc_auc")
    rows.append(
        {
            "Model": label(name),
            "Threshold": f"{metrics['threshold']:.3f}",
            "At-risk recall": with_ci(name, "at_risk_recall", metrics["at_risk_recall"]),
            "At-risk precision": with_ci(name, "at_risk_precision", metrics["at_risk_precision"]),
            "ROC-AUC": with_ci(name, "roc_auc", metrics["roc_auc"]),
            "ECE": with_ci(name, "ece", metrics["ece"]),
            "Brier": f"{metrics['brier_score']:.3f}",
            "CV ROC-AUC": f"{cv['mean']:.3f} ± {cv['std']:.3f}" if cv else "—",
            "Flag rate": f"{metrics['flag_rate']:.1%}",
        }
    )
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

policy = ev.get("decision_policy", "recall")
policy_text = {
    "recall": f"to catch {ev.get('target_at_risk_recall', 0.8):.0%} of at-risk students",
    "cost": (
        f"to minimise cost, a missed at-risk student costing "
        f"{ev.get('cost_missed_at_risk', 0) / ev.get('cost_unneeded_outreach', 1):g} "
        "unneeded outreaches"
    ),
    "capacity": f"to flag the {ev.get('outreach_capacity', 0.2):.0%} advisors can reach",
}.get(policy, "")
st.caption(
    "At-risk metrics treat *needing support* as the positive class. Each model flags a student "
    "when calibrated P(mastery) is below its threshold, chosen on out-of-fold training "
    f"predictions {policy_text}. ECE = expected calibration error (lower is better)."
    + (
        f" Brackets: {level:.0%} bootstrap confidence intervals over test students. Resampling "
        "makes ECE look larger, so its interval can lie wholly above the estimate."
        if level
        else ""
    )
)

# ── Do the models differ? ─────────────────────────────────────────────────────

if saved.get("auc_tests") or saved.get("mcnemar_tests"):
    st.markdown("#### Do the models differ?")
    rate = ev.get("matched_flag_rate")
    auc_table = pd.DataFrame(
        {
            "Model A": label(t["model_a"]),
            "Model B": label(t["model_b"]),
            "ROC-AUC difference (A − B)": (
                f"{t['difference']:+.3f} "
                f"[{t['difference_lower']:+.3f}, {t['difference_upper']:+.3f}]"
            ),
            "DeLong p (Holm)": p_text(t.get("p_holm")),
        }
        for t in saved.get("auc_tests", [])
    )
    mc_table = pd.DataFrame(
        {
            "Model A": label(t["model_a"]),
            "Model B": label(t["model_b"]),
            "A wrong, B right": t.get("n01"),
            "A right, B wrong": t.get("n10"),
            "McNemar p (Holm)": p_text(t.get("p_holm", t.get("p_value"))),
        }
        for t in saved.get("mcnemar_tests", [])
    )
    if not auc_table.empty:
        st.markdown("**Ranking**: difference in ROC-AUC, by DeLong's test")
        st.dataframe(auc_table, width="stretch", hide_index=True)
    if not mc_table.empty:
        st.markdown(
            "**Who gets flagged**: McNemar's test"
            + (
                f", each model flagging its highest-risk {rate:.1%}"
                if isinstance(rate, float)
                else ""
            )
        )
        st.dataframe(mc_table, width="stretch", hide_index=True)
    st.caption(
        "DeLong's test compares how well two models rank students over all thresholds. "
        "McNemar's test compares who they flag when both flag the same number of students, "
        "so neither looks different just because its threshold flags more. p-values are "
        "Holm-adjusted across all pairs; below 0.05 the difference is unlikely to be chance."
    )

# ── Glass box or black box? ───────────────────────────────────────────────────

head_to_head = saved.get("glass_vs_black")
scorecards = [
    saved[n]["glass_box"]
    for n in all_models
    if saved.get(n, {}).get("glass_box", {}).get("kind") == "PointsScorecard"
]
if head_to_head or scorecards:
    st.markdown("#### Glass box or black box?")
if head_to_head:
    lo, hi = head_to_head["difference_lower"], head_to_head["difference_upper"]
    st.markdown(
        f"Best glass box **{label(head_to_head['glass_box'])}** against best black box "
        f"**{label(head_to_head['black_box'])}**, each chosen on training data: ROC-AUC "
        f"difference {head_to_head['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}], "
        f"DeLong p = {p_text(head_to_head['p_value'])}."
    )
    if lo <= 0 <= hi:
        st.info(
            "The interval includes zero: on this data the model you can read in full gives "
            "up no measurable accuracy."
        )
    st.caption(
        "Glass boxes (logistic regression, EBM, sparse GAM, points scorecard) can be read in "
        "full; black boxes only through explanations. For decisions about people, prefer the "
        "glass box when it does as well (Rudin, 2019)."
    )
for card in scorecards:
    st.markdown("**Points scorecard**: add up a student's risk points (bins with 0 left out)")
    st.dataframe(
        pd.DataFrame([r for r in card["points"] if r["points"]]).rename(
            columns={"feature": "Feature", "range": "Range", "points": "Points"}
        ),
        width="stretch",
        hide_index=True,
    )
    if card.get("flag_at_points") is not None:
        st.caption(f"Flag a student at {card['flag_at_points']} points or more.")

# ── When to refer to a human ──────────────────────────────────────────────────

conformal_rows = []
conformal_level = None
for n in all_models:
    c = saved.get(n, {}).get("conformal")
    if not c:
        continue
    m, band = c["metrics"], c["rule"]["band"]
    conformal_level = 1.0 - c["rule"]["alpha"]
    conformal_rows.append(
        {
            "Model": label(n),
            "Refer band (P(mastery))": f"{band[0]:.2f}–{band[1]:.2f}" if band else "none",
            "Referred": m["refer_rate"],
            "Coverage, at risk": m["coverage_at_risk"],
            "Coverage, on track": m["coverage_on_track"],
            "Accuracy when decided": m["decided_accuracy"],
        }
    )
if conformal_rows and conformal_level is not None:
    st.markdown("#### When to refer to a human")
    st.dataframe(
        pd.DataFrame(conformal_rows).style.format(
            dict.fromkeys(
                ("Referred", "Coverage, at risk", "Coverage, on track", "Accuracy when decided"),
                "{:.0%}",
            )
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Conformal prediction sets at {conformal_level:.0%} for each outcome, calibrated on "
        "out-of-fold training predictions and tested here. A student in the band could be "
        "either: the model cannot tell, so an advisor should decide. Coverage is how often "
        "the set holds the student's real outcome."
    )

# ── Is tuning worth it? ───────────────────────────────────────────────────────

nested = get_service().nested_cv()
if nested.get("models"):
    st.markdown("#### Is tuning worth it?")
    st.dataframe(
        pd.DataFrame(
            {
                "Model": label(n),
                "Hand-set": f"{m['default']['roc_auc']['mean']:.3f}",
                "Tuned": f"{m['tuned']['roc_auc']['mean']:.3f}",
                "Promised": f"{m['promised_gain']['mean']:+.3f}",
                "Delivered": f"{m['gain']['mean']:+.3f} "
                f"[{m['gain']['lower']:+.3f}, {m['gain']['upper']:+.3f}]",
                "p (Holm)": p_text(m["gain"]["p_holm"]),
            }
            for n, m in nested["models"].items()
        ),
        width="stretch",
        hide_index=True,
    )
    n_outer = nested["outer_folds"] * nested["outer_repeats"]
    best = nested["pick_best"]
    truth_text = (
        f" The true P(mastery) reaches {nested['truth']['roc_auc']['mean']:.3f}."
        if "truth" in nested
        else ""
    )
    st.caption(
        f"Nested cross-validation on the {nested['n_train']} training students: in each of "
        f"{n_outer} outer folds a model is tuned on one part ({nested['trials']} Optuna trials) "
        "and scored by ROC-AUC on the part held out, next to the hand-set hyperparameters. "
        "*Promised* is the gain the search itself reported; *delivered* is what was left on "
        f"students it never saw, with a {nested['ci_level']:.0%} interval. Picking the best tuned model in "
        f"each fold gives {best['roc_auc']['mean']:.3f}.{truth_text} The models in this "
        "dashboard keep the hand-set hyperparameters."
    )

# ── How early can we predict? ─────────────────────────────────────────────────

timeline = get_service().timeline()
if timeline.get("models"):
    st.markdown("#### How early can we predict?")
    tl_fig = go.Figure()
    n_models = len(timeline["models"])
    for i, (n, m) in enumerate(timeline["models"].items()):
        rows = m["weeks"]
        auc = [r["roc_auc"] for r in rows]
        dodge = 0.3 * (i / max(n_models - 1, 1) - 0.5)  # side by side, so intervals stay apart
        tl_fig.add_trace(
            go.Scatter(
                x=[r["week"] + dodge for r in rows],
                y=auc,
                mode="lines+markers",
                name=label(n),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [r["roc_auc_ci"][1] - a for r, a in zip(rows, auc, strict=True)],
                    "arrayminus": [a - r["roc_auc_ci"][0] for r, a in zip(rows, auc, strict=True)],
                    "thickness": 1,
                },
            )
        )
    if "truth" in timeline:
        tl_fig.add_hline(
            y=timeline["truth"]["roc_auc"],
            line={"dash": "dash", "color": "gray"},
            annotation_text="true P(mastery), whole window",
            annotation_position="top left",
        )
    tl_fig.update_layout(
        xaxis_title="Prediction week (features recorded by the end of week k)",
        yaxis_title="Test ROC-AUC",
        xaxis={"tickmode": "linear", "dtick": 1},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22},
        height=460,
        **CHART_LAYOUT,
    )
    st.plotly_chart(tl_fig, width="stretch")
    last = timeline["window_weeks"]
    st.caption(
        "Each model refitted on what had been recorded by the end of each week and tested on "
        f"the same students. No significant loss against week {last} (DeLong, Holm-adjusted) "
        "from week: "
        + ", ".join(
            f"{label(n)} {m['no_significant_loss_from']}" for n, m in timeline["models"].items()
        )
        + ". No significant loss is not the same as no loss: see the intervals."
    )

# ── When data is missing ──────────────────────────────────────────────────────

missing = get_service().missing_data()
if missing.get("models"):
    st.markdown("#### When data is missing")
    who = missing["missingness"]
    strategy_names = {
        "complete": "No gaps (reference)",
        "indicators": "Median + flag (default)",
        "impute": "Median only",
        "drop": "Complete records only",
    }
    missing_rows = []
    for n, rows in missing["models"].items():
        for s, r in rows.items():
            g = r["with_missing_record"]
            vs = r.get("vs_indicators")
            missing_rows.append(
                {
                    "Model": label(n),
                    "Training": strategy_names.get(s, s),
                    "ROC-AUC": f"{r['roc_auc']:.3f} [{r['roc_auc_ci'][0]:.3f}, "
                    f"{r['roc_auc_ci'][1]:.3f}]",
                    "vs default (p, Holm)": p_text(vs["p_holm"]) if vs else "—",
                    "At-risk recall, gap": g["at_risk_recall"],
                    "Flag rate, gap": g["flag_rate"],
                    "Bias, gap": f"{g['bias']:+.3f} [{g['bias_ci'][0]:+.3f}, "
                    f"{g['bias_ci'][1]:+.3f}]",
                }
            )
    st.dataframe(
        pd.DataFrame(missing_rows).style.format(
            dict.fromkeys(("At-risk recall, gap", "Flag rate, gap"), "{:.0%}")
        ),
        width="stretch",
        hide_index=True,
    )
    ses = who["any_missing_by_ses"]
    st.caption(
        "The enrolment survey, placement check and weekly quizzes go missing more often for "
        f"the students they would show to be struggling: {who['any_missing']:.0%} of students "
        f"have a gap ({ses['low']:.0%} of the lowest SES third, {ses['high']:.0%} of the "
        f"highest), and {who['at_risk_rate']['missing']:.0%} of them are at risk against "
        f"{who['at_risk_rate']['complete']:.0%} of the others. Each model trained four ways "
        f'and tested on the same {missing["n_test"]} students; "gap" columns are the '
        f"{missing['n_test_with_missing_record']} with a missing record. Bias: mean predicted "
        "minus true P(mastery) (+ = too optimistic)."
    )
    equity = missing.get("equity")
    if equity:

        def mean(estimate):
            return estimate["mean"] if estimate else None

        harm_rows = []
        for n, m in equity["models"].items():
            for who, before in m["harms"]["complete"]["missing"].items():
                if who in equity["differences"]:
                    continue
                after = m["harms"]["indicators"]
                harm_rows.append(
                    {
                        "Model": label(n),
                        "Students": who,
                        "Nothing missing": mean(after["recorded"][who]["stigma"]),
                        "A record missing": mean(after["missing"][who]["stigma"]),
                        "Had it been there": mean(before["stigma"]),
                    }
                )
        st.dataframe(
            pd.DataFrame(harm_rows).style.format(
                dict.fromkeys(list(harm_rows[0])[2:], "{:.0%}"), na_rep="—"
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "What a missing record costs students who are on track: how many are flagged without "
            f"need, by group. The default (median + flag), trained on {equity['courses']} fresh "
            f"courses and judged on {equity['n_fresh']:,} other students. Ask for the record before acting on a flag. "
            "`report.md` has missed support, intervals and gaps of other strengths."
        )

# ── Operating points ──────────────────────────────────────────────────────────

st.markdown("#### Operating points")
alternatives = [
    {
        "Model": label(name),
        "Policy": pol + (" (active)" if pol == saved[name]["decision"].get("policy") else ""),
        "Threshold": f"{alt['threshold']:.3f}",
        "Implied cost ratio": f"{alt['implied_cost_ratio']:.2f}",
        "Flag rate": f"{alt['flag_rate']:.1%}",
        "At-risk recall": f"{alt['at_risk_recall']:.3f}",
        "At-risk precision": f"{alt['at_risk_precision']:.3f}",
        "Cost per student": f"{alt['expected_cost']:.3f}",
    }
    for name in all_models
    for pol, alt in saved.get(name, {}).get("decision", {}).get("alternatives", {}).items()
]
if alternatives:
    st.dataframe(pd.DataFrame(alternatives), width="stretch", hide_index=True)
    st.caption(
        "Each policy's threshold comes from training data; the other columns are test results. "
        "The implied cost ratio is how many unneeded outreaches one missed at-risk student must "
        "be worth for that threshold to be the best choice."
    )

with st.expander("What if? Choose your own costs and capacity", expanded=not alternatives):
    model_name = ctx.model_name
    model = all_models[model_name].pipeline
    col_cost, col_cap = st.columns(2)
    with col_cost:
        ratio = st.slider(
            "A missed at-risk student costs as much as this many unneeded outreaches",
            1.0,
            20.0,
            float(ev.get("cost_missed_at_risk", 5.0) / ev.get("cost_unneeded_outreach", 1.0)),
            0.5,
        )
        if isinstance(model, CalibratedModel) and hasattr(model, "oof_p_mastery_"):
            t = cost_threshold(model.oof_y_, model.oof_p_mastery_, ratio, 1.0)
            m = binary_metrics(y, p_test[model_name], t)
            st.metric("Cost-optimal threshold (from training data)", f"{t:.3f}")
            st.markdown(
                f"On the test set {label(model_name)} would flag **{m['flag_rate']:.1%}** of "
                f"students, catching **{m['at_risk_recall']:.1%}** of those at risk; "
                f"**{m['at_risk_precision']:.1%}** of flags would be right."
            )
        else:
            st.info("This model was saved without out-of-fold predictions; retrain it.")
    with col_cap:
        capacity = st.slider("Advisors can reach this share of students", 0.05, 0.5, 0.2, 0.05)
        cap = at_capacity(y, p_test[model_name], capacity)
        st.metric("Students reached", cap["n_flagged"])
        st.markdown(
            f"Reaching the highest-risk **{capacity:.0%}**, {label(model_name)} would find "
            f"**{cap['recall']:.1%}** of at-risk students, and **{cap['precision']:.1%}** of "
            "those reached would be at risk."
        )
    st.caption(
        f"Model: {label(model_name)} (change it in the sidebar). For calibrated probabilities "
        f"the cost-optimal threshold is about ratio / (1 + ratio) = {ratio / (1 + ratio):.3f}; "
        f"the current threshold {ctx.threshold:.3f} implies a ratio of "
        f"{implied_cost_ratio(ctx.threshold):.2f}."
    )

# ── Curves ────────────────────────────────────────────────────────────────────

st.markdown("---")
roc_fig, cal_fig, dc_fig = go.Figure(), go.Figure(), go.Figure()
pts = DECISION_CURVE_THRESHOLDS
for name, m in all_models.items():
    fpr, tpr, _ = roc_curve(y, p_test[name])
    auc = binary_metrics(y, p_test[name], 0.5)["roc_auc"]
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{label(name)} ({auc:.3f})"))
    cal = get_calibration_data(m.pipeline, X_test, y_test)
    cal_fig.add_trace(
        go.Scatter(
            x=cal["mean_predicted_value"],
            y=cal["fraction_of_positives"],
            name=label(name),
            mode="lines+markers",
        )
    )
    dc_fig.add_trace(
        go.Scatter(x=pts, y=net_benefit(y, p_test[name], pts), mode="lines", name=label(name))
    )

col_roc, col_cal = st.columns(2)
with col_roc:
    roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
    roc_fig.update_layout(
        title="ROC Curves (on-track as positive)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=380,
        **CHART_LAYOUT,
    )
    st.plotly_chart(roc_fig, width="stretch")
with col_cal:
    cal_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
    cal_fig.update_layout(
        title="Calibration Curves (calibrated P(mastery))",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Fraction of Positives",
        height=380,
        **CHART_LAYOUT,
    )
    st.plotly_chart(cal_fig, width="stretch")

dc_fig.add_trace(
    go.Scatter(
        x=pts,
        y=net_benefit_flag_all(y, pts),
        mode="lines",
        name="Reach every student",
        line={"dash": "dash", "color": "gray"},
    )
)
dc_fig.add_hline(y=0, line={"color": NEUTRAL, "width": 1}, annotation_text="Reach no one")
dc_fig.update_layout(
    title="Decision Curves",
    xaxis_title="Risk threshold: P(at risk) at which outreach is worth it",
    yaxis_title="Net benefit",
    yaxis_range=[-0.05, float(np.mean(y == 0)) + 0.03],
    height=400,
    **CHART_LAYOUT,
)
st.plotly_chart(dc_fig, width="stretch")
st.caption(
    "Net benefit counts at-risk students reached per student, minus unneeded outreaches "
    "weighted by the odds of the risk threshold. A model helps at the thresholds where its "
    "curve is above both reaching every student and reaching no one (Vickers & Elkin, 2006)."
)
