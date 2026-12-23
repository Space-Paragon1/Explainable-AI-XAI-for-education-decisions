"""Caseload page of the XAI-ED dashboard: whom an advisor sees first, and what they decide."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import FRIENDLY
from ui.context import get_caller, get_context, get_desk, get_service, open_student, seen
from xai_ed.caseload import ORDERS, who_is_reached
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.intake import IntakeError, read_students, safe_csv
from xai_ed.oversight import OUTCOMES, REASONS, OversightError
from xai_ed.recourse import INSTITUTION_ACTIONS
from xai_ed.translator import describe_value

ctx, desk, caller, svc = get_context(), get_desk(), get_caller(), get_service()
model = ctx.model_name


def plan_text(option: dict) -> str:
    steps = [
        f"{FRIENDLY[f]} {describe_value(f, c['from'])} → {describe_value(f, c['to'])}"
        for f, c in option["changes"].items()
    ]
    rare = "" if option["plausible"] else ", few students look like this"
    return f"{'; '.join(steps)} (effort {option['effort']:.0f}{rare})"


st.title("Caseload")
col_order, col_capacity = st.columns(2)
with col_order:
    order = st.radio("Order", list(ORDERS), format_func=ORDERS.__getitem__, horizontal=True)
with col_capacity:
    capacity = st.number_input(
        "How many students can you see today?", 1, 500, svc.settings.advisor_capacity or 10
    )
queue = desk.caseload(model, order, int(capacity))
if queue.empty:
    st.success("Nobody is waiting: every flagged student has been decided on.")
    st.stop()
st.caption(
    f"{len(queue)} students are waiting; the first {min(int(capacity), len(queue))} fit in today. "
    "Students who objected to their flag come first. Those you have decided on leave the list."
)
st.dataframe(
    pd.DataFrame(
        {
            "Today": ["●" if t else "" for t in queue["today"]],
            "Student": queue["student_id"],
            "Chance of missing mastery": queue["at_risk"],
            "Next step": queue["next_step"],
            "Effort left": queue["effort"].where(np.isfinite(queue["effort"])),
            "Support to offer": [
                ", ".join(INSTITUTION_ACTIONS[s].label for s in given) for given in queue["support"]
            ],
            "Note": [
                "objected" if c else ("model cannot tell" if u else "")
                for c, u in zip(queue["contested"], queue["model_cannot_tell"], strict=True)
            ],
        }
    ),
    column_config={
        "Chance of missing mastery": st.column_config.ProgressColumn(
            format="percent", min_value=0, max_value=1
        ),
        "Effort left": st.column_config.NumberColumn(
            format="%.0f",
            help="Places in the class (percentile points) the easiest plan asks for, after support",
        ),
    },
    hide_index=True,
    height=330,
)
groups = desk.groups()
if groups is not None:
    with st.expander("Who fits in today, by group"):
        for axis in ("ses_index", "first_gen"):
            reached = who_is_reached(queue, groups[axis])
            st.markdown(
                " · ".join(
                    f"{r.group}: {r.seen_today:.0%} of {r.waiting}" for r in reached.itertuples()
                )
            )

# ── One student ───────────────────────────────────────────────────────────────

st.divider()
student_id = st.selectbox("Student", queue["student_id"], help="In the order of the list above")
open_student(student_id)  # the other pages follow
seen("caseload", student_id)
st.subheader(f"Student {student_id}")
left, right = st.columns([3, 2])
with left:
    for sentence in desk.narrative(model, student_id, "advisor").sentences:
        st.markdown(f"- {sentence}")
    st.download_button(
        "Brief as PDF",
        desk.student_page(model, student_id, "advisor"),
        file_name=f"brief-{student_id}.pdf",
        mime="application/pdf",
    )
with right:
    advice = svc.student_advice(model, student_id)
    after = advice["after_support"] if advice else None
    if advice and advice["support"]:
        st.markdown("**First, what we can do**")
        for s in advice["support"]:
            st.markdown(f"- {INSTITUTION_ACTIONS[s].label}")
        if after["enough"]:
            st.markdown("With that, the model expects the student to be on track.")
        elif after["option"]:
            st.markdown("**Then, with that support**")
            st.markdown(f"- {plan_text(after['option'])}")
    if advice and advice["options"]:
        st.markdown("**Plans without support** (least effort first)")
        for option in advice["options"]:
            st.markdown(f"- {plan_text(option)}")
        if not advice["holds"]:
            st.warning("Models trained on other students disagree with these plans.")
    elif after and (after["enough"] or after["option"]):
        st.info("Without support, no plan the student could follow is enough.")
    elif advice:  # nor is there always a support to offer
        st.info("No plan that is enough was found. Talk to the student.")

with st.form("decision", clear_on_submit=True):
    st.markdown("**Your decision**")
    support = st.radio("Does this student get support?", ["Yes", "No"], horizontal=True) == "Yes"
    reason = st.selectbox(
        "Reason (needed when you decide against the model)",
        [None, *REASONS],
        format_func=lambda r: "–" if r is None else REASONS[r],
    )
    note = st.text_area("Note", max_chars=2000)
    if st.form_submit_button("Record the decision"):
        fields = svc.prediction(model, desk.student(student_id))
        try:
            desk.log.decide(
                student_id,
                model,
                fields["flagged_at_risk"],
                support,
                by=caller.name,
                reason=reason,
                note=note,
                mastery_probability=fields["mastery_probability"],
            )
            st.rerun()
        except OversightError as e:
            st.error(str(e))

# ── Objections ────────────────────────────────────────────────────────────────

waiting = [c for c in desk.log.contests() if c["answer"] is None]
if waiting:
    st.divider()
    st.subheader(f"{len(waiting)} objection{'s' if len(waiting) > 1 else ''} to answer")
for c in waiting:
    with st.form(f"answer-{c['id']}"):
        st.markdown(f"**{c['student_id']}** ({c['at'][:10]}): {c['note']}")
        if c["about"]:
            st.markdown("Says this is wrong: " + ", ".join(FRIENDLY[f] for f in c["about"]))
        outcome = st.selectbox("Outcome", list(OUTCOMES), format_func=OUTCOMES.__getitem__)
        reply = st.text_area("Your answer (the student will read it)", max_chars=2000)
        if st.form_submit_button("Answer"):
            try:
                desk.log.answer(c["id"], outcome, by=caller.name, note=reply)
                st.rerun()
            except OversightError as e:
                st.error(str(e))

# ── A class list ──────────────────────────────────────────────────────────────

st.divider()
with st.expander("Predict for a class list (CSV)"):
    st.caption(f"Columns: student_id, {', '.join(FEATURE_COLUMNS)}. Nothing is stored.")
    file = st.file_uploader("Class list", type="csv")
    if file is not None:
        try:
            intake = read_students(file.getvalue())
        except IntakeError as e:
            st.error(str(e))
        else:
            if intake.problems:
                st.warning(f"{intake.n_rows - len(intake.students)} rows cannot be used:")
                st.dataframe(pd.DataFrame(intake.problems), hide_index=True)
            if len(intake.students):
                rows = pd.DataFrame(desk.score(model, intake))
                rows = rows[["student_id", "mastery_probability", "risk_tier", "flagged_at_risk"]]
                st.dataframe(rows, hide_index=True)
                st.download_button(
                    "Save as CSV", safe_csv(rows, index=False), file_name="predictions.csv"
                )
