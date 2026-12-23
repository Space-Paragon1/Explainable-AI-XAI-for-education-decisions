"""My Page of the XAI-ED dashboard: what a student sees about themself."""

from __future__ import annotations

import streamlit as st

from ui.components import FRIENDLY
from ui.context import get_caller, get_context, get_desk, seen
from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.narrative import LANGUAGES
from xai_ed.oversight import OUTCOMES, OversightError
from xai_ed.translator import describe_value

ctx, desk, caller = get_context(), get_desk(), get_caller()
seen("my-page", ctx.student_id)

head, choice = st.columns([3, 1])
with head:
    st.title("How your course is going")
with choice:
    language = st.selectbox("Language", list(LANGUAGES), format_func=LANGUAGES.__getitem__)

# No score, no label: the words are checked against the explanation they come from
narrative = desk.narrative(ctx.model_name, ctx.student_id, "student", language)
st.subheader(narrative.sentences[0], anchor=False)
for sentence in narrative.sentences[1:]:
    st.markdown(f"- {sentence}")
st.download_button(
    "Save this page as PDF",
    desk.student_page(ctx.model_name, ctx.student_id, "student", language),
    file_name="my-summary.pdf",
    mime="application/pdf",
)

with st.expander("What this is based on"):
    st.markdown(
        "Your course records so far, compared with those of earlier students. Your name, gender "
        "and background are not used. If a record is wrong, please tell us below."
    )
    for f in FEATURE_COLUMNS:
        if f not in STRUCTURAL_FEATURES:
            st.markdown(f"- {FRIENDLY[f]}: {describe_value(f, float(ctx.student_row[f]))}")

st.subheader("Is something not right?")
st.markdown("If this does not reflect your situation, say so. A person will read it and answer.")
with st.form("contest", clear_on_submit=True):
    about = st.multiselect(
        "Which record is wrong? (optional)", FEATURE_COLUMNS, format_func=FRIENDLY.get
    )
    note = st.text_area("What should we know?", max_chars=2000)
    if st.form_submit_button("Send"):
        try:
            desk.log.contest(ctx.student_id, note, about, by=caller.name)
            st.success("Thank you. An advisor will look at it and answer here.")
        except OversightError as e:
            st.error(str(e))

for c in reversed(desk.log.contests(ctx.student_id)):
    with st.container(border=True):
        st.markdown(f"**You wrote** ({c['at'][:10]}): {c['note'] or 'a record is wrong'}")
        if c["answer"]:
            st.markdown(f"**{OUTCOMES[c['answer']['outcome']]}.** {c['answer']['note']}")
        else:
            st.markdown("_Waiting for an answer._")
