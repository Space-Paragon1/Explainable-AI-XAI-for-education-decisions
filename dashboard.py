"""
dashboard.py — Interactive Streamlit dashboard for XAI-ED.

Run with:
    streamlit run dashboard.py

What is shown depends on who is looking (``xai_ed.access``): a student sees My Page, an
advisor the Caseload and the pages about one student, an equity officer the Equity Monitor
and the results by group, and a researcher everything below.

Pages (ui/pages/):
  1. Home               — project overview, architecture, quick stats
  2. Student Overview   — prediction badge, probability, feature table, explanation
  3. SHAP Explanations  — global summary + local contributions + SHAP vs LIME
  4. Counterfactual     — minimal edits to flip at-risk → on-track
  5. What-If Simulator  — live sliders with real-time prediction update
  6. Model Comparison   — metrics table, CV results, ROC and calibration curves
  7. Leaderboard        — the models on simulated and on real students
  8. Fairness Analysis  — group-level bias metrics with pass/fail indicators
  9. Explanation Quality — explanations and advice scored against the simulator's truth
 10. Explanation Checks — are explanations faithful and stable, on real students too
 11. Other Explanations — a rule, similar students, interactions, effect curves, a small tree
 12. Research Metrics   — CV stability, SHAP vs LIME agreement, flip rates
 13. Instructor Report  — technical view + downloadable JSON
     My Page            — a student's own page: plain words, next steps, "this is wrong"
     Caseload           — whom to see first, a brief per student, decisions with reasons
     Equity Monitor     — who is missed or flagged without need, burden, drift, oversight

The sidebar (model and student) is drawn here once and shared by every page through
``ui.context``; all artifacts are read through ``xai_ed.service.XaiService``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):  # run from a checkout without installing
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ui.components import inject_css
from ui.context import render_sidebar, seen, sign_in
from ui.views import ABOUT_A_STUDENT, PAGES, VIEWS

PAGES_DIR = PROJECT_ROOT / "ui" / "pages"
st.set_page_config(
    page_title="XAI-ED Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

st.sidebar.markdown("## 🎓 XAI-ED")
caller = sign_in()
by_file = {file: (file, title, icon) for file, title, icon in PAGES}
shown = [by_file[f] for f in VIEWS[caller.role]] if caller.role in VIEWS else PAGES
navigation = st.navigation(
    [
        st.Page(PAGES_DIR / file, title=title, icon=icon, default=(i == 0))
        for i, (file, title, icon) in enumerate(shown)
    ]
)
ctx = render_sidebar(pick_student=navigation.title != "Caseload")
if navigation.title in ABOUT_A_STUDENT:
    seen(navigation.title, ctx.student_id)
navigation.run()
