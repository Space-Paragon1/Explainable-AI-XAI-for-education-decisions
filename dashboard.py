"""
dashboard.py — Interactive Streamlit dashboard for XAI-ED.

Run with:
    streamlit run dashboard.py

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
from ui.context import render_sidebar

PAGES_DIR = PROJECT_ROOT / "ui" / "pages"
PAGES = [
    ("home.py", "Home", "🏠"),
    ("student_overview.py", "Student Overview", "👤"),
    ("shap_explanations.py", "SHAP Explanations", "🔍"),
    ("counterfactual.py", "Counterfactual", "🔄"),
    ("what_if.py", "What-If Simulator", "🎛️"),
    ("model_comparison.py", "Model Comparison", "📊"),
    ("leaderboard.py", "Leaderboard", "🏆"),
    ("fairness.py", "Fairness Analysis", "⚖️"),
    ("explanation_quality.py", "Explanation Quality", "🎯"),
    ("explanation_checks.py", "Explanation Checks", "🔁"),
    ("other_explanations.py", "Other Explanations", "🧩"),
    ("research_metrics.py", "Research Metrics", "🔬"),
    ("instructor_report.py", "Instructor Report", "📋"),
]

st.set_page_config(
    page_title="XAI-ED Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

navigation = st.navigation(
    [
        st.Page(PAGES_DIR / file, title=title, icon=icon, default=(i == 0))
        for i, (file, title, icon) in enumerate(PAGES)
    ]
)
render_sidebar()
navigation.run()
