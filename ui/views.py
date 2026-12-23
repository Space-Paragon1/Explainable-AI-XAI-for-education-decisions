"""views.py — The dashboard's pages, and which of them each role sees."""

from __future__ import annotations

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
    ("caseload.py", "Caseload", "🗂️"),
    ("my_page.py", "My Page", "🌱"),
    ("equity_monitor.py", "Equity Monitor", "🧭"),
]
VIEWS = {
    "student": ["my_page.py"],
    "advisor": [
        "caseload.py",
        "student_overview.py",
        "shap_explanations.py",
        "counterfactual.py",
        "what_if.py",
        "other_explanations.py",
        "instructor_report.py",
    ],
    "equity": ["equity_monitor.py", "fairness.py", "leaderboard.py", "explanation_quality.py"],
    "researcher": [
        file
        for file, _, _ in PAGES
        if file not in ("caseload.py", "my_page.py", "equity_monitor.py")
    ],
}
# Pages about the student chosen in the sidebar: who opened them is written to the audit log
ABOUT_A_STUDENT = {title for file, title, _ in PAGES if file in VIEWS["advisor"][1:]}
