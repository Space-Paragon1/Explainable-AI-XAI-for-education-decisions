"""
test_dashboard.py — Headless smoke test of the multipage Streamlit dashboard.

Renders every page against a fresh pipeline run, for each model and a few students,
and checks that the explanations shown come from the stored SHAP rows.
"""

from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard.py"
PAGES = sorted(p.name for p in (ROOT / "ui" / "pages").glob("*.py") if p.name != "__init__.py")
# Pages that show a SHAP caption for the selected student
SHAP_PAGES = ["student_overview.py", "shap_explanations.py", "instructor_report.py"]


@pytest.fixture
def dashboard(pipeline_run, monkeypatch):
    monkeypatch.setenv("XAI_ED_DATA_DIR", str(pipeline_run.paths.data_dir))
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(pipeline_run.paths.outputs_dir))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(DASHBOARD), default_timeout=300).run()
    yield at
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def quality_dashboard(quality_run, monkeypatch):
    monkeypatch.setenv("XAI_ED_DATA_DIR", str(quality_run.settings.data_dir))
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(quality_run.settings.outputs_dir))
    st.cache_data.clear()
    st.cache_resource.clear()
    yield AppTest.from_file(str(DASHBOARD), default_timeout=300).run()
    st.cache_data.clear()
    st.cache_resource.clear()


def _errors(at):
    return [e.value for e in at.exception]


def _shap_captions(at):
    return [c.value for c in at.caption if "SHAP" in c.value or "features," in c.value]


def _open(at, page):
    at.switch_page(f"ui/pages/{page}")
    return at.run()


def test_dashboard_renders_without_errors(dashboard):
    assert not _errors(dashboard)
    model_box, student_box = dashboard.sidebar.selectbox[0], dashboard.sidebar.selectbox[1]
    assert model_box.label == "Select Model"
    assert student_box.label == "Student ID (test set)"
    assert all(str(o).startswith("S") for o in student_box.options)


def test_every_page_renders(dashboard):
    assert len(PAGES) == 13
    for page in PAGES:
        at = _open(dashboard, page)
        assert not _errors(at), (page, _errors(at))


def test_every_model_and_student_renders_with_stored_shap(dashboard, pipeline_run):
    at = dashboard
    students = list(at.sidebar.selectbox[1].options)
    for page in SHAP_PAGES:
        at = _open(at, page)
        for model in pipeline_run.models:
            for sid in (students[0], students[len(students) // 2], students[-1]):
                at.sidebar.selectbox[0].set_value(model)
                at.sidebar.selectbox[1].set_value(sid)
                at.run()
                assert not _errors(at), (page, model, sid, _errors(at))
                captions = _shap_captions(at)
                assert captions, f"no SHAP caption rendered on {page}"
                assert all("live" not in c for c in captions), captions
                assert any("stored" in c for c in captions), captions


def test_selection_is_shared_across_pages(dashboard, pipeline_run):
    at = dashboard
    students = list(at.sidebar.selectbox[1].options)
    at.sidebar.selectbox[0].set_value(pipeline_run.models[-1])
    at.sidebar.selectbox[1].set_value(students[5])
    at.run()
    at = _open(at, "instructor_report.py")
    assert at.sidebar.selectbox[0].value == pipeline_run.models[-1]
    assert at.sidebar.selectbox[1].value == students[5]


def test_a_student_the_model_cannot_decide_is_referred(dashboard, pipeline_run):
    """The overview warns, and the instructor report recommends an advisor."""
    from xai_ed.service import XaiService

    svc = XaiService(pipeline_run.settings)
    X = svc.require_data().X_test
    model = pipeline_run.models[0]
    referred = [
        sid
        for sid in dashboard.sidebar.selectbox[1].options
        if svc.prediction(model, X.loc[[sid]])["conformal"]["refer_to_human"]
    ]
    decided = [sid for sid in dashboard.sidebar.selectbox[1].options if sid not in referred]
    assert referred and decided
    at = _open(dashboard, "student_overview.py")
    at.sidebar.selectbox[0].set_value(model)
    for sid, expect in ((referred[0], True), (decided[0], False)):
        at.sidebar.selectbox[1].set_value(sid)
        at.run()
        assert not _errors(at)
        assert any("Refer to an advisor" in w.value for w in at.warning) == expect, sid
    at = _open(at, "instructor_report.py")
    at.sidebar.selectbox[1].set_value(referred[0])
    at.run()
    assert any("Recommended action: Refer to an advisor" in c.value for c in at.code)


def test_weeks_are_shown_for_a_student_and_for_the_models(dashboard):
    at = _open(dashboard, "student_overview.py")
    assert not _errors(at)
    assert any("Week by week" in m.value for m in at.markdown)
    at = _open(at, "model_comparison.py")
    assert any("How early can we predict?" in m.value for m in at.markdown)
    assert any("No significant loss" in c.value for c in at.caption)


def test_comparison_page_shows_whether_tuning_is_worth_it(dashboard):
    at = _open(dashboard, "model_comparison.py")
    assert not _errors(at)
    assert any("Is tuning worth it?" in m.value for m in at.markdown)
    assert any("Delivered" in df.value.columns for df in at.dataframe)


def test_leaderboard_page_shows_every_dataset(dashboard):
    at = _open(dashboard, "leaderboard.py")
    dataset, point = at.main.selectbox[0], at.main.selectbox[1]
    assert dataset.options == [
        "Simulated course",
        "Open University (OULAD)",
        "UCI Student Performance",
    ]
    assert dataset.value == "oulad" and point.value == "week_8", "opens on real students"
    headings = [m.value for m in at.markdown]
    assert any("Does a readable model cost accuracy?" in h for h in headings)
    assert any("How early can we predict?" in h for h in headings)
    for name in ("synthetic", "uci_student"):
        at = at.main.selectbox[0].set_value(name).run()
        assert not _errors(at), (name, _errors(at))
        assert at.main.selectbox[0].value == name


def test_leaderboard_page_says_how_to_get_the_data(dashboard, pipeline_run):
    path = pipeline_run.settings.metrics_dir / "benchmarks.json"
    kept = path.read_text()
    try:
        path.unlink()
        at = _open(dashboard, "leaderboard.py")
        assert not _errors(at), _errors(at)
        assert any("xai-ed fetch oulad" in i.value for i in at.info)
    finally:
        path.write_text(kept)


def test_fairness_page_says_which_students_it_measures(dashboard, pipeline_run):
    at = _open(dashboard, "fairness.py")
    assert not _errors(at)
    n = round(pipeline_run.settings.audit_size * pipeline_run.settings.n_students)
    assert any(f"{n} audit students" in c.value for c in at.caption)


def test_comparison_page_shows_when_to_refer(dashboard):
    at = _open(dashboard, "model_comparison.py")
    text = " ".join(m.value for m in at.markdown)
    assert "When to refer to a human" in text
    assert any("Refer band (P(mastery))" in df.value.columns for df in at.dataframe)


def test_comparison_page_shows_the_glass_box_head_to_head(dashboard):
    """The fixture trains a scorecard, so the page shows the test and the points table."""
    at = _open(dashboard, "model_comparison.py")
    assert not _errors(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Glass box or black box?" in text
    assert "Points scorecard" in text
    assert any("Points" in df.value.columns for df in at.dataframe)


def test_a_student_with_a_gap_renders_everywhere(dashboard, pipeline_run):
    """The test run has missing records: every page handles a student with gaps."""
    from xai_ed.service import XaiService

    X = XaiService(pipeline_run.settings).require_data().X_test
    gappy = [sid for sid in dashboard.sidebar.selectbox[1].options if X.loc[sid].isna().any()]
    assert gappy
    at = dashboard
    at.sidebar.selectbox[1].set_value(gappy[0])
    at.run()
    for page in PAGES:
        at = _open(at, page)
        assert not _errors(at), (page, _errors(at))
    at = _open(at, "student_overview.py")
    assert any("not recorded" in str(df.value.values) for df in at.dataframe)
    assert any("Not recorded:" in c.value for c in at.caption)
    at = _open(at, "shap_explanations.py")
    assert any("LIME needs every value recorded" in i.value for i in at.info)
    at = _open(at, "model_comparison.py")
    assert any("When data is missing" in m.value for m in at.markdown)


def test_quality_page_says_when_there_is_no_truth(dashboard):
    """The records of the test run have gaps, so its explanations cannot be scored."""
    at = _open(dashboard, "explanation_quality.py")
    assert not _errors(at), _errors(at)
    assert any("xai-ed quality" in w.value for w in at.warning)


def test_checks_page_covers_every_dataset(dashboard, pipeline_run):
    at = _open(dashboard, "explanation_checks.py")
    assert not _errors(at), _errors(at)
    choice = at.main.radio[0]
    assert len(choice.options) == 3, "the simulated course, OULAD and UCI"
    for dataset in ("oulad", "uci_student", "synthetic"):
        at = at.main.radio[0].set_value(dataset).run()
        assert not _errors(at), (dataset, _errors(at))
        stable, faithful, retrained, worth = (df.value for df in at.dataframe)
        assert all(len(t) == len(pipeline_run.models) for t in (stable, faithful, retrained, worth))
    headings = " ".join(m.value for m in at.markdown)
    assert "What are these checks worth?" in headings


def test_checks_page_says_when_there_are_no_checks(quality_dashboard):
    at = _open(quality_dashboard, "explanation_checks.py")
    assert not _errors(at), _errors(at)
    assert any("xai-ed checks" in w.value for w in at.warning)


def test_quality_page_shows_both_versions_of_the_models(quality_dashboard, quality_run):
    at = _open(quality_dashboard, "explanation_quality.py")
    assert not _errors(at), _errors(at)
    headings = " ".join(m.value for m in at.markdown)
    for question in ("Are the reasons right?", "Does the advice work?", "SHAP or LIME?"):
        assert question in headings
    tables = [df.value for df in at.dataframe]
    assert all(len(t) == len(quality_run.models) for t in tables if "Kind" in t.columns)
    first = tables[0].to_dict()
    at = at.main.radio[0].set_value("tuned").run()
    assert not _errors(at), _errors(at)
    assert at.dataframe[0].value.to_dict() != first, "tuning changes the models"


def test_pages_say_how_far_to_trust_an_explanation(quality_dashboard, quality_run):
    at = _open(quality_dashboard, "shap_explanations.py")
    assert not _errors(at), _errors(at)
    model = at.sidebar.selectbox[0].value
    wrong = quality_run.result["models"][model]["courses"]["hand_set"]["wrong_reason"]["mean"]
    note = next(i.value for i in at.info if "How far to trust this" in i.value)
    assert f"{wrong:.0%} of students" in note
    at = _open(at, "research_metrics.py")
    assert not _errors(at), _errors(at)
    assert any("Same ranking" in m.label for m in at.metric)
    # Advice is judged where there is some: for the first flagged student who gets any
    at = _open(at, "counterfactual.py")
    for student in at.sidebar.selectbox[1].options:
        at = at.sidebar.selectbox[1].set_value(student).run()
        assert not _errors(at), _errors(at)
        if any("What this advice is worth" in i.value for i in at.info):
            return
    raise AssertionError("no student was told what the advice is worth")


def test_shap_page_says_how_sure_an_explanation_is(dashboard):
    at = _open(dashboard, "shap_explanations.py")
    assert not _errors(at), _errors(at)
    (note,) = [i.value for i in at.info if "How sure is this?" in i.value]
    assert "stayed the main reason in" in note and "not whether the model is right" in note
    assert any("in groups" in m.value for m in at.markdown)
    at = _open(at, "instructor_report.py")
    assert "Confidence   :" in at.code[0].value and "±" in at.code[0].value


def test_other_explanations_render_for_every_model(quality_dashboard, quality_run):
    at = _open(quality_dashboard, "other_explanations.py")
    for name in quality_run.models:
        at = at.sidebar.selectbox[0].set_value(name).run()
        assert not _errors(at), (name, _errors(at))
        assert any("of the time" in m.value for m in [*at.success, *at.warning])
        assert "Similar, succeeded" in at.dataframe[0].value.columns
        assert "P(mastery) about" in at.code[0].value
    captions = " ".join(c.value for c in at.caption)
    assert "truly raised" in captions and "Two kinds of SHAP value" in captions


def test_other_explanations_work_with_gaps(dashboard):
    at = _open(dashboard, "other_explanations.py")
    assert not _errors(at), _errors(at)
    assert len(at.dataframe) == 1
