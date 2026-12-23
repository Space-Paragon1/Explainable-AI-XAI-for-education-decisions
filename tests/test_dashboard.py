"""
test_dashboard.py — Headless smoke test of the multipage Streamlit dashboard.

Renders every page against a fresh pipeline run, for each model and a few students,
and checks that the explanations shown come from the stored SHAP rows.
"""

import shutil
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
    # Other tests decide about the same students, and an open objection keeps one in the queue
    for people in ("oversight", "audit"):
        shutil.rmtree(quality_run.settings.outputs_dir / people, ignore_errors=True)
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
    from ui.views import VIEWS

    assert len(PAGES) == 16
    assert {page for pages in VIEWS.values() for page in pages} == set(PAGES)
    for role, pages in VIEWS.items():
        at = _view(dashboard, role)
        for page in pages:
            at = _open(at, page)
            assert not _errors(at), (role, page, _errors(at))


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
    """The test run has missing records: every page about a student handles gaps."""
    from ui.views import VIEWS
    from xai_ed.service import XaiService

    X = XaiService(pipeline_run.settings).require_data().X_test
    gappy = [sid for sid in dashboard.sidebar.selectbox[1].options if X.loc[sid].isna().any()]
    assert gappy
    at = dashboard
    at.sidebar.selectbox[1].set_value(gappy[0])
    at.run()
    for role in ("advisor", "student", "researcher"):
        at = _view(at, role)
        for page in VIEWS[role]:
            at = _open(at, page)
            assert not _errors(at), (role, page, _errors(at))
            # The student opened in the caseload stays open on the next pages: choose again
            for box in at.selectbox:
                asked = [sid for sid in gappy if sid in box.options]
                if box.label.startswith("Student") and asked and box.value != asked[0]:
                    at = box.set_value(asked[0]).run()
                    assert not _errors(at), (role, page, _errors(at))
                    break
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


# ── Who sees what ─────────────────────────────────────────────────────────────


def _view(at, role):
    at.sidebar.radio(key="view_as").set_value(role)
    return at.run()


def _text(at):
    parts = [*at.markdown, *at.caption, *at.info, *at.warning, *at.success, *at.error]
    return " ".join(str(p.value) for p in parts if "<style>" not in str(p.value))


def test_a_student_reads_their_page_and_objects(quality_dashboard):
    at = _view(quality_dashboard, "student")
    assert not _errors(at) and at.title[0].value == "How your course is going"
    text = _text(at)
    for hidden in ("P(mastery)", "threshold", "risk", "Stress", "Device"):
        assert hidden not in text
    at.text_area[0].set_value("I have changed courses")
    at.button[0].click()
    at.run()
    assert "An advisor will look at it" in _text(at) and "Waiting for an answer" in _text(at)
    at.selectbox[0].set_value("fr")
    assert not _errors(at.run()) and "estimation" in _text(at)


def test_an_advisor_answers_and_decides(quality_dashboard):
    from ui.context import get_desk

    sid = str(get_desk().caseload("logreg")["student_id"][3])
    get_desk().log.contest(sid, "that was last year", ["attendance_rate"])
    at = _view(quality_dashboard, "advisor")
    assert not _errors(at) and at.title[0].value == "Caseload"
    queue = at.dataframe[0].value
    assert queue["Student"][0] == sid and queue["Note"][0] == "objected"
    answers = [b for b in at.button if b.label == "Answer"]
    at.text_area[-1].set_value("You are right, thank you.")
    answers[-1].click()
    at.run()
    assert get_desk().log.contests(sid)[-1]["answer"]["note"].startswith("You are right")

    before = len(get_desk().log.latest_decisions())
    student = next(s for s in at.selectbox if s.label == "Student").value  # stays the open one
    decide = next(b for b in at.button if b.label == "Record the decision")
    next(r for r in at.radio if "support" in r.label).set_value("No")
    decide.click()
    at.run()
    assert any("needs a reason" in e.value for e in at.error)
    next(r for r in at.radio if "support" in r.label).set_value("No")
    next(s for s in at.selectbox if s.label.startswith("Reason")).set_value("already_supported")
    next(b for b in at.button if b.label == "Record the decision").click()
    at.run()
    assert len(get_desk().log.latest_decisions()) == before + 1
    assert student not in set(at.dataframe[0].value["Student"])
    opened = next(s for s in at.selectbox if s.label == "Student").value
    at = _open(at, "student_overview.py")  # the student opened in the caseload stays open
    assert at.sidebar.selectbox[1].value == opened
    audit = get_desk().audit_path.read_text()
    assert '"dashboard:caseload"' in audit and student in audit


def test_nothing_to_advise_and_nothing_to_offer(quality_dashboard, monkeypatch):
    """A flagged student may have neither a plan nor a support: the pages say so."""
    from xai_ed.service import XaiService

    nothing = {"options": [], "holds": False, "support": [], "after_support": None}
    monkeypatch.setattr(XaiService, "student_advice", lambda self, model, sid: nothing)
    at = _view(quality_dashboard, "advisor")
    assert not _errors(at), _errors(at)
    assert any("Talk to the student" in i.value for i in at.info)
    for role, page in (("advisor", "counterfactual.py"), ("student", "my_page.py")):
        at = _open(_view(at, role), page)
        assert not _errors(at), (page, _errors(at))


def test_an_unusual_plan_is_marked(quality_dashboard, monkeypatch):
    from xai_ed.service import XaiService

    change = {"attendance_rate": {"from": 0.5, "to": 0.9}}
    usual, rare = (
        {"changes": change, "effort": 20.0 + p, "plausible": bool(p)} for p in (1, 0)
    )  # fmt: skip
    plans = {"options": [usual, rare], "holds": True, "support": [], "after_support": None}
    monkeypatch.setattr(XaiService, "student_advice", lambda self, model, sid: plans)
    at = _view(quality_dashboard, "advisor")
    assert not _errors(at) and _text(at).count("few students look like this") == 1
    at = _open(at, "counterfactual.py")
    assert not _errors(at), _errors(at)
    table = next(d.value for d in at.dataframe if "What changes" in d.value.columns)
    assert ["few students" in w for w in table["What changes"]] == [False, True]


def test_an_equity_officer_sees_groups_not_students(quality_dashboard):
    at = _view(quality_dashboard, "equity")
    assert not _errors(at) and at.title[0].value == "Equity Monitor"
    text = _text(at)
    assert "missed support" in text.lower() and "simulated courses" in text
    assert "S0" not in text
    assert [box.label for box in at.sidebar.selectbox] == ["Select Model"]


def test_the_least_effort_plans_are_shown(quality_dashboard):
    from ui.context import get_service

    plans = get_service().all_advice("logreg")
    sid = next(s for s, a in plans.items() if a["options"] and a["holds"])
    at = _open(quality_dashboard, "counterfactual.py")
    at.sidebar.selectbox[1].set_value(sid)
    at.run()
    assert not _errors(at) and "agree with each of these plans" in _text(at)


def test_with_a_key_file_nobody_gets_in_without_one(quality_run, monkeypatch, tmp_path):
    from xai_ed.access import KeyRing

    monkeypatch.setenv("XAI_ED_DATA_DIR", str(quality_run.settings.data_dir))
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(quality_run.settings.outputs_dir))
    monkeypatch.setenv("XAI_ED_API_KEYS_FILE", str(tmp_path / "keys.json"))
    st.cache_resource.clear()
    ring = KeyRing(tmp_path / "keys.json")
    from xai_ed.data_loader import load_split_frames

    test = load_split_frames(quality_run.settings.dataset_path, quality_run.settings.splits_path)[1]
    me = str(test["student_id"].iloc[0]) if "student_id" in test else str(test.index[0])
    key = ring.add("sam", "student", me)
    at = AppTest.from_file(str(DASHBOARD), default_timeout=300).run()
    assert not _errors(at) and at.title[0].value == "🎓 XAI-ED" and not at.sidebar.selectbox
    at.text_input[0].set_value("xai_guess")
    at.button[0].click()
    at.run()
    assert "not valid" in at.error[0].value and not at.sidebar.selectbox
    at.text_input[0].set_value(key)
    at.button[0].click()
    at.run()
    assert at.title[0].value == "How your course is going"
    assert not at.sidebar.selectbox  # neither another student nor another model
    assert me in (quality_run.settings.outputs_dir / "audit" / "requests.jsonl").read_text()
    ring.revoke("sam")
    at.run()
    assert at.title[0].value == "🎓 XAI-ED"
    st.cache_resource.clear()
