"""
test_dashboard.py — Headless smoke test of the Streamlit dashboard.

Renders every tab against a fresh pipeline run, for each model and a few students,
and checks that the explanations shown come from the stored SHAP rows.
"""
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"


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


def _errors(at):
    return [e.value for e in at.exception]


def _shap_captions(at):
    return [c.value for c in at.caption if "SHAP" in c.value or "features," in c.value]


def test_dashboard_renders_without_errors(dashboard):
    assert not _errors(dashboard)
    model_box, student_box = dashboard.sidebar.selectbox[0], dashboard.sidebar.selectbox[1]
    assert model_box.label == "Select Model"
    assert student_box.label == "Student ID (test set)"
    assert all(str(o).startswith("S") for o in student_box.options)


def test_every_model_and_student_renders_with_stored_shap(dashboard, pipeline_run):
    at = dashboard
    students = list(at.sidebar.selectbox[1].options)
    for model in pipeline_run.models:
        for sid in (students[0], students[len(students) // 2], students[-1]):
            at.sidebar.selectbox[0].set_value(model)
            at.sidebar.selectbox[1].set_value(sid)
            at.run()
            assert not _errors(at), (model, sid, _errors(at))
            captions = _shap_captions(at)
            assert captions, "no SHAP caption rendered"
            assert all("live" not in c for c in captions), captions
            assert any("stored" in c for c in captions), captions
