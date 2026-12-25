"""test_demo.py — A public demonstration shows everything and keeps nothing."""

import dataclasses
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app as api
from xai_ed import screens
from xai_ed.config import TRUE_P_COLUMN
from xai_ed.oversight import OversightLog
from xai_ed.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

from fill import BY, fill  # noqa: E402

MODEL = "logreg"


@pytest.fixture(scope="module")
def demo(quality_run, tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    test = quality_run.settings.model_copy(update={"demo": True, "live_model": MODEL})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "SETTINGS", test)
        with TestClient(api.app) as client:
            desk = api.desk()
            mp.setattr(desk, "log", OversightLog(folder / "log.jsonl"))
            mp.setattr(desk, "audit_path", folder / "requests.jsonl")
            fill(desk)
            yield client, desk, folder


def test_a_visitor_can_look_but_not_leave_anything(demo):
    client, desk, folder = demo
    first = client.get("/", follow_redirects=False)
    assert (first.status_code, first.headers["location"]) == (307, "/app/")
    me = client.get("/v1/me").json()
    assert me["demo"] and me["simulated"] and not me["key_needed"]
    before = (folder / "log.jsonl").read_bytes()
    sid = screens.queue(desk, MODEL)[0]["student_id"]
    secret = "A visitor wrote this"
    refused = [
        client.post(f"/v1/students/{sid}/contest", json={"note": secret, "about": []}),
        client.post("/v1/decisions", json={"student_id": sid, "model": MODEL, "support": False}),
        client.post("/v1/batch/csv?model=logreg", content=secret),
        client.post("/v1/lti/session", json={"ticket": "x"}),
        client.post("/v1/no-such-place", json={}),
        client.request("DELETE", f"/v1/students/{sid}/page"),
    ]
    assert [r.status_code for r in refused] == [403] * len(refused)
    assert all("nothing is saved" in r.json()["detail"] for r in refused)
    # Trying a plan saves nothing, so it is allowed; an address that only looks like it is not
    plan = {"model": MODEL, "changes": {"study_time_min": 300}}
    assert client.post(f"/v1/students/{sid}/what-if", json=plan).status_code == 200
    assert client.post(f"/v1/students/{sid}/what-if/more", json=plan).status_code == 403
    assert (folder / "log.jsonl").read_bytes() == before
    assert not (folder / "requests.jsonl").exists()


def test_the_page_may_be_shown_inside_another_one_only_in_a_demo(demo, tmp_path):
    from fastapi import FastAPI

    from xai_ed.web import Metrics, install, serve_screens

    _, desk, _ = demo
    (tmp_path / "index.html").write_text("<p>hello</p>")
    for ready, rule in ((lambda: desk, "frame-ancestors *"), (lambda: None, "ancestors 'none'")):
        small = FastAPI()
        install(small, Metrics(), ready)
        serve_screens(small, tmp_path)
        said = TestClient(small).get("/app/").headers["Content-Security-Policy"]
        assert said.endswith(rule) and "default-src 'self'" in said


def test_the_invented_examples_show_each_state(demo):
    _, desk, _ = demo
    contests = desk.log.contests()
    assert sorted(c["answer"] is None for c in contests) == [False, True]
    decisions = desk.log.latest_decisions().values()
    assert {d["by"] for d in decisions} == {BY} and any(d["overrides"] for d in decisions)
    with pytest.raises(SystemExit, match="already"):
        fill(desk)


@pytest.mark.parametrize(
    "name", ["api_keys_file", "lti_file", "study_dir", "writer_url", "narrative_writer"]
)
def test_a_demo_is_nothing_else(name, tmp_path):
    more = {"writer_model": "m"} if name == "writer_url" else {}
    value = "https://example.org/v1" if name == "writer_url" else str(tmp_path / "x")
    with pytest.raises(ValidationError, match=f"unset {name}"):
        Settings(demo=True, **{name: value}, **more)


def test_a_demo_refuses_students_who_may_be_real(quality_run, monkeypatch):
    test = quality_run.settings.model_copy(update={"demo": True})
    real = api.XaiService(test)
    data = real.require_data()
    unknown = dataclasses.replace(data, test_df=data.test_df.drop(columns=TRUE_P_COLUMN))
    monkeypatch.setattr(real, "data", lambda: unknown)
    monkeypatch.setattr(api, "SETTINGS", test)
    monkeypatch.setattr(api, "XaiService", lambda cfg: real)
    with pytest.raises(RuntimeError, match="simulated students only"), TestClient(api.app):
        pass
