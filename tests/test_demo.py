"""test_demo.py — A public demonstration shows everything and keeps nothing."""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app as api
from xai_ed import cli, screens
from xai_ed.config import TRUE_P_COLUMN
from xai_ed.oversight import OversightLog
from xai_ed.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

from fill import BY, fill  # noqa: E402
from port import main as ask_port  # noqa: E402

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


@pytest.mark.parametrize(
    ("me", "code", "said"),
    [
        ({"demo": True}, 3, "already running: open http://localhost:"),
        ({"demo": False}, 1, "Another program uses port"),
        (["not", "ours"], 1, "Another program uses port"),
        (None, 1, "Another program uses port"),
    ],
)
def test_make_demo_says_who_has_the_port(me, code, said, capsys):
    class Answer(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/v1/me" and me is not None else 404)
            self.end_headers()
            self.wfile.write(json.dumps(me).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Answer) as server:
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            assert ask_port(port) == code
        finally:
            server.shutdown()
            thread.join()
    out, err = capsys.readouterr()
    assert said in (err if code == 1 else out) and str(port) in out + err
    assert ask_port(port) == 0  # free again
    assert capsys.readouterr() == ("", "")


# Stands in for `python -m xai_ed.cli`: notes each stage and writes its result at once
STAGES = """
import json, os, sys
from pathlib import Path

out, stage = Path(os.environ["XAI_ED_OUTPUTS_DIR"]), sys.argv[1]
on = os.environ["LONG_STAGES"] == "on"
if stage == "config":
    both = {"run_benchmarks": on, "run_nested": on} if "--exclude" in sys.argv else {}
    sys.exit(print(json.dumps(both, indent=2)))
with (out / "calls").open("a") as calls:
    calls.write(stage + "\\n")
names = {"evaluate": "metrics", "nested": "nested_cv", "benchmark": "benchmarks"}
names |= {s: f"explanation_{s}" for s in ("quality", "checks", "confidence", "methods")}
result = out / "metrics" / f"{names.get(stage, stage)}.json"
if stage == "report":
    result = out / "report.md"
result.parent.mkdir(exist_ok=True)
if on or stage not in ("nested", "benchmark"):
    result.write_text("{}")
else:
    result.unlink(missing_ok=True)
"""


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_make_repeats_nothing_when_a_stage_is_switched_off(tmp_path):
    # A copy of the code from long ago, so that only the results and the settings can be new
    shutil.copy(ROOT / "Makefile", tmp_path)
    shutil.copytree(ROOT / "src" / "xai_ed", tmp_path / "src" / "xai_ed")
    for path in (tmp_path / "src").rglob("*"):
        os.utime(path, (0, 0))
    (tmp_path / "stages.py").write_text(STAGES)
    out = tmp_path / "out"
    (out / ".stamps").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")}

    def run(long_stages):
        """What `make all` ran, an hour after whatever ran before."""
        for path in out.rglob("*"):
            then = path.stat().st_mtime - 3600
            os.utime(path, (then, then))
        (out / "calls").write_text("")
        subprocess.run(
            ["make", "all", f"XAI={sys.executable} stages.py", "DATA_DIR=data", "OUTPUTS_DIR=out"],
            cwd=tmp_path,
            env=env | {"LONG_STAGES": long_stages},
            check=True,
            capture_output=True,
        )
        return (out / "calls").read_text().split()

    first = run("off")
    assert {"nested", "benchmark", "quality", "checks", "report"} <= set(first)
    assert len(first) == len(set(first))
    assert run("off") == []

    long_results = [out / "metrics" / name for name in ("nested_cv.json", "benchmarks.json")]
    for state in ("on", "off"):  # a change of the settings still reaches them, both ways
        assert set(run(state)) == set(first) - {"data"}
        assert [path.exists() for path in long_results] == [state == "on"] * 2
        assert run(state) == []


def test_the_makefile_reads_the_switches_as_they_are_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XAI_ED_RUN_NESTED", "false")
    monkeypatch.setenv("XAI_ED_RUN_BENCHMARKS", "false")
    assert cli.main(["config", "--outputs-dir", str(tmp_path)]) == 0
    written = capsys.readouterr().out
    for setting in ("run_nested", "run_benchmarks"):
        assert f'"{setting}": false' in written
        assert f"$(call mark-off,{setting}," in (ROOT / "Makefile").read_text()
