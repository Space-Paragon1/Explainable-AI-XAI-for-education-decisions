"""
test_screens.py — What the web app shows: who sees what, and that its numbers add up.
"""

import dataclasses
import json
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app as api
from xai_ed import screens
from xai_ed.access import KeyRing
from xai_ed.config import PROJECT_ROOT, STRUCTURAL_FEATURES
from xai_ed.narrative import T
from xai_ed.oversight import OversightLog
from xai_ed.service import XaiService
from xai_ed.web import serve_screens

MODEL = "logreg"
CAPACITY = 4


@pytest.fixture(scope="module")
def school(quality_run, tmp_path_factory):
    """The API with a key per role. What people add goes to a folder of its own."""
    folder = tmp_path_factory.mktemp("school")
    ring = KeyRing(folder / "keys.json")
    test = quality_run.settings.model_copy(
        update={
            "api_keys_file": ring.path,
            "rate_limit_per_minute": 0,
            "live_model": MODEL,
            "advisor_capacity": CAPACITY,
        }
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "SETTINGS", test)
        with TestClient(api.app) as client:
            mp.setattr(api.desk(), "log", OversightLog(folder / "log.jsonl"))
            mp.setattr(api.desk(), "audit_path", folder / "requests.jsonl")
            queue = screens.queue(api.desk(), MODEL)
            plans = api.svc().all_advice(MODEL)
            me = next(r["student_id"] for r in queue if plans[r["student_id"]]["options"])
            keys = {
                role: ring.add(role, role, me if role == "student" else None)
                for role in ("student", "advisor", "equity", "researcher", "admin")
            }

            def ask(role, path, body=None):
                headers = {"Authorization": f"Bearer {keys[role]}"} if role else {}
                return client.request("POST" if body else "GET", path, json=body, headers=headers)

            yield ask, me


STAFF = {"advisor", "equity", "researcher"}
CHANGE = {"model": MODEL, "changes": {"study_time_min": 300}}
CALLS = [
    ("/v1/me", None, {"student", *STAFF}),
    ("/v1/queue?model=logreg", None, {"advisor"}),
    ("/v1/flagged?model=logreg", None, {"researcher"}),
    ("/v1/students/{me}?model=logreg", None, {"advisor", "researcher"}),
    ("/v1/students/{me}/what-if", CHANGE, {"advisor", "researcher"}),
    ("/v1/students/{me}/page", None, {"student", "advisor"}),
    ("/v1/decisions/groups?model=logreg", None, {"equity"}),
    ("/v1/advice/effort?model=logreg", None, STAFF),
    ("/v1/models/logreg/curves", None, STAFF),
]


@pytest.mark.parametrize("path,body,allowed", CALLS)
def test_each_role_sees_its_own_screens(school, path, body, allowed):
    ask, me = school
    for role in ("student", *STAFF, "admin"):
        status = ask(role, path.format(me=me), body).status_code
        assert status == (200 if role in allowed | {"admin"} else 403), role
    assert ask(None, path.format(me=me), body).status_code == 401


# ── The student ───────────────────────────────────────────────────────────────


def _keys(value):
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    return {k for v in value for k in _keys(v)} if isinstance(value, list) else set()


@pytest.mark.parametrize("language", ["en", "es", "fr"])
def test_a_students_page_has_no_score_to_show(school, language):
    ask, me = school
    page = ask("student", f"/v1/students/{me}/page?language={language}").json()
    assert not {k for k in _keys(page) if any(w in k for w in ("prob", "risk", "flag", "tier"))}
    told = {r["feature"] for r in page["record"]} | {p.get("feature") for p in page["parts"]}
    assert not told & set(STRUCTURAL_FEATURES)
    kinds = [p["kind"] for p in page["parts"]]
    assert kinds[0] == "open" and kinds[-1] == "close" and kinds.count("close") == 1
    assert "stress" not in json.dumps(page).lower()


def test_the_steps_on_the_page_are_those_of_the_plan(school):
    ask, me = school
    options = ask("advisor", f"/v1/students/{me}?model={MODEL}").json()["advice"]["options"]
    page = ask("student", f"/v1/students/{me}/page").json()
    steps = {p["feature"]: (p["from"], p["to"]) for p in page["parts"] if p["kind"] == "step"}
    assert steps == {f: (c["from"], c["to"]) for f, c in options[0]["changes"].items()}
    minutes = next((p["text"] for p in page["parts"] if p.get("feature") == "study_time_min"), None)
    assert minutes is None or minutes.count("minutes") == 1  # the unit is said once


def test_a_page_never_leaves_out_that_it_can_be_wrong(school, monkeypatch):
    ask, me = school
    real = api.desk().narrative

    def shortened(*args):
        text = real(*args)
        return type(text)(text.sentences[:-1], "writer", about=text.about[:-1])

    monkeypatch.setattr(api.desk(), "narrative", shortened)
    parts = ask("student", f"/v1/students/{me}/page").json()["parts"]
    assert parts[-1] == {"kind": "close", "text": T["en"]["close"]}
    assert "tutoring" not in parts[-1]["text"]


def test_a_student_is_told_little_about_the_system(school):
    ask, me = school
    mine = ask("student", "/v1/me").json()
    assert mine["role"] == "student" and mine["student_id"] == me and mine["key_needed"]
    assert "models" not in mine and "capacity" not in mine
    staff = ask("advisor", "/v1/me").json()
    assert staff["capacity"] == CAPACITY and staff["simulated"] is True
    assert {"name": MODEL, "label": "Logistic Regression", "glass_box": True} in staff["models"]


def test_simulated_students_are_always_called_that(quality_run, monkeypatch):
    service = XaiService(quality_run.settings)
    assert not service.metrics().get("truth")  # known without the evaluation stage
    assert screens.is_simulated(service)
    data = service.require_data()
    real = data.test_df.drop(columns="true_p_mastery")
    monkeypatch.setattr(service, "_data", dataclasses.replace(data, test_df=real))
    assert not screens.is_simulated(service)


# ── The advisor ───────────────────────────────────────────────────────────────


def test_the_days_list_holds_still_while_an_advisor_works(school):
    ask, _ = school
    today = [
        r["student_id"] for r in ask("advisor", f"/v1/queue?model={MODEL}").json() if r["today"]
    ]
    assert len(today) == CAPACITY
    done = {"student_id": today[1], "model": MODEL, "support": True}
    assert ask("advisor", "/v1/decisions", done).status_code == 201
    rows = ask("advisor", f"/v1/queue?model={MODEL}").json()
    assert [r["student_id"] for r in rows if r["today"]] == today
    decision = next(r["decision"] for r in rows if r["student_id"] == today[1])
    assert decision["support"] and decision["by"] == "advisor"
    assert not {"hash", "previous"} & set(decision)
    # The older list drops whoever has a decision
    left = {r["student_id"] for r in ask("advisor", f"/v1/caseload?model={MODEL}").json()}
    assert left == {r["student_id"] for r in rows if r["decision"] is None}


def test_an_objection_comes_first_and_can_be_answered_with_a_talk(school):
    ask, me = school
    ask("student", f"/v1/students/{me}/contest", {"note": "I study offline."})
    first = ask("advisor", f"/v1/queue?model={MODEL}&order=reach").json()[0]
    assert first["student_id"] == me and first["contested"] and first["today"]
    waiting = ask("advisor", "/v1/contests").json()[-1]
    reply = {"outcome": "talk", "note": "Come and see me on Tuesday."}
    assert ask("advisor", f"/v1/contests/{waiting['id']}/answer", reply).status_code == 201
    mine = ask("student", f"/v1/students/{me}/page").json()["contests"]
    assert mine[0]["note"] == "I study offline." and mine[0]["answer"]["outcome"] == "talk"
    assert not {"hash", "previous"} & _keys(mine)


def test_a_researcher_does_not_see_what_people_said(school):
    ask, me = school
    advisor = ask("advisor", f"/v1/students/{me}?model={MODEL}").json()
    researcher = ask("researcher", f"/v1/students/{me}?model={MODEL}").json()
    assert advisor["contests"] and "decisions" in advisor
    assert researcher == {k: v for k, v in advisor.items() if k not in ("contests", "decisions")}
    flagged = ask("researcher", f"/v1/flagged?model={MODEL}").json()
    assert not {"decision", "contested", "today"} & _keys(flagged)
    assert all(r["below_by"] > 0 and len(r["groups"]) == 2 for r in flagged)


def test_reasons_add_up_to_the_estimate(school):
    ask, me = school
    student = ask("advisor", f"/v1/students/{me}?model={MODEL}").json()
    effects = [abs(r["effect"]) for r in student["reasons"]]
    assert effects == sorted(effects, reverse=True) and len(effects) == len(student["record"])
    assert student["prediction"]["flagged_at_risk"]
    assert [w["week"] for w in student["weeks"]] == list(range(1, len(student["weeks"]) + 1))


def test_what_if_agrees_with_the_estimate_and_with_the_plan(school):
    ask, me = school
    url = f"/v1/students/{me}/what-if"
    student = ask("advisor", f"/v1/students/{me}?model={MODEL}").json()
    now = ask("advisor", url, {"model": MODEL, "changes": {}, "with_support": False}).json()
    assert not now["enough"]
    assert now["at_risk_probability"] == student["prediction"]["at_risk_probability"]
    plan = student["advice"]["options"][0]["changes"]
    done = {"model": MODEL, "changes": {f: c["to"] for f, c in plan.items()}, "with_support": False}
    assert ask("advisor", url, done).json()["enough"]
    helped = ask("advisor", url, {"model": MODEL, "changes": {}}).json()
    assert helped["at_risk_probability"] <= now["at_risk_probability"]
    with_support = {r["feature"]: r["with_support"] for r in student["record"]}
    assert helped["record"] == with_support


@pytest.mark.parametrize("changes", [{"stress_index": 0.1}, {"attendance_rate": 1.4}, {"shoe": 1}])
def test_what_if_refuses_what_a_student_cannot_do(school, changes):
    ask, me = school
    body = {"model": MODEL, "changes": changes}
    assert ask("advisor", f"/v1/students/{me}/what-if", body).status_code == 422


# ── Groups and models ─────────────────────────────────────────────────────────


def test_a_few_decisions_are_not_shown_by_group(school, monkeypatch):
    ask, _ = school
    url = f"/v1/decisions/groups?model={MODEL}"
    few = ask("equity", url).json()
    assert few["decided"] < screens.MIN_DECISIONS
    assert all(r["decided"] is None and r["said_no"] is None for r in few["groups"])
    students = [r["student_id"] for r in ask("advisor", f"/v1/queue?model={MODEL}").json()]
    for i, sid in enumerate(students):
        no = {"support": False, "reason": "already_supported"} if i % 4 == 0 else {"support": True}
        body = {"student_id": sid, "model": MODEL, **no}
        assert ask("advisor", "/v1/decisions", body).status_code == 201
    many = ask("equity", url).json()
    assert many["decided"] == len(students)  # a second decision replaces the first
    assert many["said_no"] == many["reasons"]["already_supported"] == -(-len(students) // 4)
    for axis in screens.AXES:
        shown = [r for r in many["groups"] if r["axis"] == axis and r["decided"] is not None]
        assert shown and all(0 <= r["said_no"] <= 1 for r in shown)
    assert not set(students) & {str(v) for v in _values(many)}


def _values(value):
    if isinstance(value, dict | list):
        inside = value.values() if isinstance(value, dict) else value
        return [x for v in inside for x in _values(v)]
    return [value]


def test_the_effort_asked_of_each_group(school):
    ask, _ = school
    rows = ask("equity", f"/v1/advice/effort?model={MODEL}").json()
    flagged = len(ask("researcher", f"/v1/flagged?model={MODEL}").json())
    for axis in screens.AXES:
        own = [r for r in rows if r["axis"] == axis]
        assert sum(r["flagged"] for r in own) == flagged
        for r in own:
            assert r["with_plan"] + r["no_plan"] <= r["flagged"]
            assert (r["effort"] is None) == (r["with_plan"] < screens.MIN_DECISIONS)
            assert r["effort"] is None or r["effort_left"] <= r["effort"]


def test_the_curves_agree_with_the_threshold_in_use(school):
    ask, _ = school
    curves = ask("researcher", f"/v1/models/{MODEL}/curves").json()
    threshold = curves["in_use"]["threshold"]
    below = [s for s in curves["sweep"] if s["threshold"] <= threshold][-1]
    above = next(s for s in curves["sweep"] if s["threshold"] >= threshold)
    for harm, order in (("missed_support", -1), ("needless_flag", 1)):
        values = [order * s[harm] for s in curves["sweep"]]
        assert values == sorted(values)
        ends = sorted((below[harm], above[harm]))
        assert ends[0] <= curves["in_use"][harm] <= ends[1]
    assert curves["roc"][0] == {"needless": 0, "caught": 0}
    assert curves["roc"][-1] == {"needless": 1, "caught": 1}
    said = [b["said"] for b in curves["calibration"]]
    assert said == sorted(said) and len(said) == 10
    assert ask("researcher", "/v1/models/magic/curves").status_code == 404


# ── Serving the web app ───────────────────────────────────────────────────────


@pytest.fixture
def built(tmp_path):
    """A web app as ``npm run build`` leaves it, next to a file that is nobody's business."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>XAI-ED</title>")
    (dist / "assets" / "index-abc123.js").write_text("export {}")
    (tmp_path / "secret.txt").write_text("secret")
    return dist


def test_the_web_app_is_served_without_a_key_and_loads_nothing_from_elsewhere(
    school, built, monkeypatch
):
    monkeypatch.setattr(api.app.router, "routes", list(api.app.router.routes))
    # This checkout may have a build of its own
    api.app.router.routes[:] = [
        r for r in api.app.router.routes if getattr(r, "name", "") != "screens"
    ]
    assert serve_screens(api.app, built)
    client = TestClient(api.app)
    page = client.get("/app/")
    assert page.status_code == 200 and "<title>XAI-ED" in page.text
    policy = page.headers["Content-Security-Policy"]
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
    assert "unsafe" not in policy and "http" not in policy
    assert page.headers["Cache-Control"] == "no-store"
    script = client.get("/app/assets/index-abc123.js")
    assert "immutable" in script.headers["Cache-Control"]
    for path in ("/app/../secret.txt", "/app/%2e%2e/secret.txt", "/app/assets/none.js"):
        missing = client.get(path)
        assert missing.status_code == 404 and "secret" not in missing.text
        assert missing.headers.get("Cache-Control") == "no-store"


def test_the_api_runs_without_a_built_web_app(tmp_path):
    empty = FastAPI()
    before = len(empty.routes)
    assert not serve_screens(empty, tmp_path)
    assert len(empty.routes) == before


def test_the_front_end_knows_every_reason_and_outcome():
    """Its lists are written by hand; a new one in Python must not be missed there."""
    from xai_ed.oversight import OUTCOMES, REASONS

    source = PROJECT_ROOT / "web" / "src"
    words = (source / "words.ts").read_text(encoding="utf-8")
    assert all(f'"{r}"' in words for r in REASONS)
    objections = (source / "advisor" / "Objections.tsx").read_text(encoding="utf-8")
    assert all(f'"{o}"' in objections for o in OUTCOMES)


# ── Two people at once ────────────────────────────────────────────────────────


def test_two_first_requests_both_get_the_data(quality_run, monkeypatch):
    """The second used to be told that there was no dataset while the first was reading it."""
    from xai_ed import service as module

    reads, real = [], module.load_split_frames

    def slow(*args):
        reads.append(1)
        time.sleep(0.2)
        return real(*args)

    monkeypatch.setattr(module, "load_split_frames", slow)
    service, got = XaiService(quality_run.settings), []
    threads = [threading.Thread(target=lambda: got.append(service.data())) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == 4 and all(d is not None for d in got) and len(reads) == 1
