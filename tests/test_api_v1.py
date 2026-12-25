"""
test_api_v1.py — Keys and roles, students and staff, and what the operators need.
"""

import json
import time

import pytest
from fastapi.testclient import TestClient

import app as api
from tests.test_api import STRUGGLING, STUDENT
from xai_ed.access import KeyRing
from xai_ed.config import FEATURE_COLUMNS

ROLES = ("student", "advisor", "equity", "researcher", "admin")


@pytest.fixture(scope="module")
def world(quality_run, tmp_path_factory):
    """The API with a key file, a key per role, and its own folder for what people add."""
    ring = KeyRing(tmp_path_factory.mktemp("keys") / "keys.json")
    test = quality_run.settings.model_copy(
        update={"api_keys_file": ring.path, "rate_limit_per_minute": 0}
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "SETTINGS", test)
        with TestClient(api.app) as client:
            # In the queue of logreg, so flagged by it
            queue = api.desk().caseload("logreg")["student_id"]
            me, other = queue.iloc[5], queue.iloc[6]
            keys = {r: ring.add(r, r, me if r == "student" else None) for r in ROLES}
            headers = {r: {"Authorization": f"Bearer {k}"} for r, k in keys.items()}
            yield client, headers, me, other


CALLS = [
    ("GET", "/v1/models/metrics", None, {"advisor", "equity", "researcher"}),
    ("GET", "/models/metrics", None, {"advisor", "equity", "researcher"}),  # the older address
    ("GET", "/v1/equity", None, {"advisor", "equity", "researcher"}),
    ("GET", "/v1/advice-quality", None, {"advisor", "equity", "researcher"}),
    ("GET", "/v1/monitoring", None, {"advisor", "equity", "researcher"}),
    ("GET", "/v1/class/report.pdf?model=logreg", None, {"advisor", "equity", "researcher"}),
    ("POST", "/v1/predict", {"model": "logreg", "features": STUDENT}, {"advisor", "researcher"}),
    ("POST", "/predict", {"model": "logreg", "features": STUDENT}, {"advisor", "researcher"}),
    ("GET", "/v1/caseload?model=logreg", None, {"advisor"}),
    ("GET", "/v1/contests", None, {"advisor"}),
    ("GET", "/v1/oversight", None, {"equity"}),
    ("GET", "/metrics", None, {"researcher"}),
    ("GET", "/v1/students/{me}/narrative?model=logreg", None, {"student", "advisor"}),
    ("GET", "/v1/students/{me}/report.pdf?model=logreg", None, {"student", "advisor"}),
    ("GET", "/v1/students/{me}/contests", None, {"student", "advisor"}),
    ("GET", "/v1/students/{other}/narrative?model=logreg", None, {"advisor"}),
    ("GET", "/v1/students/{other}/contests", None, {"advisor"}),
    ("GET", "/v1/students/{me}/narrative?model=logreg&audience=advisor", None, {"advisor"}),
    ("GET", "/v1/students/{me}/advice?model=logreg", None, {"advisor"}),
]


@pytest.mark.parametrize("method,path,body,allowed", CALLS)
def test_each_role_may_do_what_it_should_and_no_more(world, method, path, body, allowed):
    client, headers, me, other = world
    path = path.format(me=me, other=other)
    for role in ROLES:
        status = client.request(method, path, json=body, headers=headers[role]).status_code
        assert status == (200 if role in allowed | {"admin"} else 403), (role, path)
    assert client.request(method, path, json=body).status_code == 401
    wrong = {"X-API-Key": "xai_wrong"}
    assert client.request(method, path, json=body, headers=wrong).status_code == 401


WITHOUT_A_KEY = {
    ("POST", "/v1/lti/session"): {"ticket": "made-up"},  # the ticket of a launch
    ("GET", "/v1/study"): None,  # the study is for people who have no key; it opens nothing else
    ("POST", "/v1/study/join"): {
        "agreed": True,
        "experience": "under_3",
        "work": "advisor",
        "institution": "college",
    },
    ("GET", "/v1/study/now"): None,  # a participant's own code
    ("POST", "/v1/study/answer"): {"step": "case/0/first", "support": True, "sure": 50},
    ("POST", "/v1/study/stop"): None,
}


def test_every_v1_address_needs_a_key(world):
    client, *_ = world
    endpoints = client.get("/").json()["endpoints"]
    assert "GET  /v1/queue" in endpoints and len(endpoints) > 30  # an empty list checks nothing
    for line in endpoints:
        method, path = line.split()
        path = path.replace("{", "").replace("}", "")
        if (method, path) not in WITHOUT_A_KEY:
            assert client.request(method, path, json={}).status_code == 401, line
    # Those that ask for another proof. Neither a study nor a platform is set up: nothing is there
    listed = {tuple(line.split()) for line in endpoints}
    for (method, path), body in WITHOUT_A_KEY.items():
        assert (method, path) in listed
        assert client.request(method, path, json=body).status_code == 404, path


def test_probes_are_open(world):
    client, *_ = world
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["status"] == "ready"


def test_a_student_contests_and_is_answered(world):
    client, headers, me, other = world
    url = f"/v1/students/{me}/contest"
    note = {"note": "I was in hospital", "about": ["attendance_rate"]}
    assert client.post(url, json={}, headers=headers["student"]).status_code == 422
    assert client.post(url, json={"about": ["shoe_size"]}, headers=headers["student"]).status_code == 422  # fmt: skip
    assert client.post(f"/v1/students/{other}/contest", json=note, headers=headers["student"]).status_code == 403  # fmt: skip
    made = client.post(url, json=note, headers=headers["student"])
    assert made.status_code == 201 and made.json()["by"] == "student"
    queue = client.get("/v1/caseload?model=logreg", headers=headers["advisor"]).json()
    assert queue[0]["student_id"] == me and queue[0]["contested"]
    reply = {"outcome": "record_corrected", "note": "Your absences are excused now."}
    done = client.post(f"/v1/contests/{made.json()['id']}/answer", json=reply, headers=headers["advisor"])  # fmt: skip
    assert done.status_code == 201
    mine = client.get(f"/v1/students/{me}/contests", headers=headers["student"]).json()
    assert mine[-1]["answer"]["note"] == reply["note"]


def test_an_advisor_overrules_with_a_reason(world):
    client, headers, _, other = world
    call = {"student_id": other, "model": "logreg", "support": False}
    refused = client.post("/v1/decisions", json=call, headers=headers["advisor"])
    assert refused.status_code == 422 and "needs a reason" in refused.json()["detail"]
    call |= {"reason": "talked_to_student", "note": "Back on track."}
    made = client.post("/v1/decisions", json=call, headers=headers["advisor"]).json()
    assert made["overrides"] and made["by"] == "advisor" and made["flagged"]
    queue = client.get("/v1/caseload?model=logreg", headers=headers["advisor"]).json()
    assert other not in {r["student_id"] for r in queue}
    summary = client.get("/v1/oversight", headers=headers["equity"]).json()
    assert summary["models"]["logreg"]["overruled"] >= 1 and summary["first_broken_line"] is None
    nobody = client.post("/v1/decisions", json={**call, "student_id": "no"}, headers=headers["advisor"])  # fmt: skip
    assert nobody.status_code == 404


def test_a_students_text_has_no_score(world):
    client, headers, me, _ = world
    for language in ("en", "es", "fr"):
        url = f"/v1/students/{me}/narrative?model=logreg&language={language}"
        body = client.get(url, headers=headers["student"]).json()
        assert body["source"] == "template" and len(body["sentences"]) >= 3
        assert "0." not in body["text"] and "stress" not in body["text"].lower()
    assert client.get(url + "x", headers=headers["student"]).status_code == 422


def test_class_lists(world):
    client, headers, *_ = world
    rows = [{"student_id": f"N{i}", "features": f} for i, f in enumerate((STUDENT, STRUGGLING))]
    body = client.post("/v1/batch", json={"model": "logreg", "students": rows}, headers=headers["advisor"]).json()  # fmt: skip
    one = client.post("/v1/predict", json={"model": "logreg", "features": STRUGGLING}, headers=headers["advisor"]).json()  # fmt: skip
    shared = {k: v for k, v in one.items() if k not in ("model", "features")}
    assert body["predictions"][1] == {**shared, "student_id": "N1"}
    head = ",".join(["student_id", *FEATURE_COLUMNS])
    lines = [",".join([r["student_id"], *(str(r["features"][f]) for f in FEATURE_COLUMNS)]) for r in rows]  # fmt: skip
    text = "\n".join([head, *lines, lines[0].replace("N0", "N9").replace("0.88", "88")])
    sent = client.post("/v1/batch/csv?model=logreg", content=text, headers=headers["advisor"])
    assert sent.json()["predictions"] == body["predictions"]
    assert sent.json()["problems"] == [
        {"line": 4, "column": "attendance_rate", "problem": "outside 0 to 1"}
    ]
    bad = client.post("/v1/batch/csv?model=logreg", content="a,b\n1,2", headers=headers["advisor"])
    assert bad.status_code == 422 and "Missing columns" in bad.json()["detail"]
    big = client.post("/v1/batch/csv?model=logreg", content=b"x" * 10_000_001, headers=headers["advisor"])  # fmt: skip
    assert big.status_code == 413


def test_lime_runs_as_a_job_only_its_owner_sees(world):
    client, headers, *_ = world
    call = {"model": "logreg", "features": STUDENT, "num_samples": 60}
    job = client.post("/v1/jobs/lime", json=call, headers=headers["advisor"])
    assert job.status_code == 202
    url = f"/v1/jobs/{job.json()['id']}"
    for _ in range(100):
        state = client.get(url, headers=headers["advisor"]).json()
        if state["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert state["status"] == "done" and len(state["result"]["top_features"]) == 5
    assert client.get(url, headers=headers["researcher"]).status_code == 404
    gap = {**call, "features": {**STUDENT, "avg_quiz_score": None}}
    failed = client.post("/v1/jobs/lime", json=gap, headers=headers["advisor"]).json()["id"]
    for _ in range(100):
        state = client.get(f"/v1/jobs/{failed}", headers=headers["advisor"]).json()
        if state["status"] == "failed":
            break
        time.sleep(0.05)
    assert "avg_quiz_score" in state["error"]


def test_every_request_is_traced_counted_and_audited(world):
    client, headers, me, _ = world
    url = f"/v1/students/{me}/narrative?model=logreg"
    given = client.get(url, headers={**headers["advisor"], "X-Request-ID": "abc-1"})
    assert given.headers["X-Request-ID"] == "abc-1" and given.headers["Cache-Control"] == "no-store"
    made_up = client.get(url, headers={**headers["advisor"], "X-Request-ID": "bad id\t{}"})
    assert len(made_up.headers["X-Request-ID"]) == 32
    lines = [json.loads(x) for x in api.desk().audit_path.read_text().splitlines()]
    entry = next(x for x in lines if x["request_id"] == "abc-1")
    assert (entry["caller"], entry["role"], entry["status"]) == ("advisor", "advisor", 200)
    assert me in entry["path"] and "xai_" not in json.dumps(lines)
    text = client.get("/metrics", headers=headers["admin"]).text
    assert 'route="/v1/students/{student_id}/narrative"' in text and me not in text
    assert "xai_ed_oversight_log_intact 1" in text


def test_too_many_requests_are_told_to_wait(world, monkeypatch):
    from xai_ed.access import RateLimiter

    client, headers, *_ = world
    monkeypatch.setattr(api, "LIMITER", RateLimiter(2))
    url = "/v1/monitoring"
    codes = [client.get(url, headers=headers["equity"]).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    slow = client.get(url, headers=headers["equity"])
    assert 0 < int(slow.headers["Retry-After"]) <= 61
    assert client.get(url, headers=headers["admin"]).status_code == 200  # another caller


def test_a_crash_is_reported_without_details(world, monkeypatch):
    client, headers, *_ = world
    monkeypatch.setattr(api.desk(), "checks", lambda model: 1 / 0)
    answer = client.get("/v1/monitoring", headers=headers["equity"])
    assert answer.status_code == 500 and "ZeroDivision" not in answer.text
    assert answer.headers["X-Request-ID"] in answer.json()["detail"]


def test_results_that_do_not_exist_say_how_to_get_them(world):
    client, headers, *_ = world
    answer = client.get("/v1/privacy", headers=headers["equity"])
    assert answer.status_code == 404 and "xai-ed privacy" in answer.json()["detail"]
    queue = client.get("/v1/caseload?model=logreg&order=reach", headers=headers["advisor"]).json()
    easiest = next(r for r in queue if r["next_step"] == "A plan")["student_id"]
    advice = client.get(f"/v1/students/{easiest}/advice?model=logreg", headers=headers["advisor"])
    assert advice.json()["holds"] and advice.json()["options"][0]["effort"] > 0
