"""
test_lti.py — Opening the app from a course: only what the platform vouches for gets in, and
only as far as it should. ``scripts/lti_platform.py`` plays the platform, over real HTTP.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lti_platform as fake

import app as api
from xai_ed import cli
from xai_ed.access import Caller, KeyRing, Sessions
from xai_ed.lti import CLAIM, LEARNER, LaunchError, Registration, Tool, _bytes, fetch_keys

HERE = "https://xai-ed.test"
LEARNS, TEACHES = LEARNER[0], fake.INSTRUCTOR


@pytest.fixture(scope="module")
def platform():
    own = fake.Platform(HERE).start()
    yield own
    own.stop()


@pytest.fixture()
def tool(platform):
    registration = Registration.model_validate(platform.registration(T1="advisor", R1="researcher"))
    return Tool(registration, {"S1", "S2"}.__contains__)


def begin(tool, platform, **more):
    """Sign in at the platform; what it is asked, and the state to bring back."""
    given = {"iss": platform.issuer, "login_hint": "x", "client_id": fake.CLIENT}
    address, state = tool.login(given | more)
    asked = {k: v[0] for k, v in parse_qs(urlsplit(address).query).items()}
    assert asked["state"] == state
    return asked, state


def arrive(tool, platform, person="S1", role=LEARNS, change=None, key=None, **header):
    """A whole launch. ``change`` alters what the platform says before it signs."""
    asked, state = begin(tool, platform)
    said = fake.claims(platform.issuer, person, role, asked["nonce"], HERE)
    for name, value in (change or {}).items():
        said = {k: v for k, v in said.items() if k != name} | (
            {} if value is ... else {name: value}
        )
    return tool.launch({"state": state, "id_token": fake.sign(said, key, **header)}, state)


def refused(problem, *args, **kwargs):
    with pytest.raises(LaunchError) as e:
        arrive(*args, **kwargs)
    assert e.value.problem == problem, e.value
    return str(e.value)


# ── Who gets in ───────────────────────────────────────────────────────────────


def test_a_student_gets_their_own_page_and_a_listed_advisor_their_role(tool, platform):
    assert arrive(tool, platform) == Caller("trial/S1", "student", "S1")
    assert arrive(tool, platform, "T1", TEACHES) == Caller("trial/T1", "advisor")
    # The list decides, not what the platform calls them in this course
    assert arrive(tool, platform, "R1", LEARNS) == Caller("trial/R1", "researcher")


def test_teaching_somewhere_opens_nothing(tool, platform):
    assert "not listed" in refused("unknown_person", tool, platform, "T2", TEACHES)
    # Not even their own number's page, if they happen to have a student's
    refused("unknown_person", tool, platform, "S1", TEACHES)
    refused("unknown_person", tool, platform, "S99", LEARNS)


@pytest.mark.parametrize(
    "lis", [..., {}, None, {"person_sourcedid": ""}, {"person_sourcedid": "$Person.sourcedId"}]
)
def test_somebody_without_a_number_stays_out(tool, platform, lis):
    refused("unknown_person", tool, platform, change={CLAIM + "lis": lis})
    refused("unknown_person", tool, platform, change={"sub": ...})


def test_a_parameter_of_the_link_counts_only_when_the_file_says_so(tool, platform):
    """A teacher could write another student's number into a link of theirs."""
    change = {CLAIM + "custom": {"student_id": "S2"}}
    assert arrive(tool, platform, change=change).student_id == "S1"
    own = platform.registration()
    own["platforms"][0]["number_from"] = "custom"
    trusting = Tool(Registration.model_validate(own), {"S1", "S2"}.__contains__)
    assert arrive(trusting, platform, change=change).student_id == "S2"


def test_nobody_becomes_staff_by_a_parameter(platform):
    """Whoever can edit the link could otherwise open every student's page."""
    own = platform.registration(T1="advisor", account9="equity")
    own["platforms"][0]["number_from"] = "custom"
    trusting = Tool(Registration.model_validate(own), {"S1"}.__contains__)
    claimed = {CLAIM + "custom": {"student_id": "T1"}, "sub": "account7"}
    said = refused("unknown_person", trusting, platform, role=TEACHES, change=claimed)
    assert "'account7' is not listed" in said  # what to enter in the file, if it is right
    refused("unknown_person", trusting, platform, role=LEARNS, change=claimed)
    listed = {"sub": "account9", CLAIM + "custom": ...}
    assert arrive(trusting, platform, role=TEACHES, change=listed).role == "equity"


def test_a_withdrawn_key_is_not_trusted_for_long(tool, platform, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("xai_ed.lti.time.monotonic", lambda: now[0])
    arrive(tool, platform)
    monkeypatch.setattr("xai_ed.lti.fetch_keys", lambda platform: {})  # it has been withdrawn
    now[0] += 3599
    arrive(tool, platform)
    now[0] += 2
    assert "has no key" in refused("refused", tool, platform)


# ── What the platform says must hold ──────────────────────────────────────────


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"iss": "https://evil.test"}, "refused"),
        ({"aud": "another-tool"}, "refused"),
        ({"aud": ...}, "refused"),
        ({"aud": [fake.CLIENT, "another-tool"]}, "refused"),
        ({"azp": "another-tool"}, "refused"),
        ({"exp": time.time() - 3600}, "expired"),
        ({"exp": ...}, "refused"),
        ({"exp": True}, "refused"),
        ({"iat": time.time() + 3600}, "setup"),
        ({"nonce": "guessed"}, "refused"),
        ({"nonce": ...}, "refused"),
        ({CLAIM + "version": "1.1"}, "refused"),
        ({CLAIM + "message_type": "LtiDeepLinkingRequest"}, "refused"),
        ({CLAIM + "deployment_id": "2"}, "setup"),
        ({CLAIM + "resource_link": {}}, "refused"),
        ({CLAIM + "target_link_uri": ...}, "refused"),
        ({CLAIM + "roles": ...}, "refused"),
        ({CLAIM + "roles": []}, "unknown_person"),
    ],
)
def test_a_statement_that_is_not_for_this_launch(tool, platform, change, problem):
    refused(problem, tool, platform, change=change)


def test_several_audiences_are_fine_when_this_tool_is_named(tool, platform):
    change = {"aud": [fake.CLIENT, "another-tool"], "azp": fake.CLIENT}
    assert arrive(tool, platform, change=change).student_id == "S1"


def test_only_the_platforms_signature_counts(tool, platform):
    assert "signature" in refused("refused", tool, platform, key=fake.new_key(seed=1))
    for alg in ("none", "HS256", "RS512", None):
        assert "another way" in refused("refused", tool, platform, alg=alg)
    assert "another way" in refused("refused", tool, platform, crit=["exp"])
    assert "no key" in refused("refused", tool, platform, kid="unknown")
    assert "name its key" in refused("refused", tool, platform, kid=None)


def test_a_signed_statement_cannot_be_altered(tool, platform):
    asked, state = begin(tool, platform)
    said = fake.claims(platform.issuer, "S1", LEARNS, asked["nonce"], HERE)
    head, _, signature = fake.sign(said).split(".")
    other = fake.b64(json.dumps(said | {CLAIM + "lis": {"person_sourcedid": "S2"}}).encode())
    altered = [f"{head}.{other}.{signature}", f"{head}.{other}.", f"{head}.{other}", "", "a.b.c"]
    altered += [f"{head}.{other}.{fake.b64(b'0' * 256)}", f"{head}.{other}.{signature}A!"]
    for token in altered:
        with pytest.raises(LaunchError) as e:
            tool.launch({"state": state, "id_token": token}, state)
        assert e.value.problem == "refused"
    assert tool.launch({"state": state, "id_token": fake.sign(said)}, state)


def test_a_signature_is_compared_as_a_whole(tool, platform):
    """Blocks a lax reader would accept: short padding with something after the hash."""
    n, d = fake.new_key()
    key = fetch_keys(tool.registration.platforms[0])[fake.KID]
    import hashlib

    from xai_ed.lti import SHA256, _signed_by

    message, size = b"head.claims", 256
    end = SHA256 + hashlib.sha256(message).digest()

    def block(raw):
        return pow(int.from_bytes(raw), d, n).to_bytes(size)

    whole = b"\x00\x01" + b"\xff" * (size - len(end) - 3) + b"\x00" + end
    assert _signed_by(key, message, block(whole))
    short = b"\x00\x01" + b"\xff" * 8 + b"\x00" + end
    assert not _signed_by(key, message, block(short + bytes(size - len(short))))
    assert not _signed_by(key, message, block(whole.replace(b"\x00\x01", b"\x00\x02", 1)))
    assert not _signed_by(key, message, block(whole)[1:])
    assert not _signed_by(key, b"head.claimz", block(whole))
    assert not _signed_by(key | {"n": fake.number(n >> 1024)}, message, block(whole))
    assert not _signed_by(key | {"e": fake.number(1)}, message, whole)  # its own signature


# ── The way there and back ────────────────────────────────────────────────────


def test_the_platform_is_asked_as_the_standard_says(tool, platform):
    asked, _ = begin(tool, platform, lti_message_hint="link 1&more")
    assert {k: v for k, v in asked.items() if k not in ("state", "nonce")} == {
        "scope": "openid",
        "response_type": "id_token",
        "response_mode": "form_post",
        "prompt": "none",
        "client_id": fake.CLIENT,
        "redirect_uri": f"{HERE}/lti/launch",
        "login_hint": "x",
        "lti_message_hint": "link 1&more",
    }
    for wrong in ({"iss": "https://evil.test"}, {"client_id": "other"}, {"login_hint": ""}):
        with pytest.raises(LaunchError):
            begin(tool, platform, **wrong)


def test_a_statement_works_once_in_the_browser_that_asked(tool, platform):
    asked, state = begin(tool, platform)
    said = fake.claims(platform.issuer, "S1", LEARNS, asked["nonce"], HERE)
    given = {"state": state, "id_token": fake.sign(said)}
    _, other = begin(tool, platform)
    index, until, nonce, seal = state.split(".")
    longer = f"{index}.{int(until) + 999}.{nonce}.{seal}"
    for state_, cookie in ((state, None), (state, other), (other[:-1], other[:-1]), ("", "")):
        with pytest.raises(LaunchError):
            tool.launch(given | {"state": state_}, cookie)
    with pytest.raises(LaunchError, match="not one of ours"):
        tool.launch(given | {"state": longer}, longer)
    assert tool.launch(given, state)
    with pytest.raises(LaunchError, match="used before"):
        tool.launch(given, state)


def test_signing_in_may_not_take_forever(tool, platform, monkeypatch):
    asked, state = begin(tool, platform)
    said = fake.claims(platform.issuer, "S1", LEARNS, asked["nonce"], HERE)
    now = time.time()
    monkeypatch.setattr("xai_ed.lti.time.time", lambda: now + 601)
    with pytest.raises(LaunchError, match="too long"):
        tool.launch({"state": state, "id_token": fake.sign(said)}, state)


def test_the_platform_may_say_no(tool, platform):
    _, state = begin(tool, platform)
    with pytest.raises(LaunchError, match="login_required"):
        tool.launch({"state": state, "error": "login_required"}, state)


def test_keys_are_fetched_again_for_a_new_one_but_not_for_every_visitor(tool, platform):
    before = platform.asked_for_keys
    for _ in range(3):
        arrive(tool, platform)
        refused("refused", tool, platform, kid="made up")
    assert platform.asked_for_keys == before + 1
    at, _ = tool._keys["trial"]
    tool._keys["trial"] = (at - 61, {"old": {}})  # the platform has changed its key since
    arrive(tool, platform)
    assert platform.asked_for_keys == before + 2


# ── The file ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "change, says",
    [
        ({"keys_url": "http://lms.test/keys"}, "https"),
        ({"keys_url": "file:///etc/hosts"}, "https"),
        ({"deployments": []}, "deployments"),
        ({"staff": {"T1": "admin"}}, "staff"),
        ({"staf": {}}, "staf"),
        ({"name": "Our Canvas"}, "name"),
    ],
)
def test_mistakes_in_the_file_are_named(platform, tmp_path, change, says):
    own = platform.registration()
    own["platforms"][0] |= change
    path = tmp_path / "lti.json"
    path.write_text(json.dumps(own))
    with pytest.raises(LaunchError, match=says):
        Registration.read(path)
    with pytest.raises(LaunchError, match="no file"):
        Registration.read(tmp_path / "none.json")


def trial(script, *args, **more):
    path = Path(__file__).parents[1] / "trials" / script
    return subprocess.run(["node", path, *args], check=True, timeout=60, **more)


@pytest.fixture()
def people(tmp_path):
    """The five who go to a real platform, as trials/course.mjs describes them."""
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"test_ids": ["S1", "S2"]}))
    trial("course.mjs", "people", tmp_path, splits)
    return json.loads((tmp_path / "people.json").read_text())


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


@needs_node
@pytest.mark.parametrize("platform", ["moodle", "canvas"])
def test_the_trial_with_a_real_platform_writes_a_file_that_can_be_read(people, tmp_path, platform):
    assert [p["number"] for p in people if p["ends"] == "student"] == ["S1"]
    chosen = {"platform": platform, "site": "http://localhost:8080", "issuer": "https://it"}
    chosen |= {"client_id": "aB3", "deployment": "1"}
    (tmp_path / "platform.json").write_text(json.dumps(chosen))
    trial("course.mjs", "register", tmp_path)
    [written] = Registration.read(tmp_path / "lti.json").platforms
    listed = {p["number"] for p in people if p["ends"] == "advisor"}
    assert written.client_id == "aB3" and set(written.staff) == listed
    assert written.keys_url.startswith("http://localhost:8080/")


@needs_node
def test_the_trial_fills_a_canvas_through_its_interface(people, tmp_path):
    asked = []

    class Canvas(BaseHTTPRequestHandler):
        def answer(self):
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if size else None
            asked.append((self.path.removeprefix("/api/v1/"), body, self.headers["Authorization"]))
            found = {"id": len(asked), "developer_key_id": 10000000000001, "deployment_id": "1:a"}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(found).encode())

        do_GET = do_POST = answer

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Canvas) as canvas:
        threading.Thread(target=canvas.serve_forever, daemon=True).start()
        site = f"http://127.0.0.1:{canvas.server_port}"
        env = os.environ | {"CANVAS_TOKEN": "key", "VERSION": "stable"}
        given = json.dumps(people)
        said = trial("canvas_setup.mjs", "course", site, HERE, env=env, input=given, text=True,
                     stdout=subprocess.PIPE).stdout  # fmt: skip
        canvas.shutdown()
    chosen = json.loads(said)
    assert (chosen["client_id"], chosen["deployment"]) == ("10000000000001", "1:a")
    assert {key for _, _, key in asked} == {"Bearer key"}

    [tool] = [body["configuration"] for path, body, _ in asked if path.endswith("registrations")]
    platform = {"name": "canvas", "issuer": chosen["issuer"], "client_id": chosen["client_id"]}
    platform |= {"deployments": ["1:a"], "login_url": "https://it", "keys_url": "https://it"}
    ours = Registration(url=HERE, platforms=[platform]).addresses()
    assert set(ours.values()) == {
        tool["oidc_initiation_url"], tool["target_link_uri"], tool["public_jwk_url"]
    }  # fmt: skip
    # Without "name_only", Canvas withholds the number. The pages refuse to be shown in a frame.
    assert tool["privacy_level"] == "name_only"
    assert [p["windowTarget"] for p in tool["placements"]] == ["_blank"]
    users = [body["pseudonym"] for path, body, _ in asked if path.endswith("users")]
    assert [u.get("sis_user_id", "") for u in users] == [p["number"] for p in people]


@needs_node
def test_the_trial_gives_canvas_keys_that_are_long_enough(tmp_path):
    trial("canvas_setup.mjs", "settings", tmp_path, "http://localhost:8080")
    read = {
        n: json.loads((tmp_path / f"{n}.yml").read_text()) for n in ("domain", "dynamic_settings")
    }
    assert read["domain"]["production"]["domain"] == "localhost:8080"
    keys = read["dynamic_settings"]["production"]["store"]["canvas"]["lti-keys"]
    keys = [json.loads(k) for k in keys.values()]
    assert len({k["kid"] for k in keys}) == 3
    for key in keys:  # what xai_ed.lti takes: shorter ones are refused
        assert key["kty"] == "RSA" and len(_bytes(key["n"])) * 8 == 2048


def test_the_command_says_what_to_enter_and_whether_it_works(
    platform, tmp_path, capsys, monkeypatch
):
    path = tmp_path / "lti.json"
    path.write_text(json.dumps(platform.registration(T1="advisor")))
    assert cli.main(["lti"]) == 2
    monkeypatch.setenv("XAI_ED_LTI_FILE", str(path))
    assert cli.main(["lti"]) == 0
    out = capsys.readouterr().out
    assert f"{HERE}/lti/login" in out and "trial: 1 key found, 1 staff listed." in out


# ── Over the API ──────────────────────────────────────────────────────────────


@pytest.fixture()
def server(quality_run, platform, tmp_path, monkeypatch):
    path = tmp_path / "lti.json"
    path.write_text(json.dumps(platform.registration(T1="advisor")))
    student = json.loads(quality_run.settings.splits_path.read_text())["test_ids"][0]
    platform.people = {"student": (student, LEARNS), "advisor": ("T1", TEACHES)}
    platform.people["teacher"] = ("T2", TEACHES)
    settings = quality_run.settings.model_copy(update={"lti_file": path, "live_model": "logreg"})
    monkeypatch.setattr(api, "SETTINGS", settings)
    with TestClient(api.app, base_url=HERE, follow_redirects=False) as client:
        monkeypatch.setattr(api.desk(), "audit_path", tmp_path / "requests.jsonl")
        client.student, client.log = student, tmp_path / "requests.jsonl"
        yield client


def visit(server, platform, who, method="get"):
    """Click on the link, and follow the browser to the app. Where it ends."""
    address = platform.login_address(who)
    if method == "post":
        parts = urlsplit(address)
        sent = {"content": parts.query, "headers": {"Content-Type": "application/x-www-form"}}
        to = server.post(parts.path, **sent)
    else:
        to = server.get(address)
    asked = {k: v[0] for k, v in parse_qs(urlsplit(to.headers["location"]).query).items()}
    page = platform.back(asked)
    fields = {k: page.split(f'name="{k}" value="')[1].split('"')[0] for k in ("id_token", "state")}
    back = server.post("/lti/launch", data=fields)
    assert back.status_code == 303 and back.headers["location"].startswith(f"{HERE}/app/#/from")
    return back.headers["location"].split("/from-course/")[1]


@pytest.mark.parametrize("method", ["get", "post"])
def test_from_a_course_to_ones_own_page(server, platform, method):
    ticket = visit(server, platform, "student", method)
    key = server.post("/v1/lti/session", json={"ticket": ticket}).json()["key"]
    assert server.post("/v1/lti/session", json={"ticket": ticket}).status_code == 404
    mine = {"Authorization": f"Bearer {key}"}
    me = server.get("/v1/me", headers=mine).json()
    assert (me["role"], me["student_id"]) == ("student", server.student)
    assert server.get(f"/v1/students/{server.student}/page", headers=mine).status_code == 200
    assert server.get("/v1/queue?model=logreg", headers=mine).status_code == 403
    log = server.log.read_text()
    assert f"trial/{server.student}" in log and key not in log and ticket not in log


def test_an_advisor_and_a_stranger(server, platform):
    key = server.post(
        "/v1/lti/session", json={"ticket": visit(server, platform, "advisor")}
    ).json()["key"]
    queue = server.get("/v1/queue?model=logreg", headers={"X-API-Key": key})
    assert queue.status_code == 200
    assert visit(server, platform, "teacher") == "problem/unknown_person"
    assert server.get("/v1/me").status_code == 401  # nobody else gets in without a key


def test_the_cookie_is_for_this_and_nothing_else(server, platform):
    cookie = server.get(platform.login_address("student")).headers["set-cookie"]
    for part in ("HttpOnly", "Secure", "SameSite=none", "Path=/lti", "Max-Age=600"):
        assert part in cookie
    server.cookies.clear()
    back = server.post("/lti/launch", data={"state": "x", "id_token": "y"})
    assert back.headers["location"].endswith("problem/expired")


def test_without_a_platform_there_is_no_way_in(quality_run, monkeypatch):
    monkeypatch.setattr(api, "SETTINGS", quality_run.settings)
    with TestClient(api.app, follow_redirects=False) as client:
        assert client.get("/lti/login?iss=x").status_code == 404
        assert client.post("/lti/launch", data={"state": "x"}).status_code == 404
        assert client.get("/lti/keys").status_code == 404


def test_visits_end():
    visits = Sessions(seconds=0.05, ticket_seconds=0.05)
    ada = Caller("trial/ada", "advisor")
    key = visits.key(visits.ticket(ada))
    late = visits.ticket(ada)
    assert visits.caller(key) == ada
    assert visits.caller(None) is None and visits.caller("made up") is None
    time.sleep(0.06)
    assert visits.caller(key) is None and visits.key(late) is None
    assert KeyRing(None, closed=True).required and KeyRing(None, closed=True).caller("x") is None
