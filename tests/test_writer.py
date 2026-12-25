"""
test_writer.py — A language model words the texts: what is sent, and what a bad server can do.

No model is asked. A small server on this computer answers as one would, or as a broken one.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.test_narrative import ADVISOR, FACTS, FREE
from xai_ed.casework import Casework
from xai_ed.narrative import LANGUAGES, WriterError, narrate, request_for, template
from xai_ed.service import XaiService
from xai_ed.settings import Settings
from xai_ed.writer import ModelWriter, check_address, read_answer, writer_from


class Server:
    """Answers each request with the next of ``answers``; the last one is repeated."""

    def __init__(self):
        self.answers, self.seen = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, dict(self.headers), body))
                i = min(len(outer.seen), len(outer.answers)) - 1
                status, content, headers = outer.answers[i](body)
                raw = content if isinstance(content, bytes) else json.dumps(content).encode()
                self.send_response(status)
                for name, value in {"Content-Length": str(len(raw)), **headers}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # a followed redirect would arrive as this
                outer.seen.append((self.path, dict(self.headers), None))
                self.send_error(500)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture()
def server():
    s = Server()
    yield s
    s.close()


def chat(sentences, **choice):
    text = sentences if isinstance(sentences, str) else json.dumps({"sentences": sentences})
    answer = {"choices": [{"message": {"content": text}, "finish_reason": "stop"} | choice]}
    return lambda body: (200, answer, {})


def fails(status, **headers):
    return lambda body: (status, {"error": "no"}, {k.replace("_", "-"): v for k, v in headers.items()})  # fmt: skip


def test_the_model_words_the_facts(server):
    server.answers = [chat(FREE)]
    writer = ModelWriter(server.url + "/", "some-model", "k-123", options={"temperature": 0.2})
    text = narrate(FACTS, "student", writer=writer)
    assert text.source == "writer" and text.sentences[1] == FREE[0]["text"]
    path, headers, body = server.seen[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer k-123"
    assert (body["model"], body["temperature"]) == ("some-model", 0.2)
    form = body["response_format"]["json_schema"]["schema"]["properties"]["sentences"]["items"]
    # A server that holds the model to the form cannot get another factor from it
    assert set(form["properties"]["feature"]["anyOf"][0]["enum"]) == {
        "attendance_rate",
        "avg_quiz_score",
        "practice_completion_rate",
        "study_time_min",
        "hint_usage_rate",
    }


@pytest.mark.parametrize("language", LANGUAGES)
def test_what_the_model_is_told(server, language):
    server.answers = [chat(FREE)]
    ModelWriter(server.url, "m")(request_for(ADVISOR, "advisor", language))
    _, headers, body = server.seen[0]
    system, user = (m["content"] for m in body["messages"])
    assert "Authorization" not in headers and LANGUAGES[language] in system
    points = json.loads(user)
    assert points["points"] == template(ADVISOR, "advisor", language)[1:]
    assert points["unsure"] == ["study_time_min"]
    # The estimate itself is not among what it is asked to word
    assert "0.41" not in user and "0.80" not in user


def test_a_second_try_sees_what_was_wrong(server):
    server.answers = [chat(FREE[1:3]), chat(FREE)]
    text = narrate(FACTS, "student", writer=ModelWriter(server.url, "m"))
    assert text.source == "writer" and len(text.drafts) == 1
    talk = server.seen[1][2]["messages"]
    assert [m["role"] for m in talk] == ["system", "user", "assistant", "user"]
    assert "leaves out the offer of tutoring" in talk[-1]["content"]


def test_a_server_without_forms_is_asked_without_one(server):
    server.answers = [fails(400), chat(FREE)]
    writer = ModelWriter(server.url, "m")
    for _ in range(2):
        assert narrate(FACTS, "student", writer=writer).source == "writer"
    assert ["response_format" in body for _, _, body in server.seen] == [True, False, False]
    # An unknown model is refused either way: that says nothing about forms
    server.answers, server.seen = [fails(404)], []
    writer = ModelWriter(server.url, "m")
    with pytest.raises(WriterError, match="answered 404"):
        writer(request_for(FACTS, "student", "en"))
    assert writer.holds_to_a_form


def test_a_busy_server_is_asked_once_more_and_not_waited_for(server):
    server.answers = [fails(429, Retry_After="0"), chat(FREE)]
    assert narrate(FACTS, "student", writer=ModelWriter(server.url, "m")).source == "writer"
    for refusal, asked in ((fails(503, Retry_After="0"), 2), (fails(429, Retry_After="60"), 1),
                           (fails(429, Retry_After="Wed, 21 Oct 2026 07:28:00 GMT"), 1), (fails(401), 1)):  # fmt: skip
        server.answers, server.seen = [refusal], []
        began = time.monotonic()
        text = narrate(FACTS, "student", writer=ModelWriter(server.url, "m"))
        assert text.source == "template" and len(server.seen) == asked
        assert "the server answered" in text.rejected_for[0] and time.monotonic() - began < 2


def test_a_redirect_gets_neither_the_key_nor_the_facts(server):
    other = Server()
    try:
        server.answers = [fails(302, Location=other.url)]
        with pytest.raises(WriterError, match="answered 302"):
            ModelWriter(server.url, "m", "k-123")(request_for(FACTS, "student", "en"))
        assert not other.seen
    finally:
        other.close()


def test_nobody_waits_for_a_server_that_is_down_or_slow(server):
    def slow(body):
        time.sleep(1.5)
        return 200, {}, {}

    server.answers = [slow]
    began = time.monotonic()
    text = narrate(FACTS, "student", writer=ModelWriter(server.url, "m", timeout=0.3))
    assert text.rejected_for == ("the writer failed: no answer within 0 seconds",)
    assert text.source == "template" and time.monotonic() - began < 1.2

    gone = Server()
    gone.close()
    writer = ModelWriter(gone.url, "m")
    first, second = (narrate(FACTS, "student", writer=writer).rejected_for[0] for _ in range(2))
    assert "cannot be reached" in first and "a moment ago" in second


@pytest.mark.parametrize(
    "answer,why",
    [
        (chat(""), "no text"),
        (chat("I would rather not."), "agreed form"),
        (chat('{"sentences": "one"}'), "agreed form"),
        (chat('{"sentences": ["one"]}'), "agreed form"),
        (chat('{"sentences": [{"text": "On'), "agreed form"),
        (chat(FREE, finish_reason="length"), "cut off"),
        (chat(FREE, message={"content": None, "refusal": "no"}), "no text"),
        (chat(FREE, message=None), "common chat format"),
        (lambda body: (200, {"choices": []}, {}), "common chat format"),
        (lambda body: (200, b"<html>", {}), "common chat format"),
        (lambda body: (200, b"x" * 1_000_100, {}), "too long"),
    ],
)
def test_an_answer_that_cannot_be_used(server, answer, why):
    server.answers = [answer]
    text = narrate(FACTS, "student", writer=ModelWriter(server.url, "m"))
    assert text.source == "template" and why in text.rejected_for[0]


def test_a_reader_sees_no_marks_for_bold():
    text = "Your **study time** went from __40%__ to `60%`."
    (said,) = read_answer(json.dumps([{"text": text, "feature": "study_time_min"}]))
    assert said["text"] == "Your study time went from 40% to 60%."


def test_what_models_wrap_around_an_answer():
    plain = json.dumps({"sentences": FREE})
    for content in (
        plain,
        f"```json\n{plain}\n```",
        f"<think>Maybe {{this}}?</think>\n{plain}\nI hope this helps!",
        json.dumps(FREE),
    ):
        assert read_answer(content) == FREE
    assert read_answer('[{"text": "Hi", "feature": ""}]') == [
        {"text": "Hi", "feature": None, "direction": None}
    ]


@pytest.mark.parametrize(
    "url,fine",
    [
        ("https://models.example.edu/v1", True),
        ("http://localhost:11434/v1/", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://[::1]:8080/v1", True),
        ("http://model-server:8000/v1", True),  # a neighbour in the same Docker network
        ("http://models.example.edu/v1", False),
        ("http://192.0.2.7/v1", False),
        ("http://[2001:db8::1]/v1", False),
        ("ftp://localhost/v1", False),
        ("localhost:11434", False),
    ],
)
def test_facts_do_not_travel_in_the_open(url, fine):
    if fine:
        assert check_address(url) == url.rstrip("/")
    else:
        with pytest.raises(ValueError, match="https://"):
            check_address(url)


def test_the_settings_name_one_writer(tmp_path):
    key = tmp_path / "writer.key"
    key.write_text("k-123\n")
    cfg = Settings(writer_url="https://m.example/v1", writer_model="m", writer_key_file=key)
    writer = writer_from(cfg)
    assert (writer.key, writer.model, writer.timeout) == ("k-123", "m", 30)
    assert "k-123" not in cfg.model_dump_json()  # `xai-ed config` prints the settings
    assert writer_from(Settings()) is None
    assert writer_from(Settings(narrative_writer="json:dumps")) is json.dumps
    with pytest.raises(ValueError, match="not both"):
        Settings(writer_url="https://m.example", writer_model="m", narrative_writer="json:dumps")
    with pytest.raises(ValueError, match="needs both"):
        Settings(writer_url="https://m.example")


def test_a_student_reads_the_same_text_twice(pipeline_run, server):
    """And a server that was down is asked again later."""

    def rephrase(body):
        points = json.loads(body["messages"][1]["content"])["points"]
        return chat([p | {"text": p["text"] + " "} for p in points])(body)

    server.answers = [fails(500, Retry_After="60"), rephrase]
    cfg = pipeline_run.settings.model_copy(update={"writer_url": server.url, "writer_model": "m"})
    desk = Casework(XaiService(cfg))
    sid = str(desk.service.require_data().X_test.index[0])
    sources = [desk.narrative("logreg", sid, "student").source for _ in range(3)]
    assert sources == ["template", "writer", "writer"] and len(server.seen) == 2
    assert sid not in json.dumps([body for _, _, body in server.seen])
