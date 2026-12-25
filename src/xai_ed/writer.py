"""
writer.py — A language model words the texts, behind any server that speaks the common chat format.

Most servers for language models answer ``POST {url}/chat/completions``, among them those that
run a model on your own computer, so no company is built in. The model gets the facts of one
student without ID, group or name, and words them. It decides nothing: ``xai_ed.narrative``
checks every sentence and uses its own when one is wrong.

    XAI_ED_WRITER_URL=http://localhost:11434/v1
    XAI_ED_WRITER_MODEL=the-name-the-server-uses

``xai-ed texts`` tries it on a class before anybody reads a word.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .narrative import LANGUAGES, Writer, WriterError, load_writer
from .settings import Settings

LIMIT = 1_000_000  # bytes of an answer
REST = 60.0  # seconds without another attempt after the server could not be reached
WAIT = 2.0  # the longest pause before the one repeat after "too busy"
BUSY = {429, 500, 502, 503, 504}
REFUSED_FORMAT = {400, 404, 415, 422, 501}

SYSTEM = """\
You word an explanation for a university. Another program has already decided what is true. You \
get its points and a plain sentence for each. Write the same points so that they read as one \
connected text by a thoughtful person, in {language}. Plain text, without bold or other marks.

{rules}

Answer with JSON only: {{"sentences": [{{"text": "...", "feature": "...", "direction": "..."}}]}}"""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would take the key and the facts to an address nobody chose."""

    def redirect_request(self, *_: Any, **__: Any) -> None:
        return None


def check_address(url: str) -> str:
    """The address without a final slash. Facts and keys travel encrypted, or stay in the house."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    # A name without a dot can only be this computer or one on the same private network
    near = host in ("127.0.0.1", "::1") or bool(host and "." not in host and ":" not in host)
    if not host or not (parts.scheme == "https" or (parts.scheme == "http" and near)):
        raise ValueError(
            "XAI_ED_WRITER_URL must start with https://, or http:// for a model on this computer"
        )
    return url.rstrip("/")


def answer_format(features: list[str]) -> dict[str, Any]:
    """The form of the answer, for servers that can hold a model to one."""
    sentence = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "feature": {"anyOf": [{"type": "string", "enum": features}, {"type": "null"}]},
            "direction": {
                "anyOf": [
                    {"type": "string", "enum": ["helps", "lowers", "action"]},
                    {"type": "null"},
                ]
            },
        },
        "required": ["text", "feature", "direction"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"sentences": {"type": "array", "items": sentence}},
        "required": ["sentences"],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {"name": "sentences", "strict": True, "schema": schema},
    }


def factors(facts: Mapping[str, Any]) -> set[str]:
    """Every factor the facts are about."""
    return {*facts["helps"], *facts["lowers"], *(a[0] for a in facts["actions"])}


def messages(request: Mapping[str, Any]) -> list[dict[str, str]]:
    """The request of ``narrative.request_for`` as a conversation, with its last try if any."""
    names, facts = request["names"], request["facts"]
    used = factors(facts)
    points = {
        "audience": request["audience"],
        "points": request["example"],
        "words for each factor": {f: names[f] for f in names if f in used},
        "unsure": facts["unsure"],
    }
    rules = "\n".join(f"- {r}" for r in request["rules"])
    out = [
        {
            "role": "system",
            "content": SYSTEM.format(language=LANGUAGES[request["language"]], rules=rules),
        },
        {"role": "user", "content": json.dumps(points, ensure_ascii=False, indent=1)},
    ]
    if request.get("problems"):
        before = json.dumps({"sentences": request["previous"]}, ensure_ascii=False)
        wrong = "\n".join(f"- {p}" for p in request["problems"])
        out += [
            {"role": "assistant", "content": before},
            {
                "role": "user",
                "content": f"These things are wrong:\n{wrong}\nWrite all sentences again, "
                "with these corrected and nothing else changed. JSON only.",
            },
        ]
    return out


def _plain(text: Any) -> Any:
    """Without the marks for bold and code, which a reader would see as stars and ticks."""
    return re.sub(r"\*+|`+|__+", "", text) if isinstance(text, str) else text


def read_answer(content: Any) -> list[dict[str, Any]]:
    """The sentences in a model's answer, without the wrapping some models put around it."""
    if not isinstance(content, str) or not content.strip():
        raise WriterError("the model gave no text")
    text = re.sub(r"<think(ing)?>.*?</think(ing)?>", "", content, flags=re.S)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    try:
        found, _ = json.JSONDecoder().raw_decode(text[min(starts) :])
    except ValueError as e:  # no bracket at all is an empty min(): a ValueError, too
        raise WriterError("the model did not answer in the agreed form") from e
    sentences = found.get("sentences") if isinstance(found, dict) else found
    if not isinstance(sentences, list) or not all(isinstance(x, dict) for x in sentences):
        raise WriterError("the model did not answer in the agreed form")
    return [
        {
            "text": _plain(x.get("text", "")),
            "feature": x.get("feature") or None,
            "direction": x.get("direction") or None,
        }
        for x in sentences
    ]


class ModelWriter:
    """A ``Writer`` that asks a language model. Safe to share between threads."""

    def __init__(
        self,
        url: str,
        model: str,
        key: str | None = None,
        timeout: float = 30,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self.url, self.model, self.key = check_address(url), model, key
        self.timeout, self.options = timeout, dict(options or {})
        self.holds_to_a_form = True  # until the server refuses it
        self._open = urllib.request.build_opener(_NoRedirect).open
        self._resting_until = 0.0
        self._lock = threading.Lock()

    def __call__(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            if time.monotonic() < self._resting_until:
                raise WriterError("the server could not be reached a moment ago")
        body = {"model": self.model, "messages": messages(request), "stream": False}
        if self.holds_to_a_form:
            body["response_format"] = answer_format(sorted(factors(request["facts"])))
        body |= self.options
        answer = self._ask(body, time.monotonic() + self.timeout)
        try:
            choice = answer["choices"][0]
            content, ended = choice["message"].get("content"), choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise WriterError("the server's answer is not in the common chat format") from e
        if ended == "length":
            raise WriterError("the model's answer was cut off")
        return read_answer(content)

    def _ask(self, body: dict[str, Any], until: float) -> Any:
        """The server's answer. Repeats once when it is busy, and once without a fixed form."""
        repeated = False
        while True:
            left = until - time.monotonic()
            if left <= 0:
                raise WriterError(f"no answer within {self.timeout:.0f} seconds")
            try:
                return self._send(body, left, until)
            except urllib.error.HTTPError as e:
                status, pause = e.code, _seconds(e.headers.get("Retry-After"))
                e.close()
                if status in REFUSED_FORMAT and "response_format" in body:
                    body = {k: v for k, v in body.items() if k != "response_format"}
                    answer = self._ask(body, until)
                    self.holds_to_a_form = False  # it was the form: this server has none
                    return answer
                if status in BUSY and not repeated and pause <= WAIT:
                    repeated = True
                    time.sleep(min(pause, max(0.0, until - time.monotonic())))
                    continue
                raise WriterError(f"the server answered {status}") from e
            except TimeoutError as e:
                raise WriterError(f"no answer within {self.timeout:.0f} seconds") from e
            except (urllib.error.URLError, OSError) as e:
                if isinstance(getattr(e, "reason", None), TimeoutError):
                    raise WriterError(f"no answer within {self.timeout:.0f} seconds") from e
                with self._lock:  # pages must not wait for a server that is down
                    self._resting_until = time.monotonic() + REST
                raise WriterError("the server cannot be reached") from e

    def _send(self, body: Mapping[str, Any], timeout: float, until: float) -> Any:
        headers = {"Content-Type": "application/json", "User-Agent": "xai-ed"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(
            f"{self.url}/chat/completions", json.dumps(body).encode(), headers, method="POST"
        )
        data = b""
        with self._open(request, timeout=timeout) as answer:
            while part := answer.read1(65_536):
                data += part
                if len(data) > LIMIT:
                    raise WriterError("the server's answer is too long")
                if time.monotonic() > until:
                    raise TimeoutError
        try:
            return json.loads(data)
        except ValueError as e:
            raise WriterError("the server's answer is not in the common chat format") from e


def _seconds(value: str | None) -> float:
    """``Retry-After`` in seconds; a short pause when the server names none."""
    try:
        return max(0.0, float(value)) if value else 0.5
    except ValueError:  # a date
        return WAIT + 1


def writer_from(settings: Settings) -> Writer | None:
    """The writer the settings name: a language model, your own function, or None."""
    if not settings.writer_url or not settings.writer_model:
        return load_writer(settings.narrative_writer)
    key = None
    if settings.writer_key_file is not None:
        key = Path(settings.writer_key_file).read_text(encoding="utf-8").strip()
    return ModelWriter(
        settings.writer_url,
        settings.writer_model,
        key,
        settings.writer_timeout,
        settings.writer_options,
    )
