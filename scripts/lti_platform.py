"""
lti_platform.py — A stand-in for Canvas or Moodle, to try the LTI 1.3 launch on one computer.

    python scripts/lti_platform.py lti.json     # writes the file, then waits for visitors
    XAI_ED_LTI_FILE=lti.json make api           # in another terminal
    open http://127.0.0.1:9000                  # choose who opens XAI-ED

It does what a platform does in a launch and nothing else, with a key it makes for itself. The
tests use it too, also to send what no platform should send. It lets anybody in as anybody:
never point a server at it that others can reach. Passing here is not passing on a real Canvas
or Moodle, which have their own ways of naming people.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import sys
import threading
import time
from collections.abc import Mapping
from functools import cache
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_ed.lti import CLAIM, LEARNER, SHA256
from xai_ed.settings import Settings

E = 65537
CLIENT, DEPLOYMENT, KID = "xai-ed-trial", "1", "trial-key"
INSTRUCTOR = LEARNER[0].replace("Learner", "Instructor")


def _prime(bits: int, rng: random.Random) -> int:
    """A prime that leaves room for ``E``. Good enough for a stand-in, not for a real key."""
    small = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    while True:
        n = rng.getrandbits(bits) | 1 | 3 << (bits - 2)
        if (n - 1) % E and all(n % p for p in small) and all(pow(a, n - 1, n) == 1 for a in (2, 3)):
            return n


@cache
def new_key(seed: int = 0, bits: int = 2048) -> tuple[int, int]:
    """The modulus and the private exponent."""
    rng = random.Random(seed)
    p, q = _prime(bits // 2, rng), _prime(bits // 2, rng)
    return p * q, pow(E, -1, (p - 1) * (q - 1))


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def number(n: int) -> str:
    return b64(n.to_bytes((n.bit_length() + 7) // 8))


def sign(claims: Mapping[str, Any], key: tuple[int, int] | None = None, **header: Any) -> str:
    """``claims`` as a signed statement (a JSON Web Token)."""
    n, d = key or new_key()
    head = {"alg": "RS256", "typ": "JWT", "kid": KID} | header
    text = ".".join(b64(json.dumps(part).encode()) for part in (head, claims))
    end = SHA256 + hashlib.sha256(text.encode()).digest()
    size = (n.bit_length() + 7) // 8
    block = b"\x00\x01" + b"\xff" * (size - len(end) - 3) + b"\x00" + end
    return f"{text}.{b64(pow(int.from_bytes(block), d, n).to_bytes(size))}"


def public_keys() -> dict[str, Any]:
    n, _ = new_key()
    key = {"kty": "RSA", "use": "sig", "alg": "RS256", "kid": KID, "n": number(n), "e": number(E)}
    return {"keys": [key]}


def claims(issuer: str, person: str, role: str, nonce: str, tool: str) -> dict[str, Any]:
    """What a platform says about ``person``, who has clicked on the link."""
    now = int(time.time())
    return {
        "iss": issuer,
        "aud": CLIENT,
        "sub": hashlib.sha256(person.encode()).hexdigest()[:20],
        "iat": now,
        "exp": now + 3600,
        "nonce": nonce,
        f"{CLAIM}message_type": "LtiResourceLinkRequest",
        f"{CLAIM}version": "1.3.0",
        f"{CLAIM}deployment_id": DEPLOYMENT,
        f"{CLAIM}target_link_uri": f"{tool}/lti/launch",
        f"{CLAIM}resource_link": {"id": "link-1", "title": "XAI-ED"},
        f"{CLAIM}context": {"id": "course-1", "title": "A course"},
        f"{CLAIM}roles": [role],
        f"{CLAIM}lis": {"person_sourcedid": person},
        f"{CLAIM}custom": {},
    }


class Platform:
    """The pages of the stand-in, on ``http://127.0.0.1:port``."""

    def __init__(self, tool: str, port: int = 0):
        self.tool = tool
        self.server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self.issuer = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.people: dict[str, tuple[str, str]] = {}  # who: number and role
        self.asked_for_keys = 0

    def registration(self, **staff: str) -> dict[str, Any]:
        """The file this software needs to know the stand-in."""
        return {
            "url": self.tool,
            "platforms": [
                {
                    "name": "trial",
                    "issuer": self.issuer,
                    "client_id": CLIENT,
                    "deployments": [DEPLOYMENT],
                    "login_url": f"{self.issuer}/authorize",
                    "keys_url": f"{self.issuer}/keys",
                    "staff": staff,
                }
            ],
        }

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        platform = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                if parts.path == "/keys":
                    platform.asked_for_keys += 1
                    self._send(json.dumps(public_keys()), "application/json")
                elif parts.path == "/authorize":
                    self._send(platform.back(dict(parse_qsl(parts.query))))
                else:
                    self._send(platform.course_page())

            def _send(self, text: str, kind: str = "text/html; charset=utf-8") -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *_: Any) -> None:
                pass

        return Handler

    def course_page(self) -> str:
        links = "".join(
            f'<li><a target="_blank" href="{escape(self.login_address(who))}">Open XAI-ED as '
            f"{escape(who)}</a></li>"
            for who in self.people
        )
        return f"<!doctype html><title>A course</title><h1>A course</h1><ul>{links}</ul>"

    def login_address(self, who: str) -> str:
        """Step 1: where the link on the course page leads."""
        given = {
            "iss": self.issuer,
            "login_hint": who,
            "target_link_uri": f"{self.tool}/lti/launch",
            "lti_message_hint": "link-1",
            "client_id": CLIENT,
        }
        return f"{self.tool}/lti/login?{urlencode(given)}"

    def back(self, asked: Mapping[str, str]) -> str:
        """Step 2: a page that sends the browser back with the statement."""
        person, role = self.people[asked["login_hint"]]
        said = claims(self.issuer, person, role, asked["nonce"], self.tool)
        fields = {"id_token": sign(said), "state": asked["state"]}
        inputs = "".join(
            f'<input type="hidden" name="{k}" value="{escape(v)}">' for k, v in fields.items()
        )
        return (
            f'<!doctype html><title>One moment</title><form method="post" '
            f'action="{escape(asked["redirect_uri"])}">{inputs}<button>Go on</button></form>'
            "<script>document.forms[0].submit()</script>"
        )

    def start(self) -> Platform:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("file", type=Path, help="Where to write the file for XAI_ED_LTI_FILE")
    parser.add_argument("--tool", default="http://localhost:8000", help="Where XAI-ED runs")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    platform = Platform(args.tool, args.port)
    student = json.loads(Settings().splits_path.read_text(encoding="utf-8"))["test_ids"][0]
    platform.people = {
        f"student {student}": (student, LEARNER[0]),
        "advisor T1": ("T1", INSTRUCTOR),
        "a teacher who is not listed": ("T2", INSTRUCTOR),
    }
    text = json.dumps(platform.registration(T1="advisor"), indent=2) + "\n"
    args.file.write_text(text, encoding="utf-8")
    print(f"Wrote {args.file}. Start XAI-ED with XAI_ED_LTI_FILE={args.file}, then open")
    print(platform.issuer)
    try:
        platform.server.serve_forever()
    except KeyboardInterrupt:
        platform.server.server_close()


if __name__ == "__main__":
    main()
