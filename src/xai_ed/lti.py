"""
lti.py — Opening XAI-ED from a course page in Canvas or Moodle (LTI 1.3).

The learning platform vouches for who somebody is, so nobody needs a key of their own:

1. The platform sends the browser to ``/lti/login``. ``Tool.login`` answers with the address at
   the platform where the browser proves who it is, and a ``state`` it has to bring back.
2. The platform sends the browser to ``/lti/launch`` with a signed statement. ``Tool.launch``
   checks it as the 1EdTech Security Framework 1.0 asks (section 5.1.3) and names the person.

Students get their own page. Being an instructor in some course opens nothing: whoever may see
other people's students is listed by name in the file, with a role.

Signatures are only checked here, never made. That needs nothing secret, only the platform's
public numbers, so ``_signed_by`` follows RFC 8017 (section 8.2.2) and needs no library: it
builds the one block a right signature can stand for and compares. Sending something back to the
platform, such as a grade, would need a key of our own and then a library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode, urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .access import Caller

CLAIM = "https://purl.imsglobal.org/spec/lti/claim/"
LEARNER = ("http://purl.imsglobal.org/vocab/lis/v2/membership#Learner", "Learner")
SHA256 = bytes.fromhex("3031300d060960864801650304020105000420")  # names the hash (RFC 8017, 9.2)
STATE_SECONDS, LEEWAY = 600, 60  # to sign in; for clocks that differ
KEYS_SECONDS, KEYS_TRUSTED = 60, 3600  # at least between two fetches; until keys are read again
BASE64URL = re.compile(r"[A-Za-z0-9_-]+")

Problem = Literal["setup", "expired", "refused", "unknown_person"]


class LaunchError(ValueError):
    """A launch that is not let in. ``problem`` is for the person, the message for the log."""

    def __init__(self, problem: Problem, detail: str):
        super().__init__(detail)
        self.problem = problem


# ── The file ──────────────────────────────────────────────────────────────────


def _address(value: str) -> str:
    parts = urlsplit(value)
    local = parts.hostname in ("localhost", "127.0.0.1")
    if not parts.hostname or not (parts.scheme == "https" or (parts.scheme == "http" and local)):
        raise ValueError("must be an address that starts with https://")
    return value.rstrip("/")


class Platform(BaseModel):
    """One Canvas or Moodle, as its administrator registered this software there."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9-]{1,40}$")  # for the log: "canvas"
    issuer: str
    client_id: str
    deployments: tuple[str, ...] = Field(min_length=1)
    login_url: str
    keys_url: str
    # Where the student's number is. "custom" reads the parameter student_id. Use it only when
    # teachers cannot add parameters to a link: they could enter somebody else's number. So staff
    # are never known by it, but by "sub", the platform's own name for an account.
    number_from: Literal["sourcedid", "custom"] = "sourcedid"
    staff: dict[str, Literal["advisor", "equity", "researcher"]] = Field(default_factory=dict)

    _addresses = field_validator("login_url", "keys_url")(_address)


class Registration(BaseModel):
    """The file ``XAI_ED_LTI_FILE`` names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str  # where people reach this software
    platforms: tuple[Platform, ...] = Field(min_length=1)

    _addresses = field_validator("url")(_address)

    @classmethod
    def read(cls, path: str | Path) -> Registration:
        try:
            return cls.model_validate_json(Path(path).read_bytes())
        except FileNotFoundError as e:
            raise LaunchError("setup", f"There is no file {path}.") from e
        except ValidationError as e:
            wrong = "; ".join(
                f"{'.'.join(map(str, x['loc'])) or 'the file'}: {x['msg']}" for x in e.errors()
            )
            raise LaunchError("setup", f"{path}: {wrong}") from e

    def addresses(self) -> dict[str, str]:
        """What to enter when registering this software with a platform."""
        return {
            "Login initiation address": f"{self.url}/lti/login",
            "Redirect address": f"{self.url}/lti/launch",
            "Target link address": f"{self.url}/lti/launch",
            "Public key set": f"{self.url}/lti/keys",
        }


# ── The signature ─────────────────────────────────────────────────────────────


def _bytes(text: Any) -> bytes:
    if not isinstance(text, str) or not BASE64URL.fullmatch(text):
        raise LaunchError("refused", "The statement is not well formed.")
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except ValueError as e:
        raise LaunchError("refused", "The statement is not well formed.") from e


def _object(text: str) -> dict[str, Any]:
    try:
        found = json.loads(_bytes(text))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LaunchError("refused", "The statement is not well formed.") from e
    if not isinstance(found, dict):
        raise LaunchError("refused", "The statement is not well formed.")
    return found


def _signed_by(key: Mapping[str, Any], message: bytes, signature: bytes) -> bool:
    """Is this an RS256 signature of ``message`` by the owner of the public ``key``?"""
    n, e = int.from_bytes(_bytes(key.get("n"))), int.from_bytes(_bytes(key.get("e")))
    size, s = (n.bit_length() + 7) // 8, int.from_bytes(signature)
    if not 2048 <= n.bit_length() <= 8192 or not 3 <= e < 2**33 or len(signature) != size:
        return False
    if s >= n:
        return False
    end = SHA256 + hashlib.sha256(message).digest()
    expected = b"\x00\x01" + b"\xff" * (size - len(end) - 3) + b"\x00" + end
    return hmac.compare_digest(pow(s, e, n).to_bytes(size), expected)


def fetch_keys(platform: Platform) -> dict[str, dict[str, Any]]:
    """The platform's public keys for RS256 signatures, by their ID."""
    try:
        with urllib.request.urlopen(platform.keys_url, timeout=5) as answer:
            listed = json.loads(answer.read(1_000_000))["keys"]
        return {
            k["kid"]: k
            for k in listed
            if k.get("kty") == "RSA"
            and k.get("kid")
            and k.get("use", "sig") == "sig"
            and k.get("alg", "RS256") == "RS256"
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise LaunchError("setup", f"The keys of {platform.name} cannot be read: {e}") from e


# ── The tool ──────────────────────────────────────────────────────────────────


class Tool:
    """This software, as the platforms in ``registration`` know it. For one server process."""

    def __init__(self, registration: Registration, is_student: Callable[[str], bool]):
        self.registration = registration
        self.is_student = is_student
        self._secret = secrets.token_bytes(32)  # a restart ends sign-ins that are under way
        self._keys: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
        self._used: dict[str, float] = {}  # nonces of accepted statements, until they expire
        self._lock = threading.Lock()

    # The state carries what has to be remembered until the browser is back, sealed, so that
    # people who never come back leave nothing behind
    def _seal(self, content: str) -> str:
        return hmac.new(self._secret, content.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def cookie(state: str) -> str:
        """The name of the cookie that ties ``state`` to the browser: two tabs have two."""
        return "xai-ed-lti-" + hashlib.sha256(state.encode()).hexdigest()[:12]

    def login(self, given: Mapping[str, str]) -> tuple[str, str]:
        """Where to send the browser, and the state it has to bring back."""
        found = [
            (i, p)
            for i, p in enumerate(self.registration.platforms)
            if p.issuer == given.get("iss") and given.get("client_id", p.client_id) == p.client_id
        ]
        if len(found) != 1:
            raise LaunchError("setup", f"{len(found)} platforms fit iss={given.get('iss')!r}.")
        if not given.get("login_hint"):
            raise LaunchError("refused", "The platform sent no login_hint.")
        [(i, platform)] = found
        nonce = secrets.token_urlsafe(24)
        content = f"{i}.{int(time.time()) + STATE_SECONDS}.{nonce}"
        state = f"{content}.{self._seal(content)}"
        ask = {
            "scope": "openid",
            "response_type": "id_token",
            "response_mode": "form_post",
            "prompt": "none",
            "client_id": platform.client_id,
            "redirect_uri": f"{self.registration.url}/lti/launch",
            "login_hint": given["login_hint"],
            "state": state,
            "nonce": nonce,
        }
        if "lti_message_hint" in given:
            ask["lti_message_hint"] = given["lti_message_hint"]
        joint = "&" if urlsplit(platform.login_url).query else "?"
        return f"{platform.login_url}{joint}{urlencode(ask)}", state

    def launch(self, given: Mapping[str, str], cookie: str | None) -> Caller:
        """Who has come, if everything about the platform's statement is right."""
        platform, nonce = self._remembered(given.get("state", ""), cookie)
        if "id_token" not in given:
            raise LaunchError("refused", f"{platform.name} said {given.get('error', 'nothing')!r}.")
        claims = self._statement(platform, given["id_token"])
        self._check(platform, claims, nonce)
        return self._person(platform, claims)

    def _remembered(self, state: str, cookie: str | None) -> tuple[Platform, str]:
        content, _, seal = state.rpartition(".")
        if not hmac.compare_digest(seal.encode(), self._seal(content).encode()):
            raise LaunchError("expired", "The state is not one of ours, or from before a restart.")
        if not hmac.compare_digest((cookie or "").encode(), state.encode()):
            raise LaunchError("expired", "The browser is not the one that began to sign in.")
        i, until, nonce = content.split(".")
        if time.time() > int(until):
            raise LaunchError("expired", "Signing in took too long.")
        return self.registration.platforms[int(i)], nonce

    def _key(self, platform: Platform, kid: Any) -> dict[str, Any]:
        """
        The key called ``kid``. An unknown one may be new: ask, but not for every launch. A known
        one may have been withdrawn: ask again after a while.
        """
        with self._lock:
            at, keys = self._keys.get(platform.name, (-float("inf"), {}))
            if time.monotonic() - at >= (KEYS_TRUSTED if kid in keys else KEYS_SECONDS):
                keys = fetch_keys(platform)
                self._keys[platform.name] = (time.monotonic(), keys)
        if kid not in keys:
            raise LaunchError("refused", f"{platform.name} has no key {kid!r}.")
        return keys[kid]

    def _statement(self, platform: Platform, token: str) -> dict[str, Any]:
        """What the platform says, once its signature is found to be right."""
        parts = token.split(".")
        if len(parts) != 3:
            raise LaunchError("refused", "The statement is not well formed.")
        header = _object(parts[0])
        # The method is fixed here: a statement cannot choose a weaker one, or none
        if header.get("alg") != "RS256" or "crit" in header:
            raise LaunchError("refused", f"Signed in another way: {header.get('alg')!r}.")
        if not isinstance(header.get("kid"), str):
            raise LaunchError("refused", "The statement does not name its key.")
        key = self._key(platform, header["kid"])
        if not _signed_by(key, f"{parts[0]}.{parts[1]}".encode(), _bytes(parts[2])):
            raise LaunchError("refused", "The signature is wrong.")
        return _object(parts[1])

    def _check(self, platform: Platform, claims: Mapping[str, Any], nonce: str) -> None:
        def need(right: bool, detail: str, problem: Problem = "refused") -> None:
            if not right:
                raise LaunchError(problem, detail)

        now, aud = time.time(), claims.get("aud")
        audience = aud if isinstance(aud, list) else [aud]
        need(claims.get("iss") == platform.issuer, "It is by another platform.")
        need(platform.client_id in audience, "It is for another tool.")
        need(len(audience) == 1 or "azp" in claims, "It is for several tools and names none.")
        need(claims.get("azp", platform.client_id) == platform.client_id, "It is for another tool.")
        times = [claims.get("exp"), claims.get("iat")]
        need(all(type(t) in (int, float) for t in times), "It has no times.")
        need(now < claims["exp"] + LEEWAY, "It has expired.", "expired")
        need(claims["iat"] < now + LEEWAY, "It is from the future: compare the clocks.", "setup")
        said = claims.get("nonce")
        need(isinstance(said, str) and hmac.compare_digest(said.encode(), nonce.encode()), "Nonce.")
        need(claims.get(CLAIM + "version") == "1.3.0", "It is not LTI 1.3.")
        kind = claims.get(CLAIM + "message_type")
        need(kind == "LtiResourceLinkRequest", f"It is a {kind!r}, not a link.")
        link = claims.get(CLAIM + "resource_link")
        need(isinstance(link, dict) and bool(link.get("id")), "It names no link.")
        need(isinstance(claims.get(CLAIM + "target_link_uri"), str), "It names no target.")
        need(isinstance(claims.get(CLAIM + "roles"), list), "It names no roles.")
        deployment = claims.get(CLAIM + "deployment_id")
        need(deployment in platform.deployments, f"Unknown deployment {deployment!r}.", "setup")
        with self._lock:  # last, so that only an accepted statement is remembered
            self._used = {k: until for k, until in self._used.items() if until > now}
            need(nonce not in self._used, "It was used before.", "expired")
            self._used[nonce] = now + STATE_SECONDS

    def _person(self, platform: Platform, claims: Mapping[str, Any]) -> Caller:
        claim, field = {
            "sourcedid": ("lis", "person_sourcedid"),
            "custom": ("custom", "student_id"),
        }[platform.number_from]
        group = claims.get(CLAIM + claim)
        number = group.get(field) if isinstance(group, dict) else None
        account = claims.get("sub")
        if not isinstance(account, str) or not account:
            raise LaunchError("unknown_person", f"{platform.name} did not say who it is.")
        listed = account if platform.number_from == "custom" else number
        if isinstance(listed, str) and listed in platform.staff:
            return Caller(f"{platform.name}/{listed}", platform.staff[listed])
        if not set(LEARNER) & {r for r in claims[CLAIM + "roles"] if isinstance(r, str)}:
            detail = f"Not a student, and {listed!r} is not listed under staff."
            raise LaunchError("unknown_person", detail)
        # A platform that does not know a variable passes on its name: "$Person.sourcedId"
        if not isinstance(number, str) or number[:1] in ("", "$"):
            raise LaunchError("unknown_person", f"{platform.name} sent no {claim}.{field}.")
        if not self.is_student(number):
            raise LaunchError("unknown_person", "A student who is not in this class.")
        return Caller(f"{platform.name}/{number}", "student", number)
