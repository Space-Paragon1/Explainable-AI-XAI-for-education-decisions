"""
access.py — Who may see what: access keys with a role, a request limit and an audit trail.

A key is shown once, when it is made; the key file holds only its SHA-256 hash. Keys are 32
random bytes, so a plain hash is enough (there is nothing to guess, unlike a password). Without
a key file everything is open, which is meant for a demo on one's own computer.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

Role = Literal["student", "advisor", "equity", "researcher", "admin"]
ROLES: tuple[Role, ...] = get_args(Role)
ROLE_LABELS: dict[str, str] = {
    "student": "Student",
    "advisor": "Advisor",
    "equity": "Equity officer",
    "researcher": "Researcher",
    "admin": "Administrator",
}
PREFIX = "xai_"


class AccessError(ValueError):
    """A key or key file that cannot be used."""


@dataclass(frozen=True)
class Caller:
    """Whoever holds a key: a name for the log, a role and, for a student, whose data."""

    name: str
    role: Role
    student_id: str | None = None

    def may_see(self, student_id: str) -> bool:
        """Students see only themselves; everyone else may look a student up."""
        return self.role != "student" or self.student_id == student_id


# Without a key file: one local user who may do everything
OPEN_ACCESS = Caller("local", "admin")


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyRing:
    """The keys in a JSON file: ``{hash: {"name", "role", "student_id"}}``."""

    def __init__(self, path: str | Path | None, closed: bool = False):
        self.path = Path(path) if path is not None else None
        self.closed = closed  # nobody gets in without a key, even when there is no key file

    @property
    def required(self) -> bool:
        """Is a key needed at all? A path that was set but is missing still needs one."""
        return self.closed or self.path is not None

    def _read(self) -> dict[str, dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            keys: dict[str, dict[str, Any]] = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise AccessError(f"{self.path} is not a valid key file.") from e
        return keys

    def _write(self, keys: dict[str, dict[str, Any]]) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".partial")
        with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(keys, f, indent=2)
        partial.replace(self.path)

    def add(self, name: str, role: str, student_id: str | None = None) -> str:
        """Make a key for ``name`` and return it: the only time it can be read."""
        if self.path is None:
            raise AccessError("No key file: set XAI_ED_API_KEYS_FILE first.")
        if role not in ROLES:
            raise AccessError(f"Unknown role {role!r}. One of: {', '.join(ROLES)}.")
        if (role == "student") != (student_id is not None):
            raise AccessError("A student's key needs a student ID, and no other key has one.")
        keys = self._read()
        if any(k["name"] == name for k in keys.values()):
            raise AccessError(f"There is already a key named {name!r}; revoke it first.")
        key = PREFIX + secrets.token_urlsafe(32)
        keys[_hash(key)] = {"name": name, "role": role, "student_id": student_id}
        self._write(keys)
        return key

    def revoke(self, name: str) -> None:
        """Delete the key called ``name``."""
        keys = self._read()
        kept = {h: k for h, k in keys.items() if k["name"] != name}
        if len(kept) == len(keys):
            raise AccessError(f"There is no key named {name!r}.")
        self._write(kept)

    def names(self) -> list[dict[str, Any]]:
        """Name, role and student of every key; never the keys themselves."""
        return list(self._read().values())

    def caller(self, key: str | None) -> Caller | None:
        """Who holds ``key``: None for a wrong or missing key when one is needed."""
        if not self.required:
            return OPEN_ACCESS
        if not key:
            return None
        found = self._read().get(_hash(key))
        return Caller(found["name"], found["role"], found.get("student_id")) if found else None


class Sessions:
    """
    Keys for people a learning platform vouches for: one per visit, for a working day, and in
    memory only. A visit starts with a ticket, which works once, within a minute: it is part of
    an address, and addresses stay in a browser's history.
    """

    def __init__(self, seconds: float = 8 * 3600, ticket_seconds: float = 60):
        self.seconds, self.ticket_seconds = seconds, ticket_seconds
        self._tickets: dict[str, tuple[Caller, float]] = {}
        self._keys: dict[str, tuple[Caller, float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _add(to: dict[str, tuple[Caller, float]], caller: Caller, seconds: float) -> str:
        now, secret = time.monotonic(), secrets.token_urlsafe(32)
        for old in [k for k, (_, until) in to.items() if until <= now]:
            del to[old]
        to[_hash(secret)] = (caller, now + seconds)
        return secret

    def ticket(self, caller: Caller) -> str:
        with self._lock:
            return self._add(self._tickets, caller, self.ticket_seconds)

    def key(self, ticket: str) -> str | None:
        """The key for this visit; None when the ticket was used, is too old or was never one."""
        with self._lock:
            caller, until = self._tickets.pop(_hash(ticket), (None, 0.0))
            if caller is None or until <= time.monotonic():
                return None
            return self._add(self._keys, caller, self.seconds)

    def caller(self, key: str | None) -> Caller | None:
        with self._lock:
            caller, until = self._keys.get(_hash(key or ""), (None, 0.0))
        return caller if until > time.monotonic() else None


class RateLimiter:
    """At most ``per_minute`` requests per caller in any 60 seconds (0: no limit)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._seen: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def wait(self, who: str, now: float | None = None) -> float:
        """0 when ``who`` may go on (and the request is counted), else the seconds to wait."""
        if not self.per_minute:
            return 0.0
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._seen) > 10_000:  # forget callers who have been quiet
                self._seen = {k: v for k, v in self._seen.items() if v and v[-1] > now - 60}
            seen = self._seen.setdefault(who, deque())
            while seen and seen[0] <= now - 60:
                seen.popleft()
            if len(seen) >= self.per_minute:
                return 60 - (now - seen[0])
            seen.append(now)
            return 0.0
