"""
oversight.py — People have the last word, and it is written down.

An advisor can agree with a flag or overrule it, with a reason; a student can say that a
prediction does not reflect their situation, and someone has to answer. Every such act is one
line in an append-only file. Each line carries the hash of the line before it, so changing or
removing one later breaks the chain and ``verify`` says where.

The log never changes a model or a prediction by itself. ``summary`` shows how often advisors
overrule which model, and why, which is what a retraining decision needs.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import fcntl
except ImportError:  # Windows: one process at a time
    fcntl = None  # type: ignore[assignment]

DECISION, CONTEST, ANSWER = "decision", "contest", "answer"
REASONS: dict[str, str] = {
    "knows_more": "I know something the records do not show",
    "record_wrong": "A record is wrong or out of date",
    "already_supported": "The student already gets support",
    "talked_to_student": "I have talked to the student",
    "other": "Another reason",
}
OUTCOMES: dict[str, str] = {
    "record_corrected": "The record was wrong and has been corrected",
    "decision_changed": "The decision has been changed",
    "talk": "Let us talk about it",
    "decision_kept": "The decision stands",
}
MAX_NOTE = 2000
_FIRST = "0" * 64
_LOCK = threading.Lock()


class OversightError(ValueError):
    """An entry that cannot be accepted; the message says why."""


def _digest(entry: Mapping[str, Any]) -> str:
    text = json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


class OversightLog:
    """The log at ``path``, created with its first entry."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # ── Writing ───────────────────────────────────────────────────────────────

    def decide(
        self,
        student_id: str,
        model: str,
        flagged: bool,
        support: bool,
        by: str,
        reason: str | None = None,
        note: str = "",
        **facts: Any,
    ) -> dict[str, Any]:
        """
        An advisor's decision: does the student get ``support``? Going against the model
        (``support`` differs from ``flagged``) needs one of ``REASONS``; "other" needs a note.
        """
        overrides = support != flagged
        if overrides and reason not in REASONS:
            raise OversightError(f"Overruling the model needs a reason: {', '.join(REASONS)}.")
        if reason is not None and reason not in REASONS:
            raise OversightError(f"Unknown reason {reason!r}. One of: {', '.join(REASONS)}.")
        if reason == "other" and not note.strip():
            raise OversightError("Please say in a note what the other reason is.")
        return self._add(
            DECISION,
            by,
            student_id=str(student_id),
            model=model,
            flagged=bool(flagged),
            support=bool(support),
            overrides=overrides,
            reason=reason,
            note=_note(note),
            **facts,
        )

    def contest(
        self, student_id: str, note: str, about: list[str] | None = None, by: str = "student"
    ) -> dict[str, Any]:
        """A student's "this does not reflect my situation"; it stays open until answered."""
        if not note.strip() and not about:
            raise OversightError("Please say what is wrong, or which record.")
        return self._add(
            CONTEST, by, student_id=str(student_id), about=list(about or []), note=_note(note)
        )

    def answer(self, contest_id: str, outcome: str, by: str, note: str = "") -> dict[str, Any]:
        """The answer to a contest. It needs a note, because the student will read it."""
        if outcome not in OUTCOMES:
            raise OversightError(f"Unknown outcome {outcome!r}. One of: {', '.join(OUTCOMES)}.")
        if not note.strip():
            raise OversightError("Please explain the outcome to the student in a note.")
        with self._locked():
            found = [e for e in self.entries() if contest_id in (e["id"], e.get("contest_id"))]
            if not found or found[0]["kind"] != CONTEST:
                raise OversightError(f"There is no contest {contest_id!r}.")
            if len(found) > 1:
                raise OversightError(f"Contest {contest_id!r} has already been answered.")
            return self._append(
                ANSWER,
                by,
                contest_id=contest_id,
                student_id=found[0]["student_id"],
                outcome=outcome,
                note=_note(note),
            )

    def _add(self, kind: str, by: str, **fields: Any) -> dict[str, Any]:
        with self._locked():
            return self._append(kind, by, **fields)

    def _append(self, kind: str, by: str, **fields: Any) -> dict[str, Any]:
        last = _FIRST
        for last_entry in self.entries():
            last = last_entry["hash"]
        entry = {
            "id": uuid.uuid4().hex[:12],
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": kind,
            "by": by,
            **fields,
            "previous": last,
        }
        entry["hash"] = _digest(entry)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """One writer at a time, across threads and (where the system allows) processes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, self.path.with_suffix(".lock").open("w") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    # ── Reading ───────────────────────────────────────────────────────────────

    def entries(self) -> list[dict[str, Any]]:
        """Every entry, oldest first."""
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def verify(self) -> int | None:
        """None when the chain is whole, else the number (from 1) of the first broken line."""
        previous = _FIRST
        for i, entry in enumerate(self.entries(), start=1):
            if entry.get("previous") != previous or entry.get("hash") != _digest(entry):
                return i
            previous = entry["hash"]
        return None

    def contests(self, student_id: str | None = None) -> list[dict[str, Any]]:
        """Contests, oldest first, each with its ``answer`` or None while it is open."""
        entries = self.entries()
        answers = {e["contest_id"]: e for e in entries if e["kind"] == ANSWER}
        return [
            e | {"answer": answers.get(e["id"])}
            for e in entries
            if e["kind"] == CONTEST and student_id in (None, e["student_id"])
        ]

    def latest_decisions(self) -> dict[str, dict[str, Any]]:
        """The last decision about each student, by student ID."""
        return {e["student_id"]: e for e in self.entries() if e["kind"] == DECISION}

    def summary(self) -> dict[str, Any]:
        """How often advisors overrule each model and why, and how many contests are open."""
        entries = self.entries()
        decisions = [e for e in entries if e["kind"] == DECISION]
        models: dict[str, Any] = {}
        for name in sorted({e["model"] for e in decisions}):
            own = [e for e in decisions if e["model"] == name]
            against = [e for e in own if e["overrides"]]
            models[name] = {
                "decisions": len(own),
                "overruled": len(against),
                "support_added": sum(e["support"] for e in against),
                "support_withheld": sum(not e["support"] for e in against),
                "reasons": dict(Counter(e["reason"] for e in against).most_common()),
            }
        contests = self.contests()
        return {
            "entries": len(entries),
            "first_broken_line": self.verify(),
            "models": models,
            "contests": len(contests),
            "open_contests": sum(c["answer"] is None for c in contests),
        }

    def table(self) -> pd.DataFrame:
        """The entries as a table, newest first, for a screen or an export."""
        shown = ["at", "kind", "by", "student_id", "model", "support", "overrides", "reason"]
        shown += ["about", "outcome", "note"]
        return pd.DataFrame(self.entries()[::-1]).reindex(columns=shown)


def _note(text: str) -> str:
    if len(text) > MAX_NOTE:
        raise OversightError(f"Please keep the note under {MAX_NOTE} characters.")
    return text.strip()
