"""
caseload.py — Whom should an advisor see first, when there is not time for everyone?

``build_caseload`` lists the flagged students of one model with what an advisor needs to
start: how likely the student is to miss mastery, whether the model can tell, the plan with
the least effort and the support the institution could give. Students whose case somebody has
already decided leave the queue; those who contested their flag come first, because a person
owes them an answer.

The order is the institution's choice and is always shown:

* ``need``: the least likely to reach mastery first.
* ``reach``: the smallest remaining effort first. It helps more students per hour, and leaves
  those with the longest way to go for last.

``who_is_reached`` says what a capacity limit does to each group under either order.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

Order = Literal["need", "reach"]
ORDERS: dict[str, str] = {"need": "Greatest need first", "reach": "Easiest to reach first"}


def _next_step(advice: Mapping[str, Any] | None) -> tuple[str, float]:
    """In one phrase what would get the student on track, and the effort left to them."""
    if not advice:
        return "Talk to the student", np.inf
    after = advice.get("after_support")
    if after and after["enough"]:
        return "Support alone is enough", 0.0
    if after and after["option"]:
        return "Support, then a plan", float(after["option"]["effort"])
    if advice["options"]:
        kind = "A plan" if advice["holds"] else "A plan (other models disagree)"
        return kind, float(advice["options"][0]["effort"])
    return "No plan found: talk to the student", np.inf


def build_caseload(
    p_mastery: pd.Series,
    threshold: float,
    advice: Mapping[str, Mapping[str, Any]],
    uncertain: pd.Series,
    decisions: Mapping[str, Mapping[str, Any]] | None = None,
    contested: set[str] | None = None,
    order: Order = "need",
    capacity: int | None = None,
) -> pd.DataFrame:
    """
    The queue, one row per student who still needs someone's attention. ``p_mastery`` and
    ``uncertain`` (the model cannot tell) are indexed by student ID; ``advice`` is the advice
    stage's ``students``. ``today`` marks the first ``capacity`` rows (all without a limit).
    """
    if order not in ORDERS:
        raise ValueError(f"Unknown order {order!r}. One of: {', '.join(ORDERS)}.")
    decisions, contested = decisions or {}, contested or set()
    p = p_mastery[p_mastery < threshold]
    kept = [str(s) for s in p.index if str(s) not in decisions or str(s) in contested]
    # A student who objects is owed an answer even when somebody has decided already
    kept += [s for s in sorted(contested) if s in p_mastery.index and s not in kept]
    rows = []
    for sid in kept:
        step, effort = _next_step(advice.get(sid))
        rows.append(
            {
                "student_id": sid,
                "at_risk": 1 - float(p_mastery[sid]),
                "model_cannot_tell": bool(uncertain[sid]),
                "next_step": step,
                "effort": effort,
                "support": list((advice.get(sid) or {}).get("support", [])),
                "contested": sid in contested,
            }
        )
    columns = ["student_id", "at_risk", "model_cannot_tell", "next_step", "effort", "support"]
    queue = pd.DataFrame(rows, columns=[*columns, "contested"])
    by = (
        ["contested", "at_risk", "effort"]
        if order == "need"
        else ["contested", "effort", "at_risk"]
    )
    up = [False, False, True] if order == "need" else [False, True, False]
    queue = queue.sort_values(by, ascending=up, kind="stable", ignore_index=True)
    queue["today"] = queue.index < (len(queue) if capacity is None else capacity)
    return queue


def who_is_reached(queue: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Per group: students in the queue, and the share seen within today's capacity."""
    own = groups.reindex(queue["student_id"]).to_numpy()
    table = queue.assign(group=own).groupby("group")["today"].agg(["size", "mean"])
    return table.rename(columns={"size": "waiting", "mean": "seen_today"}).reset_index()
