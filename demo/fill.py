"""
fill.py — A little life for the demonstration: some decisions, an objection and an answer.

    python demo/fill.py        # writes to the decision log of the current run

Everything is invented. It refuses a class that is not simulated and a log that is not empty.
"""

from __future__ import annotations

from xai_ed.casework import Casework
from xai_ed.config import TRUE_P_COLUMN
from xai_ed.service import XaiService
from xai_ed.settings import Settings

BY = "Example advisor"


def fill(desk: Casework) -> int:
    """Write the examples; returns how many entries the log then has."""
    service = desk.service
    if TRUE_P_COLUMN not in service.require_data().test_df:
        raise SystemExit("These students are not simulated.")
    if desk.log.entries():
        raise SystemExit("There are decisions already.")
    model = service.settings.live_model
    queue = desk.caseload(model)
    flagged = [str(s) for s in queue["student_id"]]
    if len(flagged) < 12:
        raise SystemExit("Too few students are flagged for an example.")

    def decide(sid: str, support: bool, **why: str) -> None:
        fields = service.prediction(model, desk.student(sid))
        desk.log.decide(sid, model, bool(fields["flagged_at_risk"]), support, BY, **why)

    for sid in flagged[5:8]:
        decide(sid, True)
    decide(
        flagged[8],
        False,
        reason="already_supported",
        note="Has been seeing a tutor every Tuesday since week 2.",
    )
    desk.log.contest(
        flagged[2],
        "I was ill for two weeks and handed in a note. My attendance looks worse than it was.",
        ["attendance_rate"],
    )
    answered = desk.log.contest(
        flagged[9],
        "I do the practice work on paper, so the system never sees it.",
        ["practice_completion_rate"],
    )
    desk.log.answer(
        answered["id"],
        "record_corrected",
        BY,
        "Thank you for telling us. Your paper exercises have been added to the record.",
    )
    return len(desk.log.entries())


if __name__ == "__main__":
    print(f"{fill(Casework(XaiService(Settings())))} entries in the decision log.")
