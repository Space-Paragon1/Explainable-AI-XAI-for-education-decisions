"""
study_power.py — How many people the study in docs/study/protocol.md needs.

    python scripts/study_power.py            # print the table
    python scripts/study_power.py --write    # and put it into the protocol

Simulates the primary measure: among the cases in which a participant's first decision and the
model disagree, how often the final decision is right. Participants and cases differ (random
intercepts on the logit scale). Each of the four explanations is compared with none on the
participants' shares, at α = 0.05 / 4. That is Holm's strictest step, so the real test is at
least as powerful as this.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "study" / "protocol.md"
MARK = "<!-- power -->"
CASES, DISAGREE = 24, 0.4  # cases per person, and how often they and the model disagree
BASE = 0.55  # right without an explanation
SD_PERSON, SD_CASE = 0.6, 0.6
SIZES = (40, 60, 80, 100, 120, 160, 200, 300)
EFFECTS = (0.05, 0.08, 0.10, 0.15)
ALPHA = 0.05 / 4


def shares(rng: np.random.Generator, p: float, n: int, cases: np.ndarray) -> np.ndarray:
    """Per study (row) and participant: the share of disagreements resolved rightly."""
    person = rng.normal(0, SD_PERSON, (len(cases), n, 1))
    # The intercept is raised so that the average over people and cases is p
    scale = np.sqrt(1 + (SD_PERSON**2 + SD_CASE**2) / 1.7**2)
    right = 1 / (1 + np.exp(-(np.log(p / (1 - p)) * scale + person + cases[:, None, :])))
    disagree = rng.uniform(size=right.shape) < DISAGREE
    disagree[..., 0] |= ~disagree.any(axis=-1)
    good = (rng.uniform(size=right.shape) < right) & disagree
    return good.sum(axis=-1) / disagree.sum(axis=-1)


def power(n: int, effect: float, studies: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng([seed, n, round(1000 * effect)])
    cases = rng.normal(0, SD_CASE, (studies, CASES))
    a, b = shares(rng, BASE, n, cases), shares(rng, BASE + effect, n, cases)
    return float((ttest_ind(a, b, axis=1, equal_var=False).pvalue < ALPHA).mean())


def table() -> str:
    rows = [
        "| People per condition | " + " | ".join(f"+{100 * e:.0f} points" for e in EFFECTS) + " |",
        "|---" * (len(EFFECTS) + 1) + "|",
    ]
    for n in SIZES:
        rows.append(f"| {n} | " + " | ".join(f"{100 * power(n, e):.0f}%" for e in EFFECTS) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="Put the table into the protocol")
    args = parser.parse_args()
    made = table()
    print(made)
    if args.write:
        before, _, after = PROTOCOL.read_text(encoding="utf-8").partition(MARK)
        if MARK in after:  # replace the last table
            after = after.partition(MARK)[2]
        PROTOCOL.write_text(f"{before}{MARK}\n{made}\n{MARK}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
