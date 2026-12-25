"""
study_power.py — How many people the study in docs/study/protocol.md needs.

    python scripts/study_power.py            # print the tables (about two minutes)
    python scripts/study_power.py --write    # and put them into the protocol

The first table is about H1 and simulates the primary measure: among the cases in which a participant's first decision and the
model disagree, how often the final decision is right. Participants and cases differ (random
intercepts on the logit scale). Each of the four explanations is compared with none on the
participants' shares, at α = 0.05 / 4. That is Holm's strictest step, so the real test is at
least as powerful as this.

The second is about H2 and H3, which rest on fewer answers: only the eight cases in which the
model is wrong, and only where the first decision went against it. Whole studies are made up and
analysed with the protocol's own model (``xai_ed.study_analysis``). In them, bars alone make
people follow wrong flags more often, and ranges undo that. Without any difference, the same
analysis shows how often it raises a false alarm.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

from xai_ed.study_analysis import fit, simulate

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "study" / "protocol.md"
MARK, MARK_WRONG = "<!-- power -->", "<!-- power-wrong -->"
CASES, DISAGREE = 24, 0.4  # cases per person, and how often they and the model disagree
BASE = 0.55  # right without an explanation
SD_PERSON, SD_CASE = 0.6, 0.6
SIZES = (40, 60, 80, 100, 120, 160, 200, 300)
EFFECTS = (0.05, 0.08, 0.10, 0.15)
ALPHA = 0.05 / 4
WRONG_SIZES, WRONG_EFFECTS, WRONG_STUDIES = (60, 100, 150, 200, 300), (0.10, 0.15, 0.0), 400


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


def follows_wrong(job: tuple[int, float, int]) -> tuple[float, float]:
    """The p-values of H2 and H3 in one made-up study."""
    n, effect, seed = job
    rng = np.random.default_rng([seed, n, round(1000 * effect)])
    _, d = simulate(n, {"none": (0, 0), "bars": (0, -effect), "ranges": (0, 0)}, rng)
    d = d[(d["model"] != d["truth"]) & (d["first"] != d["model"])]
    found = fit(d["final"] == d["model"], d["person"], d["case"], d["condition"])
    return found.compare("bars", "none")["p"], found.compare("ranges", "bars")["p"]


def wrong_table() -> str:
    jobs = list(product(WRONG_SIZES, WRONG_EFFECTS, range(WRONG_STUDIES)))
    with ProcessPoolExecutor(6) as pool:
        p = np.array(list(pool.map(follows_wrong, jobs, chunksize=50)))
    hits = (p < 0.05).reshape(len(WRONG_SIZES), len(WRONG_EFFECTS), WRONG_STUDIES, 2).mean(axis=2)
    rows = [
        "| People per condition | "
        + " | ".join(f"{h}, {100 * e:.0f} points" for e in WRONG_EFFECTS if e for h in ("H2", "H3"))
        + " | False alarms |",
        "|---" * (2 * len(WRONG_EFFECTS)) + "|",
    ]
    for n, row in zip(WRONG_SIZES, hits, strict=True):
        cells = [f"{100 * share:.0f}%" for share in row[:-1].ravel()]
        rows.append(f"| {n} | {' | '.join(cells)} | {100 * row[-1].mean():.1f}% |")
    return "\n".join(rows)


def put(text: str, mark: str, made: str) -> str:
    """``text`` with ``made`` between the two marks."""
    before, _, rest = text.partition(mark)
    old, found, after = rest.partition(mark)
    return f"{before}{mark}\n{made}\n{mark}{after if found else old}"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="Put the tables into the protocol")
    args = parser.parse_args()
    made, wrong = table(), wrong_table()
    print(made, wrong, sep="\n\n")
    if args.write:
        text = PROTOCOL.read_text(encoding="utf-8")
        PROTOCOL.write_text(put(put(text, MARK, made), MARK_WRONG, wrong), encoding="utf-8")


if __name__ == "__main__":
    main()
