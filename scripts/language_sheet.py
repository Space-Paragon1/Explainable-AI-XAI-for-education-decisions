"""
language_sheet.py — Every text a student can read, next to the English, for a native speaker.

    python scripts/language_sheet.py            # writes outputs/language/es.csv and fr.csv

The sentences are made by the same code that writes a student's page, so the sheet shows them as
students see them. The page's own words come from ``web/src/student/words.ts`` (needs Node).
What reviewers should do is in docs/pilot/language-review.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xai_ed.config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from xai_ed.narrative import LANGUAGES, SUPPORT, Facts, template
from xai_ed.pdf import TITLES
from xai_ed.recourse import STUDENT_ACTIONS
from xai_ed.settings import Settings

COLUMNS = ["id", "where", "english", "translation", "ok", "better", "comment"]
HEARD = [f for f in FEATURE_COLUMNS if f not in STRUCTURAL_FEATURES]  # what students read about
EXAMPLE = {"study_time_min": (60.0, 180.0), "quiz_attempts": (2.0, 5.0)}  # else shares


def _step(feature: str) -> tuple[str, float, float]:
    low, high = EXAMPLE.get(feature, (0.4, 0.7))
    return (feature, low, high) if STUDENT_ACTIONS[feature][0] > 0 else (feature, high, low)


def sentences(language: str) -> dict[str, str]:
    """Each sentence a student's text can contain, by a name that is the same in all languages."""

    def say(position: int, **facts: object) -> str:
        base: dict = {"flagged": True, "helps": (), "lowers": ()}
        return template(Facts(**(base | facts)), "student", language)[position]["text"]

    out = {"open.flagged": say(0), "open.on_track": say(0, flagged=False), "close": say(-1)}
    out |= {f"strength.{f}": say(1, helps=(f,)) for f in HEARD}
    out |= {f"step.{f}": say(1, actions=(_step(f),)) for f in STUDENT_ACTIONS}
    out |= {f"one_step.{f}": say(1, lowers=(f,)) for f in HEARD}
    out |= {f"support.{s}": say(1, support=(s,)) for s in SUPPORT[language]}
    out["support.all"] = say(1, support=tuple(SUPPORT[language]))
    return out


def page_words() -> dict[str, dict[str, str]]:
    """The page's own words, by language."""
    node = shutil.which("node")
    if node is None:
        raise SystemExit("Node is needed to read the page's words. See README, Prerequisites.")
    done = subprocess.run(
        [node, str(ROOT / "web" / "scripts" / "words.mjs")], capture_output=True, text=True
    )
    if done.returncode:
        raise SystemExit(f"Could not read the page's words:\n{done.stderr}")
    words: dict[str, dict[str, str]] = json.loads(done.stdout)
    return words


def rows(language: str, words: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    """The sheet for one language, with the reviewer's columns empty."""
    parts = [
        ("Sentence about the student", sentences("en"), sentences(language)),
        ("Page", words["en"], words[language]),
        ("Title of the PDF", {"pdf.title": TITLES["en"]}, {"pdf.title": TITLES[language]}),
    ]
    out = []
    for where, english, translated in parts:
        if english.keys() != translated.keys():
            raise SystemExit(f"{language}: not the same texts as English in {where!r}.")
        out += [
            dict.fromkeys(COLUMNS, "")
            | {"id": k, "where": where, "english": english[k], "translation": translated[k]}
            for k in english
        ]
    return out


def write(folder: Path) -> list[Path]:
    words = page_words()
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for language in LANGUAGES:
        if language == "en":
            continue
        path = folder / f"{language}.csv"
        # The byte order mark tells spreadsheets that the accents are UTF-8
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            sheet = csv.DictWriter(f, COLUMNS)
            sheet.writeheader()
            sheet.writerows(rows(language, words))
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Student texts for a native speaker to check.")
    parser.add_argument("--out", type=Path, default=Settings().outputs_dir / "language")
    for path in write(parser.parse_args().out):
        print(path)


if __name__ == "__main__":
    main()
