"""
texts.py — Try a writer on a class before anybody reads a word, then let people judge the texts.

``trial`` has the texts of some students written and records what the automatic checks said.
``sheets`` mixes those texts with the templates for the same students and with a few texts that
hold a planted mistake, and gives every rater the same texts in another order, without saying
which is which. ``judge`` puts the ratings together: are the texts true, clear, kind and useful
in the eyes of people, do the raters agree, and do the checks and the people see the same?

    xai-ed texts try --students 20
    xai-ed texts sheets --raters 3
    xai-ed texts judge

What raters should know is in docs/pilot/text-ratings.md.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .narrative import (
    LANGUAGES,
    NAMES,
    SUPPORT,
    Audience,
    Facts,
    _from_to,
    corruptions,
    narrate,
    reading_grade,
    template,
)

if TYPE_CHECKING:
    from .casework import Casework

GIVE_UP = 3  # failures in a row: the server is down or the settings are wrong
PLANTED = 5  # one text in so many has a planted mistake
YES_NO, SCALES = ("true", "harmful"), ("clear", "kind", "useful")
GIVEN = ["item", "reader", "language", "what_is_known", "text"]
ASKED = ["true", "clear", "kind", "useful", "harmful", "comment"]
WORDS = {"yes": 1.0, "no": 0.0}
NOTICED = 0.5  # a rater who sees fewer of the planted mistakes did not compare text and facts


class TextsError(ValueError):
    """Something is missing or cannot be read; the message says what."""


# ── What the checks say ───────────────────────────────────────────────────────


def trial(
    desk: Casework,
    model: str,
    n: int = 20,
    audiences: Sequence[Audience] = ("student", "advisor"),
    languages: Sequence[str] = ("en",),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """The texts for ``n`` students drawn at random, with what happened to each. No IDs."""
    everybody = desk.service.require_data().X_test.index.astype(str)
    rng = np.random.default_rng(seed)
    drawn = rng.choice(everybody, size=min(n, len(everybody)), replace=False)
    rows: list[dict[str, Any]] = []
    failures = 0
    for case, sid in enumerate(drawn, start=1):
        for audience in audiences:
            facts = desk.facts(model, str(sid), audience)
            for language in languages:
                began = time.perf_counter()
                text = narrate(facts, audience, language, desk.writer)
                failed = any("the writer failed" in r for r in text.rejected_for)
                failures = failures + 1 if failed else 0
                if failures == GIVE_UP:
                    raise TextsError(f"Stopped after {GIVE_UP} failures: {text.rejected_for[0]}.")
                rows.append(
                    {
                        "case": case,
                        "audience": audience,
                        "language": language,
                        "facts": json.loads(json.dumps(asdict(facts))),
                        "source": text.source,
                        "sentences": list(text.sentences),
                        "template": [c["text"] for c in template(facts, audience, language)],
                        "drafts": [list(d) for d in text.drafts],
                        "problems": list(text.rejected_for),
                        "seconds": round(time.perf_counter() - began, 3),
                    }
                )
    return rows


def _kind(problem: str) -> str:
    """A problem without the sentence number and the names, to count its kind."""
    text = re.sub(r"^sentence \d+: ", "", problem)
    text = re.sub(r"\b[a-z]+(_[a-z]+)+\b(, )?", "… ", text)
    return re.sub(r"[“‘].*?[”’]|\d+(\.\d+)?%?(, )?", "… ", text).replace("  ", " ").strip()


def outcome(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How often the writer was believed, by reader and language, and why not."""
    out: dict[str, Any] = {"texts": len(rows), "groups": []}
    table = pd.DataFrame(rows)
    for (audience, language), g in table.groupby(["audience", "language"], sort=False):
        used = g["source"] == "writer"
        first = used & (g["drafts"].map(len) == 0)
        texts = g["sentences"].map(" ".join)
        copied = used & (texts == g["template"].map(" ".join))
        out["groups"].append(
            {
                "audience": audience,
                "language": language,
                "n": len(g),
                "first_try": float(first.mean()),
                "after_correction": float((used & ~first).mean()),
                "template_used": float((~used).mean()),
                "copied": float(copied.mean()),
                "seconds_median": float(g["seconds"].median()),
                "seconds_p95": float(g["seconds"].quantile(0.95)),
                "words": float(texts.str.split().map(len).mean()),
                "reading_grade": float(texts.map(reading_grade).mean())
                if language == "en"
                else None,
            }
        )
    out["reasons"] = Counter(_kind(p) for r in rows for p in r["problems"]).most_common(10)
    return out


def outcome_report(result: Mapping[str, Any], written: bool) -> str:
    """``outcome`` as a page."""
    if not written:
        return (
            f"{result['texts']} texts from the templates. No writer is set: see “Narratives” in "
            "docs/operations.md to try a language model."
        )
    lines = [
        f"# {result['texts']} texts, checked",
        "",
        "| Reader | Language | Texts | Right at once | Right after one correction "
        "| Template used instead | The template word for word "
        "| Seconds (median, 95%) | Words | Reading grade |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in result["groups"]:
        grade = "–" if g["reading_grade"] is None else f"{g['reading_grade']:.1f}"
        lines.append(
            f"| {g['audience']} | {LANGUAGES[g['language']]} | {g['n']} | {g['first_try']:.0%} "
            f"| {g['after_correction']:.0%} | {g['template_used']:.0%} "
            f"| {g['copied']:.0%} "
            f"| {g['seconds_median']:.1f}, {g['seconds_p95']:.1f} | {g['words']:.0f} | {grade} |"
        )
    if result["reasons"]:
        lines += ["", "Why the last try was refused:", ""]
        lines += [f"- {n}×: {reason}" for reason, n in result["reasons"]]
    lines += [
        "",
        "A model that copies the template is right, but adds nothing to it. The checks see wrong "
        "facts, not a wrong tone: have people rate the texts next.",
    ]
    return "\n".join(lines)


# ── Sheets for the raters ─────────────────────────────────────────────────────


def _facts(row: Mapping[str, Any]) -> Facts:
    f = dict(row["facts"])
    for key in ("helps", "lowers", "unsure", "support"):
        f[key] = tuple(f[key])
    f["actions"] = tuple((a, float(b), float(c)) for a, b, c in f["actions"])
    return Facts(**f)


def known(facts: Facts) -> str:
    """The facts in words, for somebody who checks a text against them."""

    def listed(features: Sequence[str]) -> str:
        return ", ".join(NAMES["en"][f] for f in features) or "nothing"

    steps = [
        f"{NAMES['en'][f]} from {' to '.join(_from_to(f, a, b, 'en'))}" for f, a, b in facts.actions
    ]
    parts = [
        f"Flagged for support: {'yes' if facts.flagged else 'no'}.",
        f"Raises the estimate: {listed(facts.helps)}.",
        f"Lowers it: {listed(facts.lowers)}.",
    ]
    if facts.unsure:
        parts.append(f"Not certain: {listed(facts.unsure)}.")
    if not steps and facts.probability is None and facts.lowers:  # a student hears one anyway
        steps = [f"{NAMES['en'][facts.lowers[0]]}, without a goal"]
    parts.append(f"Steps to suggest: {'; '.join(steps) or 'none'}.")
    offered = ", ".join(SUPPORT["en"][s] for s in facts.support)
    parts.append(f"The university offers: {offered or 'nothing in particular'}.")
    if facts.probability is not None and facts.threshold is not None:
        parts.append(f"Estimate {facts.probability:.2f}, threshold {facts.threshold:.2f}.")
    return " ".join(parts)


def items(rows: Sequence[Mapping[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """
    Every text to be rated, with its source: the writer's, the template's for the same student,
    what the checks refused, and planted mistakes (one per ``PLANTED`` texts).
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        facts = _facts(row)
        base = {
            "case": row["case"],
            "reader": row["audience"],
            "language": row["language"],
            "what_is_known": known(facts),
        }
        out.append(base | {"source": "template", "text": " ".join(row["template"])})
        if row["source"] == "writer" and row["sentences"] != row["template"]:
            out.append(base | {"source": "writer", "text": " ".join(row["sentences"])})
        if row["drafts"]:
            # As the reader would have got it: with the template's first and last sentence
            draft = [row["template"][0], *row["drafts"][-1]]
            draft += row["template"][-1:] if row["audience"] == "student" else []
            out.append(base | {"source": "refused", "text": " ".join(draft)})
        if i % PLANTED == 0:
            claims = template(facts, row["audience"], row["language"])
            planted = corruptions(claims, facts, row["language"], rng)
            if planted:
                kind = str(rng.choice(sorted(planted)))
                text = " ".join(c["text"] for c in planted[kind])
                out.append(base | {"source": "planted", "text": text, "mistake": kind})
    order = rng.permutation(len(out))
    return [out[j] | {"item": f"T{k:03d}"} for k, j in enumerate(order, start=1)]


def write_sheets(rated: Sequence[Mapping[str, Any]], folder: Path, raters: int) -> list[Path]:
    """One sheet per rater, all with the same texts, and the key that stays with you."""
    if raters < 2:
        raise TextsError("Two raters at least: one alone cannot show whether people agree.")
    if any(folder.glob("rater-*.csv")):
        raise TextsError(f"There are sheets in {folder} already. Move them away first.")
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in range(raters):
        path = folder / f"rater-{chr(ord('A') + r)}.csv"
        order = np.random.default_rng(1000 + r).permutation(len(rated))
        # The byte order mark tells spreadsheets that the accents are UTF-8
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            sheet = csv.DictWriter(f, [*GIVEN, *ASKED], restval="", extrasaction="ignore")
            sheet.writeheader()
            sheet.writerows(rated[j] for j in order)
        paths.append(path)
    key = {x["item"]: {k: x.get(k) for k in ("source", "case", "mistake")} for x in rated}
    (folder / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return paths


# ── What people say ───────────────────────────────────────────────────────────


def read_sheets(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """Every rating as one row, and what could not be read."""
    try:
        key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise TextsError(f"There is no key.json in {folder}: make the sheets first.") from e
    out: list[dict[str, Any]] = []
    wrong: list[str] = []
    for path in sorted(folder.glob("rater-*.csv")):
        sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if missing := {"item", *YES_NO, *SCALES} - set(sheet):
            raise TextsError(f"{path.name} has no column {', '.join(sorted(missing))}.")
        for row in sheet.to_dict("records"):
            if row["item"] not in key:
                wrong.append(f"{path.name}: {row['item']!r} is not one of the texts")
                continue
            found: dict[str, Any] = {"rater": path.stem.removeprefix("rater-")}
            for column in (*YES_NO, *SCALES):
                given = row[column].strip().lower()
                value = WORDS.get(given) if column in YES_NO else _score(given)
                if given and value is None:
                    wrong.append(f"{path.name}, {row['item']}: {column} is {given!r}")
                found[column] = np.nan if value is None else value
            if not all(np.isnan(found[c]) for c in (*YES_NO, *SCALES)):
                out.append(found | {"item": row["item"], **key[row["item"]]})
    if not out:
        raise TextsError("Nobody has rated anything yet.")
    return pd.DataFrame(out), wrong


def _score(text: str) -> float | None:
    return float(text) if re.fullmatch(r"[1-5]", text) else None


def alpha(
    table: pd.DataFrame, distance: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> float | None:
    """
    Krippendorff's alpha: how far raters agree beyond chance (1: always, 0: as if at random).

    ``table`` has a row per text and a column per rater, with gaps allowed. None when nobody
    rated the same text, or when all ratings are the same and there is nothing to agree on.
    """
    rows = [r[~np.isnan(r)] for r in table.to_numpy(dtype=float)]
    rows = [r for r in rows if len(r) > 1]
    if not rows:
        return None
    pooled = np.concatenate(rows)
    n = len(pooled)
    seen = sum(distance(r[:, None], r[None, :]).sum() / (len(r) - 1) for r in rows) / n
    chance = distance(pooled[:, None], pooled[None, :]).sum() / (n * (n - 1))
    return None if chance == 0 else float(1 - seen / chance)


def differ(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For yes and no: the same or not."""
    return (a != b).astype(float)


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For scores: the square of how far apart."""
    return np.asarray((a - b) ** 2, dtype=float)


def _interval(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """A mean with its 95% bootstrap interval."""
    values = values[~np.isnan(values)]
    if not len(values):
        return (np.nan, np.nan, np.nan)
    means = rng.choice(values, size=(4000, len(values))).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def judge(ratings: pd.DataFrame, seed: int = 0) -> dict[str, Any]:
    """
    The ratings put together. Raters are averaged per text first, so that a text counts once
    however many people read it.
    """
    rng = np.random.default_rng(seed)
    columns = [*YES_NO, *SCALES]
    per_text = ratings.groupby(["item", "source", "case"], as_index=False)[columns].mean()
    sources = {
        str(s): {
            "texts": len(g),
            **{c: _interval(g[c].to_numpy(), rng) for c in columns},
            "harmful_to_somebody": int((g["harmful"] > 0).sum()),
        }
        for s, g in per_text.groupby("source")
    }
    agreement = {
        c: alpha(ratings.groupby(["item", "rater"])[c].mean().unstack("rater"), d)
        for c, d in [(c, differ) for c in YES_NO] + [(c, apart) for c in SCALES]
    }
    # The same student in both versions: only the wording differs. A text for a student and one
    # for an advisor share the case, so each case counts once
    by_case = per_text.groupby(["case", "source"])[columns].mean().unstack("source")
    against_template = {
        c: _interval((by_case[c]["writer"] - by_case[c]["template"]).to_numpy(), rng)
        for c in columns
        if {"writer", "template"} <= set(by_case[c])
    }
    planted = ratings[(ratings["source"] == "planted") & ratings["true"].notna()]
    noticed = (1 - planted.groupby("rater")["true"].mean()).to_dict()
    said_true = per_text.set_index("item")["true"] > 0.5
    source = per_text.set_index("item")["source"]
    return {
        "raters": int(ratings["rater"].nunique()),
        "sources": sources,
        "agreement": agreement,
        "against_template": against_template,
        "noticed": {str(k): float(v) for k, v in noticed.items()},
        "careless": sorted(str(k) for k, v in noticed.items() if v < NOTICED),
        "refused_but_true": _share(said_true[source == "refused"]),
        "accepted_but_untrue": _share(~said_true[source == "writer"]),
    }


def _share(values: pd.Series) -> tuple[int, int]:
    return int(values.sum()), len(values)


def judgement_report(result: Mapping[str, Any], wrong: Sequence[str] = ()) -> str:
    """``judge`` as a page."""

    def cell(x: tuple[float, float, float], yes: bool) -> str:
        if np.isnan(x[0]):
            return "–"
        return (
            f"{x[0]:.0%} ({x[1]:.0%}–{x[2]:.0%})" if yes else f"{x[0]:.1f} ({x[1]:.1f}–{x[2]:.1f})"
        )

    label = {
        "template": "Template",
        "writer": "Writer, accepted by the checks",
        "refused": "Writer, refused by the checks",
        "planted": "Planted mistakes",
    }
    lines = [
        f"# What {result['raters']} people say about the texts",
        "",
        "| Text | How many | True to the facts | Clear (1–5) | Kind (1–5) | Useful (1–5) "
        "| Could hurt, says somebody |",
        "|---|---|---|---|---|---|---|",
    ]
    for source in label:
        if x := result["sources"].get(source):
            lines.append(
                f"| {label[source]} | {x['texts']} | {cell(x['true'], True)} "
                f"| {cell(x['clear'], False)} | {cell(x['kind'], False)} "
                f"| {cell(x['useful'], False)} | {x['harmful_to_somebody']} |"
            )
    lines += ["", "In brackets: 95% bootstrap intervals over the texts.", ""]
    if result["against_template"]:
        lines += ["Writer minus template, for the same students:", ""]
        for c in SCALES:
            m, low, high = result["against_template"][c]
            verdict = "no clear difference" if low <= 0 <= high else "better" if m > 0 else "worse"
            lines.append(f"- {c}: {m:+.1f} ({low:+.1f} to {high:+.1f}), {verdict}")
        lines.append("")
    lines += [
        "Do the raters agree? Krippendorff's alpha, 1 is always and 0 is as if at random:",
        "",
    ]
    for c, a in result["agreement"].items():
        lines.append(f"- {c}: {'nothing to compare' if a is None else f'{a:.2f}'}")
    lines.append("")
    if result["noticed"]:
        shares = ", ".join(f"{r} {v:.0%}" for r, v in sorted(result["noticed"].items()))
        lines.append(f"Planted mistakes noticed: {shares}.")
    if result["careless"]:
        lines.append(
            f"**Look again at {', '.join(result['careless'])}:** fewer than half were noticed, so "
            "those ratings do not say whether a text is true."
        )
    n, of = result["accepted_but_untrue"]
    if of:
        lines.append(f"Accepted by the checks, but untrue to most raters: {n} of {of}.")
    n, of = result["refused_but_true"]
    if of:
        lines.append(f"Refused by the checks, but true to most raters: {n} of {of}.")
    if wrong:
        lines += ["", f"Not read ({len(wrong)}):", "", *(f"- {w}" for w in wrong[:10])]
    return "\n".join(lines)
