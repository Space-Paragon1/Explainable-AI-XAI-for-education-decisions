"""
pdf.py — One page to hand over: about a student, or about a class.

Drawn with matplotlib, so nothing else has to be installed. A student's page in the
``student`` version holds only what the student view shows; the ``advisor`` version adds the
estimate and its reasons. The class page names nobody.
"""

from __future__ import annotations

import io
import textwrap
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .narrative import Narrative
from .translator import FRIENDLY_NAMES, describe_value

A4 = (8.27, 11.69)
TITLES = {
    "en": "Your learning summary",
    "es": "Tu resumen de aprendizaje",
    "fr": "Votre bilan d'apprentissage",
}
INK, MUTED, RAISES, LOWERS = "#1d1d1f", "#5f6368", "#257de0", "#c2571a"


def _page(title: str, subtitle: str) -> tuple[Figure, float]:
    fig = plt.figure(figsize=A4)
    fig.text(0.09, 0.94, title, fontsize=18, color=INK, weight="bold", va="top")
    fig.text(0.09, 0.908, subtitle, fontsize=10, color=MUTED, va="top")
    return fig, 0.87


def _write(
    fig: Figure, y: float, text: str, size: float = 11, color: str = INK, gap: float = 0.012
) -> float:
    """Wrapped text from ``y`` downward; returns where the next block may start."""
    lines = textwrap.wrap(text, width=int(1000 / size))
    fig.text(0.09, y, "\n".join(lines), fontsize=size, color=color, va="top", linespacing=1.5)
    return y - 0.0021 * size * len(lines) - gap


def _heading(fig: Figure, y: float, text: str) -> float:
    fig.text(0.09, y, text, fontsize=12.5, color=INK, weight="bold", va="top")
    return y - 0.03


def _save(fig: Figure, title: str) -> bytes:
    out = io.BytesIO()
    with PdfPages(out, metadata={"Title": title, "CreationDate": None}) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out.getvalue()


def student_pdf(
    student_id: str,
    narrative: Narrative,
    audience: str,
    values: Mapping[str, Any],
    shap: Sequence[float] | np.ndarray | None = None,
    features: Sequence[str] = (),
    prediction: Mapping[str, Any] | None = None,
    day: date | None = None,
    language: str = "en",
) -> bytes:
    """One student's page. ``shap`` and ``prediction`` are drawn for advisors only."""
    day = day or date.today()
    title = TITLES[language] if audience == "student" else "Support brief"
    fig, y = _page(title, f"{student_id} · {day.isoformat()}")
    for sentence in narrative.sentences:
        y = _write(fig, y, sentence)
    if audience == "advisor" and shap is not None and prediction is not None:
        y = _heading(fig, y - 0.012, "What the estimate rests on")
        order = np.argsort(np.abs(np.asarray(shap)))[-7:]
        ax = fig.add_axes((0.36, y - 0.25, 0.55, 0.24))
        size = np.asarray(shap, dtype=float)[order]
        ax.barh(
            range(len(order)), size, color=[RAISES if v > 0 else LOWERS for v in size], height=0.6
        )
        labels = [
            f"{FRIENDLY_NAMES[features[i]]}: "
            f"{describe_value(features[i], float('nan') if values[features[i]] is None else float(values[features[i]]))}"
            for i in order
        ]
        ax.set_yticks(range(len(order)), labels, fontsize=9, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("lowers the estimate  ←  log-odds of mastery  →  raises it", fontsize=9)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        y -= 0.33
        band = prediction.get("conformal") or {}
        if band.get("refer_to_human"):
            y = _write(
                fig, y, "The model cannot tell this student's outcome. A person should decide."
            )
        y = _write(
            fig,
            y,
            "An estimate from course records, not a judgement. It may not be used to grade, admit, "
            "place or discipline a student.",
            size=9,
            color=MUTED,
        )
    return _save(fig, title)


def class_pdf(
    title: str,
    p_mastery: np.ndarray,
    threshold: float,
    groups: pd.DataFrame | None = None,
    findings: Sequence[Mapping[str, str]] = (),
    model: str = "",
    min_group: int = 10,
    day: date | None = None,
) -> bytes:
    """A class: how many are flagged, how the estimates spread, and flag rates by group."""
    day = day or date.today()
    p = np.asarray(p_mastery, dtype=float)
    flagged = p < threshold
    fig, y = _page(title, f"{len(p)} students · model {model} · {day.isoformat()}")
    y = _write(
        fig,
        y,
        f"{int(flagged.sum())} of {len(p)} students ({flagged.mean():.0%}) are flagged for support. "
        f"The model expects {p.mean():.0%} of the class to reach mastery.",
    )
    y = _heading(fig, y - 0.01, "Estimated probability of mastery")
    ax = fig.add_axes((0.12, y - 0.21, 0.78, 0.19))
    edges = [i / 20 for i in range(21)]
    ax.hist(p[flagged], bins=edges, color=LOWERS, label="flagged", rwidth=0.9)
    ax.hist(p[~flagged], bins=edges, color=RAISES, label="not flagged", rwidth=0.9)
    ax.set_ylabel("students", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.tick_params(labelsize=8, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    y -= 0.27
    if groups is not None and len(groups.columns):
        y = _heading(fig, y, f"Flagged, by group (groups under {min_group} are left out)")
        for axis in groups:
            for g in sorted(groups[axis].dropna().unique(), key=str):
                own = np.flatnonzero(groups[axis] == g)
                if len(own) >= min_group:
                    y = _write(
                        fig, y, f"{g}: {flagged[own].mean():.0%} of {len(own)}", size=10, gap=0.001
                    )
    y = _heading(fig, y - 0.01, "Has the class changed since the model was trained?")
    if not findings:
        y = _write(fig, y, "No change that matters.", size=10)
    for f in list(findings)[:8]:
        y = _write(fig, y, f"• {f['text']}", size=10)
    return _save(fig, title)
