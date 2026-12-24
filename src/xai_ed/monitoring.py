"""
monitoring.py — Is the model still right about the students it now sees?

``check_batch`` compares a new class with the students the model was trained on:

* **who they are** — the population stability index (PSI) of every feature, and how often it
  is not recorded;
* **why they are flagged** — each feature's share of the explanations;
* once outcomes are known, **whether it is right** — calibration, discrimination and the
  share of at-risk students missed, overall and per group.

Two random classes never look exactly alike, so each measure is compared with what chance does
to a class of this size: a change is reported only when it is both large and more than chance.
``verdict`` turns the findings into one of three answers, and every check is kept in a history
file, so a slow drift is seen as well as a jump.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.metrics import roc_auc_score

from .config import FEATURE_COLUMNS
from .equity import MIN_GROUP

BINS = 10
PSI_WATCH, PSI_ALARM = 0.10, 0.25  # the usual limits
MISSING_LIMIT = 0.10  # change in the share not recorded
SHARE_LIMIT = 0.10  # change in a feature's share of the explanations
CALIBRATION_LIMIT = 0.05
AUC_LIMIT = 0.05
MISSED_LIMIT = 0.10
ALPHA = 0.01  # shared out over all the features
VERDICTS = {
    "ok": "No change that matters",
    "watch": "Something has changed: look at it, and check again with the next class",
    "retrain": "The model is no longer right about these students: retrain before using it",
}


def psi(reference: np.ndarray, new: np.ndarray, bins: int = BINS) -> tuple[float, float]:
    """
    Population stability index over the reference's quantile bins (missing values are left to
    their own check), and the size chance alone exceeds with probability ``ALPHA`` split over
    the features: for two samples of one population, PSI is about (1/n + 1/m)·χ².
    """
    a, b = reference[~np.isnan(reference)], new[~np.isnan(new)]
    if not len(a) or not len(b):
        return float("nan"), float("nan")
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    counts = [
        np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1)
        for v in (a, b)
    ]
    p, q = ((c + 0.5) / (c.sum() + 0.5 * len(c)) for c in counts)
    size = float(((p - q) * np.log(p / q)).sum())
    chance = (1 / len(a) + 1 / len(b)) * chi2.ppf(1 - ALPHA / len(FEATURE_COLUMNS), len(edges))
    return size, float(chance)


def _shares(phi: np.ndarray) -> np.ndarray:
    size = np.abs(phi).mean(axis=0)
    return np.asarray(size / size.sum())


def _level(change: float, limit: float, chance: float, alarm: float | None = None) -> str:
    if not np.isfinite(change) or abs(change) <= max(limit, chance):
        return "ok"
    return "alarm" if alarm is not None and abs(change) > max(alarm, chance) else "watch"


def check_batch(
    model: Any,
    X_train: pd.DataFrame,
    X_new: pd.DataFrame,
    explain: Any = None,
    y_new: pd.Series | None = None,
    groups: pd.DataFrame | None = None,
    expected: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Compare ``X_new`` with ``X_train``. ``explain`` maps a frame to SHAP values; ``expected``
    holds the test results the model was accepted with (``roc_auc``, ``at_risk_recall``).
    """
    if not len(X_new):
        raise ValueError("There are no students to check.")
    z = float(norm.ppf(1 - ALPHA / 2 / len(FEATURE_COLUMNS)))
    n = len(X_new)
    p_new = model.predict_proba(X_new[FEATURE_COLUMNS])[:, 1]
    flagged = p_new < model.threshold_
    features: dict[str, Any] = {}
    for f in FEATURE_COLUMNS:
        a, b = X_train[f].to_numpy(float), X_new[f].to_numpy(float)
        size, chance = psi(a, b)
        gone = float(np.isnan(b).mean() - np.isnan(a).mean())
        pooled = float(np.isnan(np.r_[a, b]).mean())
        spread = z * np.sqrt(pooled * (1 - pooled) * (1 / len(a) + 1 / n))
        features[f] = {
            "psi": size,
            "psi_by_chance": chance,
            "level": _level(size, PSI_WATCH, chance, PSI_ALARM),
            "median_before": float(np.nanmedian(a)),
            "median_now": float(np.nanmedian(b)) if not np.isnan(b).all() else None,
            "missing_change": gone,
            "missing_level": _level(gone, MISSING_LIMIT, spread),
        }
    p_train = model.predict_proba(X_train[FEATURE_COLUMNS])[:, 1]
    result: dict[str, Any] = {
        "n": n,
        "features": features,
        "flag_rate": {
            "before": float((p_train < model.threshold_).mean()),
            "now": float(flagged.mean()),
        },
        "explanations": _explanations(explain, X_train, X_new, z) if explain else None,
        "outcomes": _outcomes(y_new, p_new, flagged, expected or {}) if y_new is not None else None,
        "groups": _groups(groups, flagged, y_new),
    }
    result["findings"] = _findings(result)
    result["verdict"] = verdict(result)
    return result


def _explanations(explain: Any, X_train: pd.DataFrame, X_new: pd.DataFrame, z: float) -> dict:
    """How much of the explanations each feature takes up, before and now."""
    sample = X_train if len(X_train) <= 1000 else X_train.sample(1000, random_state=0)
    before, now = np.asarray(explain(sample)), np.asarray(explain(X_new))
    a, b = _shares(before), _shares(now)
    rng = np.random.default_rng(0)
    boot = np.array(
        [
            _shares(now[rng.integers(0, len(now), len(now))])
            - _shares(before[rng.integers(0, len(before), len(before))])
            for _ in range(200)
        ]
    )
    chance = z * boot.std(axis=0)
    return {
        f: {
            "before": float(a[j]),
            "now": float(b[j]),
            "level": _level(float(b[j] - a[j]), SHARE_LIMIT, float(chance[j])),
        }
        for j, f in enumerate(FEATURE_COLUMNS)
    }


def _outcomes(
    y_new: pd.Series, p: np.ndarray, flagged: np.ndarray, expected: dict[str, float]
) -> dict[str, Any]:
    """Is it still right? Each measure with the distance that chance does not explain."""
    y = np.asarray(y_new, dtype=int)
    error = float(p.mean() - y.mean())
    out: dict[str, Any] = {
        "calibration_error": error,
        "calibration_level": _level(
            error, CALIBRATION_LIMIT, 2.58 * float(np.sqrt((p * (1 - p)).sum()) / len(y)), 0.10
        ),
    }
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if min(pos, neg) >= MIN_GROUP:
        auc = float(roc_auc_score(y, p))
        spread = 2.58 * float(np.sqrt(auc * (1 - auc) / min(pos, neg)))
        fell = expected.get("roc_auc", auc) - auc
        missed = float(1 - flagged[y == 0].mean())
        more = missed - (1 - expected["at_risk_recall"]) if "at_risk_recall" in expected else 0.0
        out |= {
            "roc_auc": auc,
            "roc_auc_level": _level(max(fell, 0), AUC_LIMIT, spread, 2 * AUC_LIMIT),
            "missed": missed,
            "needless": float(flagged[y == 1].mean()),
            "missed_level": _level(
                max(more, 0), MISSED_LIMIT, 2.58 * float(np.sqrt(missed * (1 - missed) / neg)), 0.20
            ),
        }
    return out


def _groups(
    groups: pd.DataFrame | None, flagged: np.ndarray, y_new: pd.Series | None
) -> dict[str, Any]:
    """Flag rate and, with outcomes, missed students per group of at least ``MIN_GROUP``."""
    if groups is None:
        return {}
    y = None if y_new is None else np.asarray(y_new, dtype=int)
    out: dict[str, Any] = {}
    for axis in groups:
        for g in sorted(groups[axis].dropna().unique(), key=str):
            own = (groups[axis] == g).to_numpy()
            if own.sum() < MIN_GROUP:
                continue
            row = {"axis": axis, "n": int(own.sum()), "flag_rate": float(flagged[own].mean())}
            if y is not None and (own & (y == 0)).sum() >= MIN_GROUP:
                row["missed"] = float(1 - flagged[own & (y == 0)].mean())
            out[str(g)] = row
    return out


def _findings(result: dict[str, Any]) -> list[dict[str, str]]:
    """Everything that is not "ok", in words."""
    out = []
    for f, r in result["features"].items():
        if r["level"] != "ok":
            text = f"{f} is distributed differently (PSI {r['psi']:.2f})"
            out.append({"about": f, "level": r["level"], "text": text})
        if r["missing_level"] != "ok":
            text = f"{f} is not recorded {100 * r['missing_change']:+.0f} points more often"
            out.append({"about": f, "level": r["missing_level"], "text": text})
    for f, r in (result["explanations"] or {}).items():
        if r["level"] != "ok":
            text = f"{f} makes up {r['now']:.0%} of the explanations, before {r['before']:.0%}"
            out.append({"about": f, "level": r["level"], "text": text})
    o = result["outcomes"] or {}
    if o.get("calibration_level", "ok") != "ok":
        more = "too hopeful" if o["calibration_error"] > 0 else "too gloomy"
        text = f"predictions are {more} by {100 * abs(o['calibration_error']):.0f} points"
        out.append({"about": "calibration", "level": o["calibration_level"], "text": text})
    if o.get("roc_auc_level", "ok") != "ok":
        text = f"ROC-AUC has fallen to {o['roc_auc']:.2f}"
        out.append({"about": "roc_auc", "level": o["roc_auc_level"], "text": text})
    if o.get("missed_level", "ok") != "ok":
        text = f"{o['missed']:.0%} of the at-risk students were not flagged"
        out.append({"about": "missed", "level": o["missed_level"], "text": text})
    return out


def verdict(result: dict[str, Any]) -> str:
    """
    The retraining policy. ``retrain``: with outcomes, when the model is clearly wrong; without
    them, when three or more features have changed beyond the alarm limit. ``watch``: anything
    else worth a look.
    """
    alarms = [f for f in result["findings"] if f["level"] == "alarm"]
    wrong = any(f["about"] in ("calibration", "roc_auc", "missed") for f in alarms)
    if wrong or (result["outcomes"] is None and len(alarms) >= 3):
        return "retrain"
    return "watch" if result["findings"] else "ok"


# ── History ───────────────────────────────────────────────────────────────────


def record(result: dict[str, Any], path: str | Path, label: str, model: str) -> dict[str, Any]:
    """Add a check to the history file (one JSON object per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": label,
        "model": model,
        **result,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def history(path: str | Path) -> list[dict[str, Any]]:
    """Every check so far, oldest first."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
