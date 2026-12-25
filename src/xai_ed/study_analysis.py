"""
study_analysis.py — The analysis in docs/study/protocol.md, written before there are any data.

Every measure is a yes or no per person and case. ``fit`` models it as the protocol says: a
logistic regression with one level per condition and random intercepts for person and case, by
maximum likelihood with the Laplace approximation (what R's ``glmer`` does). Nobody sees a case
twice, so the answers form a grid of people and cases, and both kinds of intercept can be solved
for without a large matrix.

``simulate`` makes up answers with a known effect. ``scripts/study_power.py`` uses it to test
this whole file: how often it finds an effect that is there, and one that is not.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .study import CONDITIONS, KINDS

LEVEL = 0.95
MIN_PEOPLE = 10  # nothing is reported about fewer people than this
SMALLEST_SD = np.log(0.02)  # an intercept that varies less than this does not vary
LARGEST_SD = np.log(5.0)
# Uncertain reasons can point to one kind of mistake and away from the other
SPLIT = ("over_reliance_missed", "over_reliance_needless")


# ── The model ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Fit:
    """Log-odds per condition with their covariance, and how much people and cases differ."""

    conditions: tuple[str, ...]
    level: np.ndarray
    covariance: np.ndarray
    sd_person: float
    sd_case: float
    n: int  # answers
    people: dict[str, int]

    def share(self, condition: str) -> float:
        """The share of yes for an average over people and cases, not for the average person."""
        return float(_average(self.level[self.conditions.index(condition)], self._spread())[0])

    def _spread(self) -> float:
        return float(np.hypot(self.sd_person, self.sd_case))

    def compare(self, a: str, b: str) -> dict[str, Any]:
        """``a`` against ``b``: the difference in points, the odds ratio, and a two-sided test."""
        i, j = self.conditions.index(a), self.conditions.index(b)
        gap = float(self.level[i] - self.level[j])
        v = self.covariance
        se = float(np.sqrt(max(v[i, i] + v[j, j] - 2 * v[i, j], 1e-12)))
        z = float(norm.ppf(0.5 + LEVEL / 2))
        (pa, da), (pb, db) = (_average(self.level[k], self._spread()) for k in (i, j))
        se_points = float(
            np.sqrt(max(da**2 * v[i, i] + db**2 * v[j, j] - 2 * da * db * v[i, j], 0))
        )
        points = pa - pb
        return {
            "condition": a,
            "against": b,
            "points": points,
            "points_low": points - z * se_points,
            "points_high": points + z * se_points,
            "odds_ratio": float(np.exp(gap)),
            "odds_ratio_low": float(np.exp(gap - z * se)),
            "odds_ratio_high": float(np.exp(gap + z * se)),
            "p": float(2 * norm.sf(abs(gap) / se)),
        }


_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(31)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def _average(level: float, spread: float) -> tuple[float, float]:
    """The mean of the logistic over a normal spread around ``level``, and its slope."""
    p = _sigmoid(level + spread * _NODES)
    return float(_WEIGHTS @ p), float(_WEIGHTS @ (p * (1 - p)))


def _loss(
    theta: np.ndarray, y: np.ndarray, seen: np.ndarray, group: np.ndarray, start: list[np.ndarray]
) -> float:
    """
    Minus the Laplace log-likelihood. ``y`` and ``seen`` are people × cases. ``start`` holds the
    intercepts found last time, from which the next search sets out.
    """
    fixed = theta[:-2][group][:, None]
    sp, sc = np.exp(theta[-2:])
    u, v = start

    def inner(u: np.ndarray, v: np.ndarray) -> tuple[float, np.ndarray]:
        eta = fixed + sp * u[:, None] + sc * v[None, :]
        # log(1 + e^x) without overflow
        fit = float((seen * (y * eta - np.logaddexp(0, eta))).sum())
        return fit - 0.5 * float(u @ u + v @ v), eta

    value, eta = inner(u, v)
    for _ in range(50):
        p = _sigmoid(eta)
        w = seen * p * (1 - p)
        r = seen * (y - p)
        gu, gv = sp * r.sum(axis=1) - u, sc * r.sum(axis=0) - v
        a = 1 + sp**2 * w.sum(axis=1)
        b = sp * sc * w
        s = np.diag(1 + sc**2 * w.sum(axis=0)) - (b.T / a) @ b
        dv = np.linalg.solve(s, gv - b.T @ (gu / a))
        du = (gu - b @ dv) / a
        step = 1.0
        while True:  # halve the step until it helps
            new, eta_new = inner(u + step * du, v + step * dv)
            if new >= value - 1e-10 or step < 1e-4:
                break
            step /= 2
        u, v, eta, gain, value = u + step * du, v + step * dv, eta_new, new - value, new
        if abs(gain) < 1e-9:
            break
    start[:] = [u, v]
    p = _sigmoid(eta)
    w = seen * p * (1 - p)
    a = 1 + sp**2 * w.sum(axis=1)
    b = sp * sc * w
    s = np.diag(1 + sc**2 * w.sum(axis=0)) - (b.T / a) @ b
    return -(value - 0.5 * float(np.log(a).sum() + np.linalg.slogdet(s)[1]))


def fit(yes: pd.Series, person: pd.Series, case: pd.Series, condition: pd.Series) -> Fit:
    """The model of ``yes`` (0 or 1), one row per person and case."""
    names = tuple(c for c in CONDITIONS if (condition == c).any())
    frame = pd.DataFrame({"yes": yes.astype(float), "person": person, "case": case})
    grid = frame.pivot(index="person", columns="case", values="yes")
    y = grid.to_numpy(float)
    seen = ~np.isnan(y)
    y = np.where(seen, y, 0.0)
    of = condition.groupby(person).first().reindex(grid.index)
    group = of.map({c: i for i, c in enumerate(names)}).to_numpy(int)

    share = np.array(
        [(y[group == i].sum() + 0.5) / (seen[group == i].sum() + 1) for i in range(len(names))]
    )
    theta = np.r_[np.log(share / (1 - share)), np.log(0.5), np.log(0.5)]
    start = [np.zeros(y.shape[0]), np.zeros(y.shape[1])]
    bounds = [(-8.0, 8.0)] * len(names) + [(SMALLEST_SD, LARGEST_SD)] * 2
    args = (y, seen.astype(float), group, start)
    best = minimize(_loss, theta, args=args, method="L-BFGS-B", bounds=bounds).x
    # An intercept that does not vary sits on the edge, where there is no curvature to use
    free = [i for i in range(len(best)) if i < len(names) or best[i] > SMALLEST_SD + 0.05]
    covariance = np.linalg.pinv(_curvature(best, free, args))[: len(names), : len(names)]
    return Fit(
        conditions=names,
        level=best[: len(names)],
        covariance=covariance,
        sd_person=float(np.exp(best[-2])),
        sd_case=float(np.exp(best[-1])),
        n=int(seen.sum()),
        people={c: int((group == i).sum()) for i, c in enumerate(names)},
    )


def _curvature(at: np.ndarray, free: Sequence[int], args: tuple[Any, ...]) -> np.ndarray:
    """The second derivatives of the loss at its minimum, by central differences."""
    h, k = 0.02, len(free)
    unit = np.eye(len(at))[list(free)] * h
    out = np.empty((k, k))
    middle = _loss(at, *args)
    for i in range(k):
        out[i, i] = (_loss(at + unit[i], *args) - 2 * middle + _loss(at - unit[i], *args)) / h**2
        for j in range(i):
            corners = [
                sign * _loss(at + a * unit[i] + b * unit[j], *args)
                for a, b, sign in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
            ]
            out[i, j] = out[j, i] = sum(corners) / (4 * h**2)
    return out


def holm(p: Sequence[float]) -> list[float]:
    """Holm's correction: the adjusted p-values, in the order given."""
    order = np.argsort(p)
    raised = np.maximum.accumulate(np.asarray(p)[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(raised, 1)
    return [float(v) for v in out]


# ── The measures ──────────────────────────────────────────────────────────────


def _outcomes(d: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Each measure as (which rows count, yes or no)."""
    against = d["first"] != d["model"]
    wrong = d["model"] != d["truth"]
    follows, right = d["final"] == d["model"], d["final"] == d["truth"]
    return {
        "appropriate_reliance": (against, right),
        "over_reliance": (against & wrong, follows),
        "under_reliance": (against & ~wrong, ~follows),
        "accuracy": (pd.Series(True, index=d.index), right),
        "over_reliance_missed": (against & wrong & ~d["model"], follows),
        "over_reliance_needless": (against & wrong & d["model"], follows),
    }


def _model(d: pd.DataFrame, measure: str) -> Fit | None:
    """The model of one measure; None when some condition has too few people for it."""
    rows, yes = _outcomes(d)[measure]
    own = d[rows]
    people = own.groupby("condition")["person"].nunique()
    if len(people) < 2 or people.min() < MIN_PEOPLE or yes[rows].nunique() < 2:
        return None
    return fit(yes[rows], own["person"], own["case"], own["condition"])


def analyse(people: pd.DataFrame, decisions: pd.DataFrame) -> dict[str, Any]:
    """
    Everything the protocol promises, for the tables of ``Study.tables``. The exclusions were
    fixed before the data came in; the counts say how many people each of them left out.
    """
    kept = people[people["excluded"] == ""]
    d = decisions[decisions["person"].isin(kept["person"])].reset_index(drop=True)
    conditions = [c for c in CONDITIONS if c in set(people["condition"])]
    out: dict[str, Any] = {
        "started": len(people),
        "kept": {c: int((kept["condition"] == c).sum()) for c in conditions},
        "excluded": people.loc[people["excluded"] != "", "excluded"].value_counts().to_dict(),
        "hypotheses": [],
        "mistakes": [],
        "measures": {},
        "groups": [],
        "others": [],
    }
    fits = {m: _model(d, m) for m in _outcomes(d)} if len(d) else {}
    main, over = fits.get("appropriate_reliance"), fits.get("over_reliance")
    if main is not None:
        shown = [main.compare(c, "none") for c in main.conditions if c != "none"]
        for row, p in zip(shown, holm([r["p"] for r in shown]), strict=True):
            out["hypotheses"].append({"name": "H1", "measure": "appropriate_reliance", **row})
            out["hypotheses"][-1]["p_holm"] = p
    for name, a, b in (("H2", "bars", "none"), ("H3", "ranges", "bars")):
        if over is not None and {a, b} <= set(over.conditions):
            row = over.compare(a, b)
            out["hypotheses"].append({"name": name, "measure": "over_reliance", **row})
        for measure in SPLIT:
            split = fits.get(measure)
            if split is not None and {a, b} <= set(split.conditions):
                out["mistakes"].append({"name": name, "measure": measure, **split.compare(a, b)})
    for measure, model in fits.items():
        rows, yes = _outcomes(d)[measure]
        out["measures"][measure] = {
            c: {
                "share": float(yes[own].mean()),
                "answers": int(own.sum()),
                "people": int(d.loc[own, "person"].nunique()),
            }
            for c in conditions
            if d.loc[own := rows & (d["condition"] == c), "person"].nunique() >= MIN_PEOPLE
        }
        if model is not None:
            out["measures"][measure]["sd"] = {"person": model.sd_person, "case": model.sd_case}
    out["others"] = _others(kept, d, conditions)
    out["groups"] = _by_group(d, conditions)
    return out


def _interval(values: pd.Series) -> dict[str, float]:
    half = float(norm.ppf(0.5 + LEVEL / 2) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": float(values.mean()), "low": values.mean() - half, "high": values.mean() + half}


def _others(kept: pd.DataFrame, d: pd.DataFrame, conditions: list[str]) -> list[dict[str, Any]]:
    """Trust calibration, time and the questionnaire: a mean per person, then per condition."""
    right = (d["final"] == d["truth"]).astype(float)
    time = np.log((d["first_seconds"] + d["final_seconds"]).clip(lower=0.1))
    per = pd.DataFrame(
        {
            "calibration_error": ((d["final_sure"] / 100 - right) ** 2).groupby(d["person"]).mean(),
            "log_seconds": time.groupby(d["person"]).mean(),
        }
    ).join(kept.set_index("person")["condition"])
    asked = [c for c in kept.columns if str(c).startswith("q")]
    if asked:
        per["questionnaire"] = kept.set_index("person")[asked].mean(axis=1)
    out = []
    for measure in per.columns.drop("condition"):
        for c in conditions:
            values = per.loc[per["condition"] == c, measure].dropna()
            if len(values) < MIN_PEOPLE:
                continue
            row: dict[str, Any] = {"measure": measure, "condition": c, **_interval(values)}
            if measure == "log_seconds":  # back to seconds: a geometric mean
                row |= {k: float(np.exp(row[k])) for k in ("mean", "low", "high")}
                row["measure"] = "seconds"
            out.append(row)
    return out


def _by_group(d: pd.DataFrame, conditions: list[str]) -> list[dict[str, Any]]:
    """The same measures by the SES of the student shown. Described, not tested."""
    out = []
    for measure, (rows, yes) in _outcomes(d).items() if len(d) else ():
        if measure in SPLIT:  # four cases each: too few to split again
            continue
        for c in conditions:
            for ses in ("Low SES", "Middle SES", "High SES"):
                own = rows & (d["condition"] == c) & (d["ses"] == ses)
                if d.loc[own, "person"].nunique() >= MIN_PEOPLE:
                    out.append(
                        {
                            "measure": measure,
                            "condition": c,
                            "ses": ses,
                            "share": float(yes[own].mean()),
                            "answers": int(own.sum()),
                        }
                    )
    return out


# ── In words ──────────────────────────────────────────────────────────────────

MEASURES = {
    "appropriate_reliance": "Right in the end, where the first decision and the software disagreed",
    "over_reliance": "Followed the software when it was wrong",
    "under_reliance": "Did not follow it when it was right",
    "accuracy": "Right in the end, all cases",
    "over_reliance_missed": "Followed the software when it had missed a student",
    "over_reliance_needless": "Followed the software when its flag was needless",
}
OTHERS = {
    "calibration_error": "Trust calibration (Brier score; lower is better)",
    "seconds": "Seconds per case",
    "questionnaire": "Questionnaire, mean answer",
}


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def report(result: Mapping[str, Any]) -> str:
    """The results as Markdown, with what was left out and why."""
    kept = result["kept"]
    lines = [
        "# Results of the study",
        "",
        f"{result['started']} people started and {sum(kept.values())} count. Left out: "
        + (", ".join(f"{n} {why}" for why, n in result["excluded"].items()) or "nobody")
        + ".",
        "",
        "## Hypotheses",
        "",
    ]
    if result["hypotheses"]:
        lines += [
            "| | Comparison | Difference in points (95%) | Odds ratio (95%) | p | p, Holm |",
            "|---|---|---|---|---|---|",
        ]
        for h in result["hypotheses"]:
            points = [f"{100 * h[k]:+.1f}" for k in ("points", "points_low", "points_high")]
            odds = [f"{h[k]:.2f}" for k in ("odds_ratio", "odds_ratio_low", "odds_ratio_high")]
            lines.append(
                f"| {h['name']} | {h['condition']} against {h['against']} | "
                f"{points[0]} ({points[1]} to {points[2]}) | {odds[0]} ({odds[1]} to {odds[2]}) | "
                f"{_p(h['p'])} | {_p(h['p_holm']) if 'p_holm' in h else ''} |"
            )
        lines += [
            "",
            "H1: right in the end, where the first decision and the software disagreed. H2 and H3: "
            "followed the software when it was wrong.",
        ]
        if result["mistakes"]:
            lines += [
                "",
                "## H2 and H3 by kind of mistake",
                "",
                "Described, not tested.",
                "",
                "| | Comparison | Mistake | Difference in points (95%) |",
                "|---|---|---|---|",
            ]
            for h in result["mistakes"]:
                points = [f"{100 * h[k]:+.1f}" for k in ("points", "points_low", "points_high")]
                kind = "missed student" if h["measure"] == SPLIT[0] else "needless flag"
                lines.append(
                    f"| {h['name']} | {h['condition']} against {h['against']} | {kind} | "
                    f"{points[0]} ({points[1]} to {points[2]}) |"
                )
    else:
        lines.append(f"Not tested: a condition has fewer than {MIN_PEOPLE} people.")
    conditions = [c for c, n in kept.items() if n >= MIN_PEOPLE]
    if conditions:
        lines += ["", "## Measures", "", f"| | {' | '.join(conditions)} |"]
        lines.append("|---" * (len(conditions) + 1) + "|")
        lines.append("| People | " + " | ".join(str(kept[c]) for c in conditions) + " |")
        for measure, text in MEASURES.items():
            own = result["measures"].get(measure, {})
            cells = [f"{own[c]['share']:.0%}" if c in own else "too few" for c in conditions]
            lines.append(f"| {text} | {' | '.join(cells)} |")
        for measure, text in OTHERS.items():
            found = {r["condition"]: r for r in result["others"] if r["measure"] == measure}
            if found:
                digits = 1 if measure == "seconds" else 2
                cells = [
                    f"{found[c]['mean']:.{digits}f}" if c in found else "not asked"
                    for c in conditions
                ]
                lines.append(f"| {text} | {' | '.join(cells)} |")
    if result["groups"]:
        lines += [
            "",
            "## By the SES of the student shown",
            "",
            "Described, not tested.",
            "",
            "| Measure | Condition | Low | Middle | High |",
            "|---|---|---|---|---|",
        ]
        table = pd.DataFrame(result["groups"])
        for key, own in table.groupby(["measure", "condition"], sort=False):
            measure, c = (str(k) for k in key)
            share = own.set_index("ses")["share"]
            cells = [
                f"{share[s]:.0%}" if s in share else "too few"
                for s in ("Low SES", "Middle SES", "High SES")
            ]
            lines.append(f"| {MEASURES[measure]} | {c} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


# ── Made-up answers ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Assumed:
    """What ``simulate`` takes for granted; the pilot has to check it."""

    right: float = 0.55  # right in the end without an explanation, where they disagreed
    disagree: float = 0.4  # how often the first decision and the software disagree
    sd_person: float = 0.6
    sd_case: float = 0.6


def simulate(
    n: int,
    effects: Mapping[str, tuple[float, float]],
    rng: np.random.Generator,
    assumed: Assumed = Assumed(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    ``n`` people per condition in ``effects``. Each effect says how much more often than
    ``assumed.right`` people are right in the end when the software is right, and when it is
    wrong (0.1: ten points).
    """
    kinds = np.repeat(list(KINDS), list(KINDS.values()))
    model = np.isin(kinds, ("right_flag", "needless"))
    truth = np.isin(kinds, ("right_flag", "missed"))
    k, spread = len(kinds), np.hypot(assumed.sd_person, assumed.sd_case)
    names = np.repeat(list(effects), n)  # one condition per person
    shares = assumed.right + np.array(list(effects.values())).repeat(n, axis=0)
    # Raised so that the average over people and cases is the share asked for
    level = np.log(shares / (1 - shares)) * np.sqrt(1 + spread**2 / 1.7**2)
    level = np.where(model == truth, level[:, [0]], level[:, [1]])
    level = level + rng.normal(0, assumed.sd_person, (len(names), 1))
    right = rng.uniform(size=level.shape) < _sigmoid(level + rng.normal(0, assumed.sd_case, k))
    against = rng.uniform(size=level.shape) < assumed.disagree
    person = np.arange(1, len(names) + 1)
    people = pd.DataFrame({"person": person, "condition": names, "excluded": ""})
    decisions = pd.DataFrame(
        {
            "person": person.repeat(k),
            "condition": names.repeat(k),
            "case": np.tile(np.arange(k), len(names)),
            "ses": np.tile(np.resize(["Low SES", "Middle SES", "High SES"], k), len(names)),
            "model": np.tile(model, len(names)),
            "truth": np.tile(truth, len(names)),
            "first": (model != against).ravel(),
            "first_seconds": 20.0,
            # Where they agreed from the start, they stay with the software
            "final": np.where(against, truth == right, model).ravel(),
            "final_sure": 70,
            "final_seconds": 15.0,
        }
    )
    return people, decisions
