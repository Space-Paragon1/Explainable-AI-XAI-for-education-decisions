"""
responsible_report.py — The parts of report.md about fairness, the burden of advice and privacy.
"""

from __future__ import annotations

from typing import Any

from .config import DEMOGRAPHIC_COLUMNS, MODEL_LABELS
from .equity import AXIS_LABELS, HARM_LABELS, HARMS, MIN_GROUP


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def _points(entry: dict[str, Any] | None, scale: float = 100, digits: int = 0) -> str:
    """A mean over courses with its interval, in points."""
    if not entry or entry["mean"] is None:
        return "–"
    text = f"{scale * entry['mean']:.{digits}f}"
    if "interval" in entry:
        low, high = (scale * v for v in entry["interval"])
        text += f" [{low:.{digits}f}, {high:.{digits}f}]"
    return text


def _found_gap(entry: dict[str, Any] | None) -> str:
    """A gap on the audit students, starred when chance rarely makes one as large."""
    if entry is None:
        return "–"
    low, high = entry["interval"]
    star = "\\*" if entry["p_value"] < 0.05 else ""
    return f"{100 * entry['gap']:.0f} [{100 * low:.0f}, {100 * high:.0f}]{star}"


def real_harms(benchmarks: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Both gaps on every public dataset, by group, at the last decision point and for the model
    with the best ROC-AUC there. Worked out from the group rates the benchmark stored: missed
    support is its false-positive rate and needless flags what its true-positive rate leaves,
    because "positive" there means on track. Only groups of ``MIN_GROUP`` or more are compared.
    """
    rows = []
    for key, data in benchmarks.get("datasets", {}).items():
        if not data.get("points"):
            continue
        point = data["points"][-1]
        models = point["models"]
        best = max(models, key=lambda n: models[n]["metrics"]["roc_auc"])
        for axis, found in models[best].get("fairness", {}).items():
            groups = {
                g: m
                for g, m in found["group_metrics"].items()
                if m["n"] >= MIN_GROUP and m["tpr"] is not None and m["fpr"] is not None
            }
            if len(groups) < 2:
                continue
            missed = {g: m["fpr"] for g, m in groups.items()}
            needless = {g: 1 - m["tpr"] for g, m in groups.items()}
            rows.append(
                {
                    "dataset": data.get("title", key),
                    "point": point["label"],
                    "model": best,
                    "axis": axis,
                    "label": data.get("demographics", {}).get(axis, axis),
                    "n": sum(m["n"] for m in groups.values()),
                    "missed_support": max(missed.values()) - min(missed.values()),
                    "stigma": max(needless.values()) - min(needless.values()),
                    "most_missed": max(missed, key=missed.__getitem__),
                    "most_needless": max(needless, key=needless.__getitem__),
                }
            )
    return rows


def _report_sets(models: dict[str, Any], level: float) -> list[str]:
    """Does "I cannot tell" work equally well for everyone?"""
    groups = [("ses_index", "Low SES"), ("ses_index", "High SES")]
    groups += [("first_gen", "First-gen"), ("first_gen", "Continuing")]
    lines = [
        "",
        f"The same students and the conformal sets, which should hold the true outcome {level:.0%} of "
        "the time. That is promised for everyone together, not for each group. At-risk students "
        "covered / on-track students covered / sent to a human:",
        "",
        "| Model | " + " | ".join(g for _, g in groups) + " |",
        "|---|" + "---|" * len(groups),
    ]
    for name, m in models.items():
        if "sets" not in m:  # the truth has no sets
            continue
        cells = []
        for axis, group in groups:
            r = m["sets"][axis][group]
            keys = ("coverage_at_risk", "coverage_on_track", "refer_rate")
            cells.append(" / ".join("–" if r[k] is None else f"{100 * r[k]:.0f}" for k in keys))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def report_equity(result: dict[str, Any], benchmarks: dict[str, Any]) -> list[str]:
    """Who is missed, who is flagged without need, where it comes from and what would help."""
    if not result:
        return []
    ev = result["evaluation"]
    lines = [
        "",
        "## Who is missed, and who is flagged without need?",
        "",
        "Missed support: at-risk students who are not flagged. Flagged without need: on-track "
        "students who are. The gap between the group with most of it and the group with least, "
        f"in points, on the {ev['n_audit']} audit students; groups in which fewer than "
        f"{ev['min_group']} students could suffer the harm are not judged. \\*: dealing the same "
        "decisions out regardless of group gives such a gap less than 5% of the time.",
        "",
        "| Model | Harm | " + " | ".join(AXIS_LABELS.values()) + " |",
        "|---|---|" + "---|" * len(AXIS_LABELS),
    ]
    for name, m in result["models"].items():
        for harm in HARMS:
            cells = [_found_gap(m["axes"][a]["gaps"][harm]) for a in AXIS_LABELS]
            lines.append(f"| {name} | {HARM_LABELS[harm]} | " + " | ".join(cells) + " |")
    large = result["large_class"]
    if large:
        lines += [
            "",
            f"The same models on {large['n']:,} new simulated students, where chance plays no part. "
            "*truth* decides with the true probabilities: groups that are at risk more or less "
            "often cannot have equal error rates under one threshold, whatever the model. "
            "Calibration: predicted minus actual share on track.",
            "",
            "| Model | Missed: SES gap | Needless: SES gap | Missed: first-gen gap | "
            "Needless: first-gen gap | Missed: gender gap | Calibration, low SES | "
            "Calibration, high SES |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, m in large["models"].items():
            cells = [
                f"{100 * m['axes'][a]['gaps'][h]['gap']:.0f}"
                for a, h in (
                    ("ses_index", "missed_support"),
                    ("ses_index", "stigma"),
                    ("first_gen", "missed_support"),
                    ("first_gen", "stigma"),
                    ("gender", "missed_support"),
                )
            ]
            cells += [f"{100 * m['calibration'][g]['error']:+.0f}" for g in ("Low SES", "High SES")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += _report_sets(large["models"], ev["conformal_level"])
    lines += [
        "",
        "How well the recorded features tell who belongs to a group (ROC-AUC, 0.5: not at all), "
        "and the feature that says most:",
        "",
        "| Group | All features | Most telling |",
        "|---|---|---|",
    ]
    for group, p in result["proxies"].items():
        first, auc = next(iter(p["each_feature"].items()))
        low, high = p["interval"]
        lines.append(
            f"| {group} | {p['roc_auc']:.2f} [{low:.2f}, {high:.2f}] | {first} ({auc:.2f}) |"
        )
    courses = result["mitigation"]["courses"]
    if courses:
        lines += [
            "",
            f"What narrows the gap between SES thirds. Trained on {ev['courses']} simulated courses "
            f"of {ev['n_train']} students, judged on {ev['n_fresh']:,} new ones each. Gap: the larger "
            "of the two harms' gaps; mean harm: the average of missed support and needless flags. "
            "In points. **Bold**: no other row has both a smaller gap and less harm.",
            "",
            "| Model | Mitigation | Needs the group to decide | SES gap | First-gen gap | Mean harm |",
            "|---|---|---|---|---|---|",
        ]
        for name, points in courses.items():
            for p in points:
                label = result["methods"][p["method"]]
                if p["method"] != "none":
                    word = "slack" if p["method"] == "constrained" else "strength"
                    label += f" ({word} {p['strength']:g})"
                if p["on_front"]:
                    label = f"**{label}**"
                lines.append(
                    f"| {name} | {label} | {'yes' if p['needs_group'] else 'no'} | "
                    f"{_points(p['gap_ses_index'])} | {_points(p['gap_first_gen'])} | "
                    f"{_points(p['mean_harm'], digits=1)} |"
                )
        lines += ["", "![Gap against harm](figures/fairness_tradeoff.png)"]
    real = real_harms(benchmarks)
    if real:
        lines += [
            "",
            "On real students, for each dataset's best model at the last decision point. Small groups "
            "make large gaps by chance, so read these with the group sizes in mind.",
            "",
            "| Dataset | Model | Groups | Students | Missed support: gap | Most missed | "
            "Needless flags: gap | Most often flagged without need |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in real:
            lines.append(
                f"| {r['dataset']}, {r['point'].lower()} | {r['model']} | {r['label']} | {r['n']} | "
                f"{100 * r['missed_support']:.0f} | {r['most_missed']} | "
                f"{100 * r['stigma']:.0f} | {r['most_needless']} |"
            )
    return lines


def report_advice(result: dict[str, Any]) -> list[str]:
    """What advice is worth, and who carries the burden."""
    if not result or not result["models"]:
        return []
    ev = result["evaluation"]
    lines = [
        "",
        "## Is the advice worth its effort, and who has to make it?",
        "",
        "Effort is counted in places in the class: from the 40th to the 60th percentile is 20 "
        f"points (prerequisites count double). On {ev['courses']} simulated courses of {ev['n_test']} "
        "test students, for the flagged students whom all four methods can advise. True gain: the "
        "rise in the true P(mastery), knock-on effects included. Holds for others: the share for "
        "whom it also works under models trained on other classes.",
        "",
        "| Model | Method | Finds advice | Effort | True gain, points | Gain per 10 effort | "
        "Holds for others | Plausible |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        for method, s in m["methods"].items():
            lines.append(
                f"| {name} | {result['methods'][method]} | {_pct(s['found']['mean'])} | "
                f"{_points(s['effort'], 1)} | {_points(s['true_gain'])} | "
                f"{_points(s['gain_per_10'], digits=1)} | {_pct(s['holds_for_others']['mean'])} | "
                f"{_pct(s['plausible']['mean'])} |"
            )
    lines += [
        "",
        "Burden: the effort asked of the average student of a group, those not flagged included "
        f"({ev['no_advice_effort']:.0f} when no plan works). The gap is low minus high SES. With "
        "support: once the institution has lent devices, tutored on prerequisites and eased "
        "schedules where they are needed. *truth*: the model that knows the true probabilities.",
        "",
        "| Model | Low SES | High SES | Gap | Gap with support | Removed | Gets support |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in [*result["models"].items(), ("truth", result["truth"])]:
        alone, helped = m["burden"]["alone"], m["burden"]["supported"]
        lines.append(
            f"| {name} | {_points(alone['groups']['Low SES']['burden'], 1)} | "
            f"{_points(alone['groups']['High SES']['burden'], 1)} | "
            f"{_points(alone['gaps']['ses']['burden'], 1)} | "
            f"{_points(helped['gaps']['ses']['burden'], 1)} | "
            f"{_points(m['burden']['gap_removed']['ses'], 1)} | "
            f"{_pct(m['support']['any']['mean']) if 'support' in m else '–'} |"
        )
    return lines


def report_privacy(result: dict[str, Any]) -> list[str]:
    """What the models give away, and what a guarantee costs."""
    if not result:
        return []
    private = result["private_model"]
    lines = [
        "",
        "## What do the models give away?",
        "",
        "Guessing that a student was in the training data when the model is unusually right about "
        "them: ROC-AUC of that guess (0.5: the model gives nobody away).",
        "",
        "| Model | Attack ROC-AUC |",
        "|---|---|",
    ]
    for name, m in result["membership"].items():
        low, high = m["interval"]
        lines.append(
            f"| {MODEL_LABELS.get(name, name)} | {m['roc_auc']:.2f} [{low:.2f}, {high:.2f}] |"
        )
    lines += [
        "",
        f"A logistic regression with a guarantee (ε-differential privacy), over {private['draws']} "
        f"draws of its noise; without a guarantee it reaches {private['without']:.3f}. In brackets, "
        "the 5th and 95th percentile.",
        "",
        "| ε | Test ROC-AUC |",
        "|---|---|",
    ]
    for eps, r in private["by_epsilon"].items():
        lines.append(
            f"| {float(eps):g} | {r['median']:.3f} [{r['lowest_5']:.3f}, {r['highest_5']:.3f}] |"
        )
    export = result["export"]
    lines += [
        "",
        f"Recognisable by {', '.join(DEMOGRAPHIC_COLUMNS)}: as recorded, the rarest combination "
        f"belongs to {export['as_recorded']} student(s). `xai-ed export` coarsens the numbers until "
        f"at least {export['k']} look alike (here {export['smallest_group']}, with "
        f"{export['left_out']} students left out).",
    ]
    return lines
