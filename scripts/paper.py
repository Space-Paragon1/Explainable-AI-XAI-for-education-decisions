"""
paper.py — Put the results into the paper, so that no number in it is typed by hand.

    python scripts/paper.py            # docs/paper/paper.md.in + outputs/ -> docs/paper/paper.md
    python scripts/paper.py --check    # fail if paper.md is not what the results say
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from xai_ed.config import MODEL_LABELS

PAPER = Path(__file__).resolve().parents[1] / "docs" / "paper" / "paper.md"


def _mean(entry: dict[str, Any]) -> float:
    return float(entry["mean"])


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _difference(test: dict[str, Any], scale: int = 1) -> str:
    places = 2 if scale == 1 else 0
    low, high = scale * test["lower"], scale * test["upper"]
    return f"{scale * test['difference']:.{places}f} [{low:.{places}f}, {high:.{places}f}]"


def values(metrics: Path) -> dict[str, str]:
    """Every number and table the paper names."""

    def load(name: str) -> dict[str, Any]:
        return dict(json.loads((metrics / f"{name}.json").read_text(encoding="utf-8")))

    quality, advice, equity = load("explanation_quality"), load("advice"), load("equity")
    metric, benchmarks = load("metrics"), load("benchmarks")
    models = quality["models"]
    versus = quality["glass_vs_black"]
    burdens = {n: m["burden"] for n, m in advice["models"].items()}

    def score(name: str, key: str, kind: str = "hand_set") -> float:
        return _mean(models[name]["courses"][kind][key])

    def kept(name: str, kind: str = "hand_set") -> float:
        return score(name, "delivered", kind)

    def both(name: str, key: str) -> str:
        return f"{score(name, key):.2f} ({score(name, key, 'tuned'):.2f})"

    def gap(name: str, when: str) -> float:
        return _mean(burdens[name][when]["gaps"]["ses"]["burden"])

    def asked(name: str, group: str) -> float:
        return _mean(burdens[name]["alone"]["groups"][group]["burden"])

    ratio = [asked(n, "Low SES") / asked(n, "High SES") for n in burdens]
    removed = [1 - gap(n, "supported") / gap(n, "alone") for n in burdens]
    truth = equity["large_class"]["models"]["truth"]["axes"]["ses_index"]["gaps"]
    real = []
    for data in benchmarks["datasets"].values():
        for point in data["points"]:
            auc = {n: r["metrics"]["roc_auc"] for n, r in point["models"].items()}
            glass = max((n for n in auc if models[n]["glass_box"]), key=auc.__getitem__)
            black = max((n for n in auc if not models[n]["glass_box"]), key=auc.__getitem__)
            row = [f"{MODEL_LABELS[n]} {auc[n]:.3f}" for n in (glass, black)]
            real.append([data["title"], point["label"], *row])
    out = {
        "n_models": str(len(models)),
        "courses": str(quality["evaluation"]["courses"]["n"]),
        "n_students": f"{sum(metric['split'][k] for k in ('n_train', 'n_test', 'n_audit')):,}",
        "auc_truth": f"{metric['truth']['metrics']['roc_auc']:.2f}",
        "wrong_lgbm": f"{score('lgbm', 'wrong_reason'):.0%}",
        "delivered_lgbm": f"{kept('lgbm'):.0%}",
        "delivered_ebm": f"{kept('ebm'):.0%}",
        "tau_lgbm": f"{score('lgbm', 'rank_correlation'):.2f}",
        "tau_lgbm_tuned": f"{score('lgbm', 'rank_correlation', 'tuned'):.2f}",
        "auc_gain_lgbm": f"{score('lgbm', 'selection_auc', 'tuned') - score('lgbm', 'selection_auc'):.2f}",
        "same_lgbm": f"{score('lgbm', 'same_for_everyone'):.2f}",
        "glass": MODEL_LABELS[versus["hand_set"]["glass_box"]],
        "black": MODEL_LABELS[versus["hand_set"]["black_box"]],
        "burden_ratio": f"{min(ratio):.1f} to {max(ratio):.1f}",
        "burden_removed": f"{min(removed):.0%} to {max(removed):.0%}",
        "burden_truth": f"{_mean(advice['truth']['burden']['alone']['gaps']['ses']['burden']):.0f} points",
        "gap_truth_missed": f"{100 * truth['missed_support']['gap']:.0f}",
        "gap_truth_stigma": f"{100 * truth['stigma']['gap']:.0f}",
        "advice_courses": str(advice["evaluation"]["courses"]),
        "table_quality": _table(
            ["Model", "τ", "One list for all, τ", "Given a wrong reason", "Advice delivered"],
            [
                [
                    MODEL_LABELS[n],
                    both(n, "rank_correlation"),
                    both(n, "same_for_everyone"),
                    f"{score(n, 'wrong_reason'):.0%} ({score(n, 'wrong_reason', 'tuned'):.0%})",
                    f"{kept(n):.0%} ({kept(n, 'tuned'):.0%})",
                ]
                for n in models
            ],
        ),
        "table_advice": _table(
            ["Model", "Search", "Finds advice", "Effort", "Gain", "Gain per 10 effort", "Holds"],
            [
                [
                    MODEL_LABELS[n],
                    label,
                    f"{_mean(r['found']):.0%}",
                    f"{_mean(r['effort']):.0f}",
                    f"{100 * _mean(r['true_gain']):.0f}",
                    f"{100 * _mean(r['gain_per_10']):.1f}",
                    f"{_mean(r['holds_for_others']):.0%}",
                ]
                for n, m in advice["models"].items()
                for key, label in (("greedy", "Greedy"), ("robust", "Least effort, robust"))
                for r in [m["methods"][key]]
            ],
        ),
        "table_burden": _table(
            ["Model", "Low SES", "High SES", "Gap", "Gap with support"],
            [
                [
                    MODEL_LABELS[n],
                    f"{asked(n, 'Low SES'):.0f}",
                    f"{asked(n, 'High SES'):.0f}",
                    f"{gap(n, 'alone'):.0f}",
                    f"{gap(n, 'supported'):.0f}",
                ]
                for n in burdens
            ],
        ),
        "table_real": _table(["Data", "When", "Best glass box", "Best black box"], real),
    }
    for kind, end in (("hand_set", ""), ("tuned", "_tuned")):
        tests = versus[kind]["tests"]
        out[f"gvb_tau{end}"] = _difference(tests["rank_correlation"])
        out[f"gvb_delivered{end}"] = _difference(tests["delivered"], 100)
    return out


def render(template: str, numbers: dict[str, str]) -> str:
    """The template with every ``{{name}}`` filled in; an unknown name is an error."""
    return re.sub(r"\{\{(\w+)\}\}", lambda m: numbers[m.group(1)], template)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--check", action="store_true", help="Compare, do not write")
    args = parser.parse_args()
    made = render(
        PAPER.with_suffix(".md.in").read_text(encoding="utf-8"), values(args.outputs / "metrics")
    )
    if args.check:
        same = PAPER.read_text(encoding="utf-8") == made
        print("paper.md matches the results." if same else "paper.md is out of date: make paper")
        return 0 if same else 1
    PAPER.write_text(made, encoding="utf-8")
    print(f"Wrote {PAPER.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
