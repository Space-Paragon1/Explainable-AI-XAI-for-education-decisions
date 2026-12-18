from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .decision import decision_threshold


@dataclass(frozen=True)
class CounterfactualConfig:
    max_steps: int = 40
    # Step sizes per feature (one greedy step per iteration).
    # Only behaviours a student can choose to change are listed. Stress and device
    # reliability are circumstances, not choices: they are reported to instructors
    # as structural factors (see translator.summarize_for_instructor), never
    # suggested to students as edits.
    step_sizes: dict[str, float] = field(
        default_factory=lambda: {
            "practice_completion_rate": 0.05,
            "study_time_min": 20.0,
            "attendance_rate": 0.03,
            "quiz_attempts": 1.0,
            "prereq_mastery": 0.04,
            "hint_usage_rate": -0.04,  # negative: we *decrease* hint dependence
        }
    )
    # Hard bounds per feature
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "practice_completion_rate": (0.0, 1.0),
            "study_time_min": (0.0, 900.0),
            "attendance_rate": (0.0, 1.0),
            "quiz_attempts": (0.0, 25.0),
            "prereq_mastery": (0.0, 1.0),
            "hint_usage_rate": (0.0, 1.0),
        }
    )


# Ordered by expected impact — the greedy algorithm will try all and pick best
CONTROLLABLE = list(CounterfactualConfig().step_sizes.keys())


def generate_counterfactual(
    model_pipeline,
    x_row: pd.Series,
    cfg: CounterfactualConfig | None = None,
) -> dict:
    """
    Generate a minimal counterfactual explanation using greedy hill-climbing.

    Iteratively applies the single best incremental change across all
    controllable features until the prediction flips to on-track (calibrated
    P(mastery) >= the model's decision threshold) or the maximum number of
    steps is reached.

    Controllable features (and their directions):
        practice_completion_rate  ↑  (do more practice)
        study_time_min            ↑  (study longer)
        attendance_rate           ↑  (attend more sessions)
        quiz_attempts             ↑  (take more quizzes)
        prereq_mastery            ↑  (review prerequisites)
        hint_usage_rate           ↓  (rely less on hints)

    A feature that was not recorded (NaN) is left as it is: there is no value to change.

    Returns
    -------
    dict with keys: base_prob, status, edits, new_prob, delta_prob, steps_taken, threshold
    """
    cfg = cfg or CounterfactualConfig()
    threshold = decision_threshold(model_pipeline)

    x = x_row.copy()
    base_prob = float(model_pipeline.predict_proba(pd.DataFrame([x]))[:, 1][0])

    if base_prob >= threshold:
        return {
            "base_prob": round(base_prob, 4),
            "status": "already_on_track",
            "edits": {},
            "new_prob": round(base_prob, 4),
            "delta_prob": 0.0,
            "steps_taken": 0,
            "threshold": round(threshold, 4),
        }

    edits: dict[str, float] = {}
    current_prob = base_prob
    steps_taken = 0

    for _ in range(cfg.max_steps):
        candidates: list[tuple[str, float, float]] = []

        for f in cfg.step_sizes:
            if f not in x.index:
                continue
            step = cfg.step_sizes[f]
            lo, hi = cfg.bounds[f]
            current_val = float(x[f])
            if np.isnan(current_val):
                continue  # not recorded: nothing to change
            # Rounded before scoring, so the reported edits reproduce new_prob exactly
            # (a tree ensemble can jump when a value is rounded across one of its splits)
            new_val = round(float(np.clip(current_val + step, lo, hi)), 4)

            # Skip if already at the bound and no more movement possible
            if abs(new_val - current_val) < 1e-9:
                continue

            x_try = x.copy()
            x_try[f] = new_val
            p = float(model_pipeline.predict_proba(pd.DataFrame([x_try]))[:, 1][0])
            candidates.append((f, new_val, p))

        if not candidates:
            break

        best_f, best_val, best_p = max(candidates, key=lambda t: t[2])

        if best_p <= current_prob + 1e-6:
            break

        x[best_f] = best_val
        edits[best_f] = best_val
        current_prob = best_p
        steps_taken += 1

        if current_prob >= threshold:
            return {
                "base_prob": round(base_prob, 4),
                "status": "flipped",
                "edits": edits,
                "new_prob": round(current_prob, 4),
                "delta_prob": round(current_prob - base_prob, 4),
                "steps_taken": steps_taken,
                "threshold": round(threshold, 4),
            }

    return {
        "base_prob": round(base_prob, 4),
        "status": "not_flipped",
        "edits": edits,
        "new_prob": round(current_prob, 4),
        "delta_prob": round(current_prob - base_prob, 4),
        "steps_taken": steps_taken,
        "threshold": round(threshold, 4),
    }
