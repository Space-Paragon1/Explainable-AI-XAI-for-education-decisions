"""
fake_datasets.py — Small made-up files in the formats of the public datasets.

The real files are not ours to redistribute and tests never download anything, so the
adapters are tested on invented students. Only the format is real.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UCI_YES_NO = ("schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet")


def uci_frame(n: int = 160, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    grade = lambda noise: np.clip(np.round(11 + 3 * ability + rng.normal(0, noise, n)), 0, 20)  # noqa: E731
    return pd.DataFrame(
        {
            "school": rng.choice(["GP", "MS"], n),
            "sex": rng.choice(["F", "M"], n),
            "age": rng.integers(15, 21, n),
            "address": rng.choice(["U", "R"], n),
            "Medu": rng.integers(0, 5, n),
            "Fedu": rng.integers(0, 5, n),
            "traveltime": rng.integers(1, 5, n),
            "studytime": rng.integers(1, 5, n),
            "failures": np.where(ability < -1, rng.integers(1, 5, n), 0),
            **{c: rng.choice(["yes", "no"], n) for c in UCI_YES_NO},
            "absences": rng.integers(0, 30, n),
            "G1": grade(1.5).astype(int),
            "G2": grade(1.0).astype(int),
            "G3": grade(0.7).astype(int),
        }
    )


def write_uci(folder: Path, n: int = 160, seed: int = 0) -> pd.DataFrame:
    folder.mkdir(parents=True, exist_ok=True)
    df = uci_frame(n, seed)
    df.to_csv(folder / "student-por.csv", sep=";", index=False)
    return df


def oulad_tables(per_run: int = 70, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Two courses, each run in 2013 and 2014, with clicks, assessments and withdrawals."""
    rng = np.random.default_rng(seed)
    runs = [(m, p) for m in ("AAA", "BBB") for p in ("2013J", "2014J")]
    info, registration, handed, clicks, tasks, sites = [], [], [], [], [], []
    for r, (module, run) in enumerate(runs):
        key = {"code_module": module, "code_presentation": run}
        kinds = ("oucontent", "forumng", "quiz")
        for k, kind in enumerate(kinds):
            sites.append({"id_site": 10 * r + k, **key, "activity_type": kind, "week_from": "?"})
        for t, (kind, day) in enumerate([("CMA", 12), ("TMA", 19), ("TMA", 47), ("Exam", "?")]):
            tasks.append(
                {**key, "id_assessment": 100 * r + t, "assessment_type": kind, "date": day}
            )
        for i in range(per_run):
            # Every tenth student of 2014 also took the other course or an earlier run
            student = i if i % 10 == 0 else 1000 * (r + 1) + i
            effort = rng.normal()
            result = (
                "Withdrawn"
                if effort < -0.9
                else "Fail"
                if effort < -0.2
                else "Distinction"
                if effort > 1.3
                else "Pass"
            )
            left = int(rng.integers(5, 200)) if result == "Withdrawn" else None
            info.append(
                {
                    **key,
                    "id_student": student,
                    "gender": rng.choice(["F", "M"]),
                    "region": "Wales",
                    "highest_education": rng.choice(["Lower Than A Level", "HE Qualification"]),
                    "imd_band": rng.choice(["0-10%", "10-20", "50-60%", "90-100%", "?"]),
                    "age_band": rng.choice(["0-35", "35-55", "55<="]),
                    "num_of_prev_attempts": 0,
                    "studied_credits": 60,
                    "disability": rng.choice(["N", "Y"]),
                    "final_result": result,
                }
            )
            registration.append(
                {
                    **key,
                    "id_student": student,
                    "date_registration": -int(rng.integers(1, 100)),
                    "date_unregistration": "?" if left is None else left,
                }
            )
            last = 70 if left is None else min(70, left)
            for day in range(-5, last, 3):
                if rng.random() < 1 / (1 + np.exp(-effort)):
                    clicks.append(
                        {
                            **key,
                            "id_student": student,
                            "id_site": 10 * r + int(rng.integers(3)),
                            "date": day,
                            "sum_click": int(rng.integers(1, 20)),
                        }
                    )
            for t, day in enumerate((12, 19, 47)):
                on = day + int(rng.integers(-3, 3))
                if on < last and rng.random() < 1 / (1 + np.exp(-2 * effort - 1)):
                    handed.append(
                        {
                            "id_assessment": 100 * r + t,
                            "id_student": student,
                            "date_submitted": on,
                            "is_banked": 0,
                            "score": int(np.clip(60 + 12 * effort + rng.normal(0, 8), 0, 100)),
                        }
                    )
    return {
        "studentInfo.csv": pd.DataFrame(info),
        "studentRegistration.csv": pd.DataFrame(registration),
        "assessments.csv": pd.DataFrame(tasks),
        "studentAssessment.csv": pd.DataFrame(handed),
        "vle.csv": pd.DataFrame(sites),
        "studentVle.csv": pd.DataFrame(clicks),
    }


def write_oulad(folder: Path, tables: dict[str, pd.DataFrame] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in (tables or oulad_tables()).items():
        table.to_csv(folder / name, index=False)
