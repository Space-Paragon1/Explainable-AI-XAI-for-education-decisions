"""
uci_student.py — UCI Student Performance: Portuguese-language classes in two schools.

649 secondary-school students, a questionnaire, and three grades out of 20: after the
first period (G1), the second (G2) and at the end (G3). A student is at risk when the
final grade is a fail, below 10. Predictions are made at the start of the year, after the
first period and after the second, each from what is known by then.

The dataset also has a mathematics file. Most of its students appear in the Portuguese
file too, so mixing them would put the same person on both sides of a split; only the
larger file is used.

Left out of the features:

* ``absences``: the total for the whole year, so it is not known when a prediction is
  made, and using it would leak the end of the year into its start;
* questions about private life (alcohol, romantic relationship, family relations, health,
  going out, free time, who the guardian is): nothing a school should score a pupil on;
* gender, age, home address and parents' education: kept to audit the models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ID_COLUMN, TARGET_COLUMN
from .base import (
    DatasetAdapter,
    DatasetSpec,
    Demographic,
    Feature,
    PredictionPoint,
    SourceFile,
)
from .sources import column, read_source

ARCHIVES = ("student_performance.zip", "student.zip")
MEMBER = "student-por.csv"
PASS_GRADE = 10

GENDER = {"F": "female", "M": "male"}
ADDRESS = {"U": "urban", "R": "rural"}
AGE_GROUPS = ("15 to 17", "18 and over")
EDUCATION = ("up to 9th grade", "secondary", "higher")

# Yes/no answers used as features: source column → (feature, label, description)
_YES_NO = {
    "schoolsup": ("school_support", "Extra support at school", "receives it (1) or not (0)"),
    "famsup": ("family_support", "Help from family", "with schoolwork: yes (1) or no (0)"),
    "paid": ("paid_classes", "Paid extra classes", "in the subject: yes (1) or no (0)"),
    "activities": ("activities", "Extracurricular activities", "yes (1) or no (0)"),
    "higher": ("wants_higher_education", "Wants higher education", "yes (1) or no (0)"),
    "internet": ("internet_at_home", "Internet at home", "yes (1) or no (0)"),
}
_AT_START = (
    Feature("past_failures", "Classes failed before", "0 to 3 (3: three or more)", 0, 3),
    Feature("study_time", "Weekly study time", "1: under 2 h, 2: 2–5 h, 3: 5–10 h, 4: more", 1, 4),
    Feature("travel_time", "Travel to school", "1: under 15 min to 4: over 1 h", 1, 4),
    *(Feature(name, label, text, 0, 1) for name, label, text in _YES_NO.values()),
)
_G1 = Feature("period_1_grade", "First-period grade", "out of 20", 0, 20)
_G2 = Feature("period_2_grade", "Second-period grade", "out of 20", 0, 20)
_START = tuple(f.name for f in _AT_START)

SPEC = DatasetSpec(
    key="uci_student",
    title="UCI Student Performance",
    summary="Portuguese-language classes in two Portuguese secondary schools, 2005–2006.",
    at_risk="final grade below 10 out of 20",
    features=(*_AT_START, _G1, _G2),
    demographics=(
        Demographic("gender", "Gender", tuple(GENDER.values())),
        Demographic("age_group", "Age", AGE_GROUPS),
        Demographic("address", "Home address", tuple(ADDRESS.values())),
        Demographic("parents_education", "Parents' highest education", EDUCATION),
    ),
    points=(
        PredictionPoint("start", "Start of the year", _START),
        PredictionPoint("period_1", "After the first period", (*_START, _G1.name)),
        PredictionPoint("period_2", "After the second period", (*_START, _G1.name, _G2.name)),
    ),
    evaluation="cross_validation",
    url="https://archive.ics.uci.edu/dataset/320/student+performance",
    licence="CC BY 4.0",
    citation="Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning "
    "Repository. https://doi.org/10.24432/C5TG7T",
    files=(
        SourceFile(
            "student_performance.zip",
            "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
            40_735,
            "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177",
        ),
    ),
    notes=(
        "Absences are left out: the file gives the total for the whole year, which is not "
        "known when a prediction is made.",
        "Questions about private life are left out, and only the Portuguese file is used "
        "(most students of the mathematics file are in both).",
    ),
)


def read(folder: Path) -> dict[str, pd.DataFrame]:
    raw = read_source(
        folder,
        MEMBER,
        {
            "sex": column(str, values=GENDER),
            "address": column(str, values=ADDRESS),
            "age": column(int, low=10, high=30),
            "Medu": column(int, low=0, high=4),
            "Fedu": column(int, low=0, high=4),
            "failures": column(int, low=0, high=4),
            "studytime": column(int, low=1, high=4),
            "traveltime": column(int, low=1, high=4),
            **{c: column(str, values=["yes", "no"]) for c in _YES_NO},
            **{c: column(int, low=0, high=20) for c in ("G1", "G2", "G3")},
        },
        archives=ARCHIVES,
        sep=";",
    )
    n = len(raw)
    # Levels 0–2: none, primary, 5th to 9th grade
    education = (
        raw[["Medu", "Fedu"]]
        .max(axis=1)
        .map({0: EDUCATION[0], 1: EDUCATION[0], 2: EDUCATION[0], 3: EDUCATION[1], 4: EDUCATION[2]})
    )
    table = pd.DataFrame(
        {
            ID_COLUMN: [f"POR-{i:04d}" for i in range(1, n + 1)],
            "past_failures": raw["failures"].clip(upper=3),
            "study_time": raw["studytime"],
            "travel_time": raw["traveltime"],
            **{name: (raw[c] == "yes").astype(int) for c, (name, _, _) in _YES_NO.items()},
            "period_1_grade": raw["G1"],
            "period_2_grade": raw["G2"],
            "gender": raw["sex"].map(GENDER),
            "age_group": np.where(raw["age"] < 18, *AGE_GROUPS),
            "address": raw["address"].map(ADDRESS),
            "parents_education": education,
            TARGET_COLUMN: (raw["G3"] >= PASS_GRADE).astype(int),
        }
    )
    grades = {_G1.name, _G2.name}
    return {p.key: table.drop(columns=sorted(grades - set(p.features))) for p in SPEC.points}


ADAPTER = DatasetAdapter(SPEC, read)
