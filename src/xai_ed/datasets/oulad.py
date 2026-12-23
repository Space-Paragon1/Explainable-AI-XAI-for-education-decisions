"""
oulad.py — Open University Learning Analytics Dataset: early warning at weeks 2, 4 and 8.

32,593 enrolments of 28,785 students in 7 courses, each run two to four times in 2013 and
2014, with every day's clicks in the virtual learning environment (VLE) and every
assessment handed in. An enrolment is at risk when it ended in a fail or a withdrawal.

What a prediction at the end of week *w* may use
------------------------------------------------
Day 0 is the start of the course, and the cutoff is day 7·w. Only records dated before the
cutoff count:

* clicks up to the day before it (the site opens a few weeks before the course);
* assessments handed in before it. A computer-marked score is known at once. The dataset
  does not say when a tutor returns a mark, so a tutor-marked score counts from
  ``TUTOR_MARK_DAYS`` days after the student handed it in (an assumption);
* what was known at registration.

Who is predicted: students registered and not yet withdrawn at the cutoff. Predicting that
someone who has already left will leave is easy and useless, and leaving those students in
would flatter every model. So the group shrinks from week to week, and results at two weeks
are about slightly different students; the benchmark also reports every week on the
students who were still enrolled at the last one.

Courses differ in how much they ask students to click, so click counts are turned into a
rank within the course run among the students enrolled at the cutoff: 0.9 is more than 90%
of them. Demographics (gender, age, disability, deprivation) are kept out of the features;
region is not used at all.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ID_COLUMN, TARGET_COLUMN
from .base import (
    COHORT_COLUMN,
    PERSON_COLUMN,
    DatasetAdapter,
    DatasetSpec,
    Demographic,
    Feature,
    PredictionPoint,
    SourceFile,
)
from .sources import column, read_source

ARCHIVES = ("oulad.zip",)
WEEKS = (2, 4, 8)
TUTOR_MARK_DAYS = 14
COURSES = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
RUN = ["code_module", "code_presentation"]
ENROLMENT = [*RUN, "id_student"]

GENDER = {"F": "female", "M": "male"}
AGE = {"0-35": "under 35", "35-55": "35 and over", "55<=": "35 and over"}
DISABILITY = {"N": "none declared", "Y": "declared"}
# Index of Multiple Deprivation: bands of 10%, the first the most deprived
_BANDS = [f"{10 * i}-{10 * (i + 1)}%" for i in range(10)]
DEPRIVATION = (
    "most deprived fifth",
    "second fifth",
    "middle fifth",
    "fourth fifth",
    "least deprived fifth",
)
IMD = {band: DEPRIVATION[i // 2] for i, band in enumerate(_BANDS)}
EDUCATION = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}
RESULTS = {"Withdrawn": 0, "Fail": 0, "Pass": 1, "Distinction": 1}

_BACKGROUND = (
    Feature(
        "registered_days_before",
        "Registered in advance",
        "days before the course started (negative: after)",
        nullable=True,
    ),
    Feature("previous_attempts", "Previous attempts", "times this course was taken before", 0),
    Feature("credits", "Credits studied", "all courses taken at the same time", 0),
    Feature("prior_education", "Prior education", "0: none to 4: postgraduate", 0, 4),
    *(
        Feature(
            f"course_{c}", f"Course {c}", "takes this course (1) or not (0)", 0, 1, part_of="Course"
        )
        for c in COURSES
    ),
)
_ACTIVITY = (
    Feature("active_days", "Days active", "share of days since the start with a click", 0, 1),
    Feature("early_days", "Days active before the start", "days with a click", 0),
    Feature(
        "days_since_active",
        "Days since last active",
        "at the cutoff; missing if never active",
        0,
        nullable=True,
    ),
    Feature("clicks", "Clicks so far", "rank within the course run", 0, 1),
    Feature("clicks_last_week", "Clicks in the last 7 days", "rank within the course run", 0, 1),
    Feature("forum_clicks", "Forum clicks", "rank within the course run", 0, 1),
    Feature("quiz_clicks", "Quiz clicks", "rank within the course run", 0, 1),
    Feature("tasks_handed_in", "Assessments handed in", "so far, due or not", 0),
)
_ASSESSMENT = (
    Feature(
        "due_handed_in",
        "Due assessments handed in",
        "share of those due so far; missing if none was due",
        0,
        1,
        nullable=True,
    ),
    Feature(
        "days_ahead",
        "Days ahead of deadlines",
        "mean over assessments handed in; missing if none",
        nullable=True,
    ),
    Feature("mean_mark", "Mean mark", "of marks known so far, 0 to 100", 0, 100, nullable=True),
)
_WEEK_2 = tuple(f.name for f in (*_BACKGROUND, *_ACTIVITY))
_LATER = (*_WEEK_2, *(f.name for f in _ASSESSMENT))

SPEC = DatasetSpec(
    key="oulad",
    title="Open University (OULAD)",
    summary="Seven distance-learning courses of the Open University, 2013–2014, with daily "
    "clicks and assessments.",
    at_risk="failed or withdrew",
    features=(*_BACKGROUND, *_ACTIVITY, *_ASSESSMENT),
    demographics=(
        Demographic("gender", "Gender", tuple(GENDER.values())),
        Demographic("age_group", "Age", ("under 35", "35 and over")),
        Demographic("disability", "Disability", tuple(DISABILITY.values())),
        Demographic("deprivation", "Area deprivation (IMD)", DEPRIVATION),
    ),
    points=tuple(
        PredictionPoint(f"week_{w}", f"End of week {w}", _WEEK_2 if w == 2 else _LATER)
        for w in WEEKS
    ),
    evaluation="latest_cohort",
    url="https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset",
    licence="CC BY 4.0",
    citation="Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). Open University Learning Analytics "
    "dataset. Scientific Data 4, 170171. https://doi.org/10.1038/sdata.2017.171",
    files=(
        SourceFile(
            "oulad.zip",
            "https://archive.ics.uci.edu/static/public/349/"
            "open+university+learning+analytics+dataset.zip",
            46_748_244,
            "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4",
        ),
    ),
    notes=(
        "Only students still enrolled at the end of the week are predicted.",
        f"A tutor-marked score counts from {TUTOR_MARK_DAYS} days after it was handed in: "
        "the dataset does not record when marks are returned.",
        "Withdrawals without a date (93 enrolments) are left out: nobody can say whether "
        "those students were still enrolled.",
    ),
)


# ── Source tables ─────────────────────────────────────────────────────────────


def _run_columns() -> dict[str, object]:
    return {"code_module": column(str, values=COURSES), "code_presentation": column(str)}


def _enrolments(folder: Path) -> pd.DataFrame:
    """One row per enrolment: outcome, background, demographics and registration dates."""
    info = read_source(
        folder,
        "studentInfo.csv",
        {
            **_run_columns(),
            "id_student": column(int),
            "gender": column(str, values=GENDER),
            "highest_education": column(str, values=EDUCATION),
            "imd_band": column(str, null=True),
            "age_band": column(str, values=AGE),
            "num_of_prev_attempts": column(int, low=0),
            "studied_credits": column(int, low=0),
            "disability": column(str, values=DISABILITY),
            "final_result": column(str, values=RESULTS),
        },
        archives=ARCHIVES,
        na_values="?",
    )
    registration = read_source(
        folder,
        "studentRegistration.csv",
        {
            **_run_columns(),
            "id_student": column(int),
            "date_registration": column(float, null=True),
            "date_unregistration": column(float, null=True),
        },
        archives=ARCHIVES,
        na_values="?",
        dtype={"date_registration": float, "date_unregistration": float},
    )
    df = info.merge(registration, on=ENROLMENT, how="left", validate="one_to_one")
    unknown = (df["final_result"] == "Withdrawn") & df["date_unregistration"].isna()
    df = df[~unknown].reset_index(drop=True)

    # The file writes one band as "10-20", the others with a percent sign
    band = df["imd_band"].where(df["imd_band"].isna(), df["imd_band"].str.rstrip("%") + "%")
    out = pd.DataFrame(
        {
            **{c: df[c] for c in ENROLMENT},
            ID_COLUMN: df["code_module"]
            + "-"
            + df["code_presentation"]
            + "-"
            + df["id_student"].astype(str),
            PERSON_COLUMN: df["id_student"].astype(str),
            COHORT_COLUMN: df["code_presentation"],
            "registered_days_before": -df["date_registration"],
            "previous_attempts": df["num_of_prev_attempts"],
            "credits": df["studied_credits"],
            "prior_education": df["highest_education"].map(EDUCATION),
            **{f"course_{c}": (df["code_module"] == c).astype(int) for c in COURSES},
            "gender": df["gender"].map(GENDER),
            "age_group": df["age_band"].map(AGE),
            "disability": df["disability"].map(DISABILITY),
            "deprivation": band.map(IMD),
            TARGET_COLUMN: df["final_result"].map(RESULTS),
            "unregistered": df["date_unregistration"],
        }
    )
    return out


def _clicks(folder: Path, enrolments: pd.DataFrame) -> pd.DataFrame:
    """Clicks per enrolment (row number in ``enrolments``), day and kind of page."""
    small = {"code_module": "category", "code_presentation": "category"}
    ints = {"id_student": "int64", "id_site": "int32", "date": "int16", "sum_click": "int32"}
    vle = read_source(
        folder,
        "studentVle.csv",
        {
            **{c: column("category") for c in small},
            **{c: column(t) for c, t in ints.items() if c != "sum_click"},
            "sum_click": column("int32", low=0),
        },
        archives=ARCHIVES,
        dtype={**small, **ints},
    )
    vle = vle[vle["date"] < 7 * max(WEEKS)]
    sites = read_source(
        folder,
        "vle.csv",
        {"id_site": column(int), "activity_type": column(str)},
        archives=ARCHIVES,
    )
    kind_of = sites.drop_duplicates("id_site").set_index("id_site")["activity_type"]
    kind = vle["id_site"].map(kind_of)
    keys = enrolments[ENROLMENT].assign(row=np.arange(len(enrolments)))
    for c in RUN:
        vle[c] = vle[c].astype(str)
    vle = vle.assign(forum=kind == "forumng", quiz=kind.isin(["quiz", "externalquiz"]))
    vle = vle.merge(keys, on=ENROLMENT, how="inner", validate="many_to_one")
    vle["forum"] = vle["sum_click"].where(vle["forum"], 0)
    vle["quiz"] = vle["sum_click"].where(vle["quiz"], 0)
    return vle.groupby(["row", "date"], as_index=False)[["sum_click", "forum", "quiz"]].sum()


def _submissions(folder: Path, enrolments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every assessment handed in (by enrolment row), and the assessments set, exams aside."""
    tasks = read_source(
        folder,
        "assessments.csv",
        {
            **_run_columns(),
            "id_assessment": column(int),
            "assessment_type": column(str, values=["TMA", "CMA", "Exam"]),
            "date": column(float, null=True),
        },
        archives=ARCHIVES,
        na_values="?",
        dtype={"date": float},
    )
    tasks = tasks[tasks["assessment_type"] != "Exam"].rename(columns={"date": "deadline"})
    handed = read_source(
        folder,
        "studentAssessment.csv",
        {
            "id_assessment": column(int),
            "id_student": column(int),
            "date_submitted": column(int),
            "is_banked": column(int, values=[0, 1]),
            "score": column(float, low=0, high=100, null=True),
        },
        archives=ARCHIVES,
        na_values="?",
        dtype={"score": float},
    )
    keys = enrolments[ENROLMENT].assign(row=np.arange(len(enrolments)))
    handed = handed.merge(tasks, on="id_assessment").merge(keys, on=ENROLMENT)
    # A mark carried over from an earlier attempt (banked) is known from the start
    tutor = (handed["assessment_type"] == "TMA") & (handed["is_banked"] == 0)
    handed["marked"] = handed["date_submitted"] + np.where(tutor, TUTOR_MARK_DAYS, 0)
    return handed, tasks


# ── Features at a cutoff ──────────────────────────────────────────────────────


def _at_week(
    week: int,
    enrolments: pd.DataFrame,
    clicks: pd.DataFrame,
    handed: pd.DataFrame,
    tasks: pd.DataFrame,
) -> pd.DataFrame:
    cutoff = 7 * week
    df = enrolments.copy()
    n = len(df)

    def per_row(series: pd.Series) -> np.ndarray:
        """A per-enrolment aggregate as an array over every enrolment, NaN where absent."""
        return np.asarray(series.reindex(range(n)), dtype=float)

    seen = clicks[clicks["date"] < cutoff]
    active = seen[seen["sum_click"] > 0]
    by = seen.groupby("row")
    total = np.nan_to_num(per_row(by["sum_click"].sum()))
    forum = np.nan_to_num(per_row(by["forum"].sum()))
    quiz = np.nan_to_num(per_row(by["quiz"].sum()))
    recent = np.nan_to_num(
        per_row(seen[seen["date"] >= cutoff - 7].groupby("row")["sum_click"].sum())
    )
    df["active_days"] = (
        np.nan_to_num(per_row(active[active["date"] >= 0].groupby("row").size())) / cutoff
    )
    df["early_days"] = np.nan_to_num(per_row(active[active["date"] < 0].groupby("row").size()))
    df["days_since_active"] = cutoff - 1 - per_row(active.groupby("row")["date"].max())

    done = handed[handed["date_submitted"] < cutoff]
    df["tasks_handed_in"] = np.nan_to_num(per_row(done.groupby("row").size()))
    if week > 2:
        due = tasks[tasks["deadline"] < cutoff].groupby(RUN).size()
        n_due = np.asarray(due.reindex(pd.MultiIndex.from_frame(df[RUN])).fillna(0), dtype=float)
        in_time = np.nan_to_num(per_row(done[done["deadline"] < cutoff].groupby("row").size()))
        df["due_handed_in"] = np.where(n_due > 0, in_time / np.maximum(n_due, 1), np.nan)
        own = done[done["is_banked"] == 0]
        df["days_ahead"] = per_row(
            (own["deadline"] - own["date_submitted"]).groupby(own["row"]).mean()
        )
        known = handed[handed["marked"] < cutoff]
        df["mean_mark"] = per_row(known.groupby("row")["score"].mean())

    enrolled = (df["unregistered"].isna() | (df["unregistered"] >= cutoff)) & ~(
        df["registered_days_before"] <= -cutoff
    )
    runs = [df.loc[enrolled, c] for c in RUN]
    for name, values in {
        "clicks": total,
        "clicks_last_week": recent,
        "forum_clicks": forum,
        "quiz_clicks": quiz,
    }.items():
        # Share of the course run with fewer clicks (ties count half)
        counts = pd.Series(values, index=df.index)[enrolled]
        size = counts.groupby(runs).transform("size")
        df[name] = (counts.groupby(runs).rank(method="average") - 0.5) / size
    return df[enrolled].drop(columns=[*ENROLMENT, "unregistered"]).reset_index(drop=True)


def read(folder: Path) -> dict[str, pd.DataFrame]:
    enrolments = _enrolments(folder)
    clicks = _clicks(folder, enrolments)
    handed, tasks = _submissions(folder, enrolments)
    return {f"week_{w}": _at_week(w, enrolments, clicks, handed, tasks) for w in WEEKS}


ADAPTER = DatasetAdapter(SPEC, read)
