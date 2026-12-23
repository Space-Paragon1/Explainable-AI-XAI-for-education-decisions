# Datasets

XAI-ED runs on simulated students by default. The same models can be trained and scored on
public datasets, and on your own, through one interface.

| Name | What it is | Predictions made at | Scored by |
|---|---|---|---|
| `synthetic` | The simulated course (3,000 students) | End of the measurement window | The main pipeline |
| `oulad` | Open University Learning Analytics Dataset: 32,593 enrolments in 7 courses | End of weeks 2, 4 and 8 | Training on earlier cohorts, testing on the latest |
| `uci_student` | UCI Student Performance: 649 pupils, Portuguese classes | Start of the year, after each of two grading periods | Repeated cross-validation |

```bash
xai-ed datasets                 # which are here
xai-ed fetch oulad              # download one (47 MB) into data/external/oulad
xai-ed datasets --check oulad   # read it and validate every table
xai-ed benchmark                # every model on every dataset that is here
xai-ed report                   # the leaderboard, in outputs/report.md
```

Nothing is downloaded unless you run `xai-ed fetch`. Each file is checked against a SHA-256
written in the code, and a file that differs is not kept. `data/external/` is ignored by git
and by the Docker build: the datasets are CC BY 4.0, but they are not this project's to
redistribute.

## Add your own

An adapter is two things: a `DatasetSpec`, which says what the data contains, and a `read`
function, which turns your files into one table per prediction point. Everything after that is
shared: validation, splitting, training, calibration, thresholds, intervals, tests, group
fairness and the leaderboard.

```python
# my_college.py
import pandas as pd

from xai_ed.datasets import (
    DatasetAdapter,
    DatasetSpec,
    Demographic,
    Feature,
    PredictionPoint,
    column,
    read_source,
)

SPEC = DatasetSpec(
    key="my_college",
    title="My College",
    summary="First-year mathematics, 2023 to 2025.",
    at_risk="did not pass the final exam",
    features=(
        Feature("attendance", "Attendance", "share of sessions so far", 0, 1),
        Feature("homework_mark", "Homework mark", "mean so far", 0, 100, nullable=True),
    ),
    demographics=(Demographic("gender", "Gender", ("female", "male", "other")),),
    points=(PredictionPoint("week_4", "End of week 4", ("attendance", "homework_mark")),),
    evaluation="latest_cohort",
)


def read(folder):
    raw = read_source(
        folder,
        "students.csv",
        {
            "id": column(str),
            "year": column(str),
            "sessions_attended_by_week_4": column(int, low=0, high=12),
            "homework_mean_by_week_4": column(float, low=0, high=100, null=True),
            "gender": column(str, values=["female", "male", "other"]),
            "passed": column(bool),
        },
        dtype={"id": str, "year": str},
    )
    return {
        "week_4": pd.DataFrame(
            {
                "student_id": raw["id"] + "-" + raw["year"],
                "person_id": raw["id"],
                "cohort": raw["year"],
                "attendance": raw["sessions_attended_by_week_4"] / 12,
                "homework_mark": raw["homework_mean_by_week_4"],
                "gender": raw["gender"],
                "mastery": raw["passed"].astype(int),
            }
        )
    }


ADAPTER = DatasetAdapter(SPEC, read)
```

Put `students.csv` in `data/external/my_college/`, name the adapter in the settings (an
environment variable or a line in `.env`), and check it:

```bash
export XAI_ED_DATASET_ADAPTERS='["my_college:ADAPTER"]'
xai-ed datasets --check my_college
xai-ed benchmark --datasets my_college
```

### What each table must hold

| Column | Meaning |
|---|---|
| `student_id` | Text, unique in the table |
| `mastery` | 1 = on track, 0 = at risk |
| Every feature of the prediction point | Numbers. Gaps are allowed only where the feature says `nullable=True`; every model fills them and gets a flag saying so |
| Every demographic | One of its declared `values`, or a number when it has none (cut into thirds). A gap means unknown |
| `person_id` (optional) | Set it when one person can have several rows. They never end up on both sides of a split |
| `cohort` | Required by `latest_cohort`. Text that sorts in time order, such as `2024` or `2013B`, `2013J` |

Some facts take several columns to write down: one 0/1 column per course, for example. Give
those features the same `part_of="Course"`, and the
[explanation checks](explanation-checks.md) treat them as the one reason they are.

Any other column is refused, and so is a demographic listed as a feature. A table that does not
fit is rejected with every problem listed at once, with the column and an example.

### Choosing how it is scored

- **`latest_cohort`**: use it when you have at least two cohorts. It is the closest to real use:
  the models learn from past students and are tested on the next ones. Half of the latest cohort
  is kept for the fairness audit.
- **`cross_validation`**: for a single small cohort (hundreds of students).

### The one thing no check can catch

A schema can tell that a mark is between 0 and 100. It cannot tell that the mark was entered in
June. For each feature ask: *was this value, exactly as it is in the file, known on the day of
the prediction?* The usual traps:

- totals for the whole year (UCI's `absences` is one, so it is left out);
- a record that was updated later, such as a status or an address;
- marks dated by when the work was handed in rather than when it was marked (OULAD is one, so a
  tutor's mark counts from 14 days after hand-in);
- students who had already left. Predicting that they will not pass is easy and useless, so keep
  only those still enrolled at that point.

`tests/test_datasets.py` has a test worth copying for your own adapter: it changes every record
dated after the prediction point and checks that nothing the model sees moves.
