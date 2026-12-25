# Estimates for your own class list

You have a spreadsheet of students and want the model's view of each. You need a trained class: do
[Your first class](first-class.md) first.

!!! warning "The model has only seen simulated students"
    Its estimates about yours are an exercise, not advice. Before anybody acts on them, train it on your own past
    classes ([Datasets](../datasets.md#add-your-own)) and settle what
    [responsible use](../responsible-use.md) asks for.

## 1. Make the file

One row per student: `student_id` and the ten records. Save it as CSV (UTF-8), here `class.csv`:

```csv
student_id,study_time_min,practice_completion_rate,avg_quiz_score,quiz_attempts,hint_usage_rate,attendance_rate,days_since_last_activity,stress_index,prereq_mastery,device_reliability
A01,240,0.80,72,9,0.30,0.92,1,0.40,0.70,0.95
A02,95,0.35,51,4,0.70,0.60,9,0.70,0.45,0.60
A03,180,0.60,,7,0.40,0.85,3,,0.60,0.90
A04,200,0.70,640,8,0.35,0.88,2,0.50,0.65,0.90
```

Rates go from 0 to 1. Leave a cell empty if the survey, the placement check or the quizzes are missing, as for A03.
The [README](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions#academic-features-used-in-model-training)
explains each column. If your records are in a learning platform's log,
[`xai-ed events`](../operations.md#getting-students-in) builds this file.

## 2. Check it

```python
from xai_ed.intake import read_students

intake = read_students("class.csv")
print(f"{len(intake.students)} of {intake.n_rows} rows can be used")
for p in intake.problems:
    print(f"line {p['line']}, {p['column']}: {p['problem']}")
```

```text
3 of 4 rows can be used
line 5, avg_quiz_score: outside 0 to 100
```

A row with a mistake is left out and named. Nothing is repaired silently: is 640 meant to be 64?

## 3. Get the estimates

**In the browser:** open <http://localhost:8000/app/#/class-list> and choose the file. The estimates appear on that
page and are not kept.

**In Python**, with the same `intake`:

```python
from xai_ed.casework import Casework
from xai_ed.service import XaiService

desk = Casework(XaiService())
for row in desk.score("logreg", intake):
    sure = "" if len(row["conformal"]["prediction_set"]) == 1 else ", the model cannot tell"
    print(f"{row['student_id']}: {row['prediction']}{sure}")
```

**From any other program**, through the API:

```bash
curl --data-binary @class.csv "http://localhost:8000/v1/batch/csv?model=logreg"
```

Once you have set up [keys](../operations.md#keys-and-roles), add `-H "Authorization: Bearer $KEY"`.

## 4. Does the model fit this class?

With a real class of a few dozen students or more, ask that **before** you read any estimate:

```bash
xai-ed monitor class.csv --model logreg --label "Autumn 2026"
```

`retrain` means: do not use the model for these students.
