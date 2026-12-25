# Use it from Python

Everything the web app shows comes from two objects. You need a trained class: do
[Your first class](first-class.md) first, then tell Python where it is:

```bash
export XAI_ED_DATA_DIR=outputs/demo/data XAI_ED_OUTPUTS_DIR=outputs/demo/outputs
```

## Whom to see first

```python
from xai_ed.casework import Casework
from xai_ed.service import XaiService

MODEL = "logreg"
service = XaiService()  # the models, the students and every stored result
desk = Casework(service)  # what people do with them

queue = desk.caseload(MODEL)
print(queue[["student_id", "at_risk", "next_step"]].head(3).to_string(index=False))
```

`at_risk` is the calibrated chance of missing mastery.

## Why this student

```python
sid = queue["student_id"].iloc[0]
student = desk.student(sid)  # their ten records
prediction = service.prediction(MODEL, student)

values, base, _ = service.student_shap(MODEL, sid, student)
reasons = sorted(zip(student.columns, values, strict=True), key=lambda r: r[1])
for feature, value in reasons[:3]:
    print(f"{feature} = {student[feature].iloc[0]:.2f} lowers the estimate by {-value:.2f}")
```

The values are SHAP values in log-odds. They are exact, so they add up to the prediction. Check it:

```python
import math

from_reasons = 1 / (1 + math.exp(-(base + values.sum())))
assert abs(from_reasons - prediction["mastery_probability"]) < 0.001
```

## The same in words

```python
for audience in ("advisor", "student"):
    text = desk.narrative(MODEL, sid, audience)
    print(f"\nFor the {audience}:", *text.sentences, sep="\n  ")
```

The advisor's text has the estimate in it. The student's never does. Spanish and French work too:
`desk.narrative(MODEL, sid, "student", "es")`.

## Is the explanation right?

On these students you can find out, because they are simulated:

```python
from xai_ed.config import TRUE_P_COLUMN

truth = service.require_data().test_df[TRUE_P_COLUMN]
print(f"estimated {prediction['mastery_probability']:.2f}, true {truth[sid]:.2f}")
```

One student proves nothing. To score a whole explanation method, yours included, against the true effects, use the
[explanation benchmark](../explanation-benchmark.md). For real students, where nobody knows the truth, there are
[explanation checks](../explanation-checks.md).

Every module is listed in the [Python reference](../reference/python.md).
