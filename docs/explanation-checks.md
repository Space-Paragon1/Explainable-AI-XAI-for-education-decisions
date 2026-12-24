# Checking explanations without a known truth

On real students nobody can say whether an explanation is right
([the explanation benchmark](explanation-benchmark.md) can, on simulated ones). Three
questions can still be answered:

1. **Is it faithful?** Do the reasons given drive this model's prediction?
2. **Is it stable?** Would a model trained on other students, or an almost identical student,
   get the same reasons?
3. **Is it informative?** Does a model trained without the reasons called important predict
   worse?

`xai_ed.faithfulness` measures them for any model and any explanation method. It needs a
function that scores rows, and a (students × reasons) array of attributions.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from xai_ed.faithfulness import (
    Reasons,
    refit_agreement,
    relative_faithfulness,
    removal_scores,
    sensitivity_n,
)

rng = np.random.default_rng(0)
columns = ["attendance", "homework", "maths", "art", "music"]
course = np.eye(3)[rng.integers(0, 3, 600)]
X = pd.DataFrame(np.c_[rng.normal(size=(600, 2)), course], columns=columns)
y = (X.attendance + 0.5 * X.homework + X.maths + rng.logistic(size=600) > 0).astype(int)
train, students, background = X[:500], X[500:], X[:50]

# One course is spelled out in three columns: they are one reason, taken away together
reasons = Reasons.of(columns, {"course": ("maths", "art", "music")})


def explain(model):
    """Coefficient × distance from the average: exact for a linear model."""
    return reasons.add_up((students - background.mean()).to_numpy() * model.coef_[0])


model = LogisticRegression().fit(train, y[:500])
phi = explain(model)
data = (model.decision_function, students, background, phi, reasons, rng)
areas = removal_scores(*data)
print(f"faithful: {relative_faithfulness(areas, 'deletion', 'explained')[0]:.2f}")
print(f"one list for everyone: {relative_faithfulness(areas, 'deletion', 'one_list')[0]:.2f}")
print(f"sums of attributions: {np.nanmean(sensitivity_n(*data)):.2f}")

halves = [rng.permutation(500)[:250] for _ in range(8)]
refits = [explain(LogisticRegression().fit(train.iloc[h], y.iloc[h])) for h in halves]
print(
    f"same main reason after a refit: {refit_agreement(refits, k=2)['same_main_reason'].mean():.0%}"
)
```

```text
faithful: 1.00
one list for everyone: 0.42
sums of attributions: 1.00
same main reason after a refit: 90%
```

## What is measured

| Measure | Question | Best | Uninformative |
|---|---|---|---|
| Deletion | Taking the reasons away in the order given, how fast does the prediction move? Placed between a random order and the best order a greedy search finds | 1 | 0 |
| Insertion | The same, putting them back one by one | 1 | 0 |
| Sensitivity-n | Do the attributions of a few reasons, added up, match what taking those away does? (correlation) | 1 | 0 |
| Agreement after a refit | Kendall's τ, top-k overlap, direction and main reason, between models fitted on random halves of the training students | 1 | 0 (τ) |
| Agreement for a nudged student | The same when every value moves by at most 5% of the ranking of all students | 1 | 0 (τ) |
| Like everyone | τ between a student's ranking and the average one: near 1, all students get the same list | | |
| Remove and retrain | ROC-AUC lost without the top reasons, beyond what is lost without as many random ones | | 0 |

*Taken away* means replaced by the values of other students and averaged over them, which is
what "unknown" means to an interventional SHAP value.

## Three things to know

**High scores do not mean the explanation is right.** Deletion, insertion and sensitivity-n
compare an explanation with its model. If the model is wrong, a perfect score says that its
mistakes are reported faithfully. Exact SHAP values of an additive model score 1 whatever the
model learned. On simulated courses these checks go together with being right, but only partly:
see [the README](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/README.md#do-the-explanations-hold-up-on-real-students).

**Refit on halves, not on bootstrap samples.** A bootstrap sample holds copies of the same
student. Models that hold out part of their data to decide when to stop then find copies of
training students in it, never see themselves overfit, and do not stop. On one simulated course
the EBM trained for 62,000 rounds on bootstrap samples, and for 2,400 on the same students
without their copies. Its explanations agreed far less between refits (τ 0.34) than those of
models trained on entirely new classes (0.61). Random halves without duplicates gave 0.60. For
the other models, halves came within 0.1 of new classes, usually a little above: read
agreement after a refit as slightly optimistic.

**Stable can mean impersonal.** One list handed to every student never changes. Read the
agreement after a refit next to *like everyone*.

## Why not OpenXAI or Quantus?

Both are established toolkits for this, and neither fits these models.
[Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus) evaluates
explanations of PyTorch and TensorFlow networks.
[OpenXAI](https://github.com/AI4LIFE-GROUP/OpenXAI) benchmarks explanation methods on its own
pre-trained networks and logistic regressions, and takes the coefficients of the latter as the
ground truth. Seven models from scikit-learn, XGBoost, LightGBM and InterpretML would each need
a wrapper around a deep-learning framework this project does not otherwise use, and neither
knows about columns that are one reason together. The measures here follow the same published
definitions, and `tests/test_faithfulness.py` checks them on cases with a known answer.

## In the pipeline

`xai-ed checks` runs everything on the main dataset and on each public dataset that has been
fetched, at its last prediction point, and on ten simulated courses to measure what the checks
are worth → `outputs/metrics/explanation_checks.json`, a figure, a section of the report, the
*Explanation Checks* page of the dashboard and `GET /explanation-checks`. For your own dataset
([datasets.md](datasets.md)), give the columns that spell out one fact the same `part_of`:

```text
Feature("course_maths", "Maths", "takes maths (1) or not (0)", 0, 1, part_of="Course")
```
