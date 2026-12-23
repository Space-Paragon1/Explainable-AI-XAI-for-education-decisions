# The explanation benchmark

On real students nobody knows why a student is at risk. An explanation can be plausible,
stable and faithful to the model, and still name the wrong reason. The simulated course is
different: its outcome model is written down, so each feature's true effect on each student
is known, and so is what would have happened had the student followed a piece of advice.

`xai_ed.groundtruth` scores any model, any explanation method and any recommendation against
that. It does not need the rest of the pipeline.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xai_ed.counterfactual import CounterfactualConfig, generate_counterfactuals
from xai_ed.groundtruth import (
    make_course,
    recommendation_outcomes,
    score_explanations,
    score_recommendations,
)

course = make_course(n_train=1800, n_test=600, seed=0)
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(course.X_train, course.y_train)

# Any (students × features) array will do. For a linear model, coefficient × distance from
# the average student is the exact explanation.
z = model[0].transform(course.X_test) - model[0].transform(course.background).mean(axis=0)
explanations = score_explanations(z * model[1].coef_[0], course.truth())

advice = generate_counterfactuals(model, course.X_test, CounterfactualConfig())
outcomes = recommendation_outcomes(course, advice.edited, advice.before, advice.after, advice.steps)
recommendations = score_recommendations(outcomes, threshold=0.5)

reasons, gains = explanations["local"]["metrics"], recommendations["metrics"]
print(f"ranks the reasons as the truth does: {reasons['rank_correlation']:.2f}")
print(f"students given a wrong reason: {reasons['wrong_reason']:.0%}")
print(f"rise promised {gains['promised']:.2f}, true {gains['true_gain']:.2f}")
```

```text
ranks the reasons as the truth does: 0.60
students given a wrong reason: 14%
rise promised 0.18, true 0.23
```

The same arguments always give the same students, so results can be compared between machines
and between papers. Use several seeds: the spread between courses is much larger than the
bootstrap interval within one.

## What is measured

**Explanations** (`score_explanations`). The truth is the exact Shapley value of the true
log-odds, relative to 200 background students.

| Score | Meaning | Perfect | Uninformative |
|---|---|---|---|
| `rank_correlation` | Kendall's τ between the explanation's ranking of the features and the true one | 1 | 0 |
| `top_k_precision` | How many of the k truly most important features it names, over k | 1 | k / 10 |
| `right_direction` | Of the features it names, the share that truly push that way | 1 | about half |
| `wrong_reason` | Students given at least one reason that truly pushes the other way or has no effect | 0 | most of them |
| `credit_to_null` | Share of all credit given to a feature with no direct effect | 0 | 1 / 10 |
| `same_for_everyone` | The first two scores for one average list given to every student | | the bar to beat |

**Recommendations** (`recommendation_outcomes`, then `score_recommendations`), over the
flagged students who were given advice:

| Score | Meaning |
|---|---|
| `promised` | The rise in P(mastery) the model predicts |
| `true_gain` | The true rise, with every other feature held where it was |
| `knock_on_gain` | The true rise when what the change causes responds too (more practice also raises the quiz score) |
| `best_gain`, `random_gain` | The true rise from as many steps chosen by someone who knows the truth, and at random |
| `delivered` | `true_gain` / `promised` |
| `truly_on_track` | Of the students the model then calls on track, the share who truly are |

**Interactions** (`interaction_strengths`, then `score_interactions`). How strongly a model
makes each pair of features interact, in log-odds, and where the one true pair ranks.

## Reading a score

A low score mixes two errors: the model learned something false, or the explanation
misreports what it learned. To separate them, score a model whose explanation is exact by
construction (an additive glass box), or score two methods on one model.

The truth is that of one simulated course with one smooth outcome model. A method that does
badly here has a problem; one that does well has passed a test, not proved itself on real
students. For those, see [the checks that need no truth](explanation-checks.md). The features' true effects are also nearly additive on the log-odds scale, which
suits additive models.

## In the pipeline

`xai-ed quality` runs the benchmark on every trained model, and again on ten fresh courses →
`outputs/metrics/explanation_quality.json`, a figure, a section of the report, the
*Explanation Quality* page of the dashboard and `GET /explanation-quality`. It needs the
simulator's complete records of the whole window, and is skipped, with the reason in the log,
for any other data.
