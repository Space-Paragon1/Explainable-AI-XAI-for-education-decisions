# How sure is an explanation, and other ways to explain

A bar chart of SHAP values raises questions it cannot answer: would another class have given
the same reasons? Which few facts decide this case? What did students like this one do? This
page explains the methods behind the answers in the dashboard, and what each was measured to be
worth. The numbers are in the [README](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/README.md#how-sure-is-each-explanation).

Everything works for any model that can score rows of a table:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from xai_ed.coalitions import (
    Copula,
    conditional_values,
    interaction_values,
    marginal_values,
    shapley_values,
)
from xai_ed.confidence import is_firm, measure_confidence
from xai_ed.effects import accumulated_effects, feature_grid
from xai_ed.rules import RuleFinder, fidelity, surrogate_tree

rng = np.random.default_rng(0)
practice = rng.uniform(0, 1, 800)
X = pd.DataFrame(
    {
        "practice": practice,
        "attendance": np.clip(practice + rng.normal(0, 0.2, 800), 0, 1),
        "shoe_size": rng.normal(40, 2, 800),
    }
)
y = (4 * X.practice + rng.logistic(size=800) > 2).astype(int)
train, students = X[:700], X[700:720]


def fit(rows):
    model = LogisticRegression(max_iter=1000).fit(X.iloc[rows], y.iloc[rows])
    return lambda frame: frame.to_numpy() @ model.coef_[0] + model.intercept_[0]


score = fit(np.arange(700))
background = train[:50]


def explain(output):
    return shapley_values(marginal_values(output, students, background))


# 1. How sure: fit again on random halves of the training students
phi = explain(score)
halves = [rng.permutation(700)[:350] for _ in range(10)]
sure = measure_confidence(phi, np.stack([explain(fit(h)) for h in halves]), level=0.95, top_k=1)
print("Practice: firm for", is_firm(phi, sure.margin)[:, 0].mean())
print("Shoe size: firm for", is_firm(phi, sure.margin)[:, 2].mean())

# 2. A rule: which few facts decide the prediction?
flagged = score(train) < 0
rule = RuleFinder(train, flagged).find(students.iloc[0], bool(score(students)[0] < 0))
print(rule.conditions, rule.precision, rule.coverage)

# 3. A small tree that imitates the model, and how well it does on other students
tree = surrogate_tree(train, score(train), leaves=8)
print(fidelity(tree, students, score(students), threshold=0.0))

# 4. The effect of one feature, without asking about combinations that do not occur
grid = feature_grid(train["practice"])
curve = accumulated_effects(score, train, "practice", grid)

# 5. Pairs of features; and SHAP values that ask what a feature tells us
pairs = interaction_values(marginal_values(score, students, background))
tells = shapley_values(conditional_values(score, students, Copula.fit(train), n_draws=100))
print("Attendance, used by the model:", np.abs(phi[:, 1]).mean())
print("Attendance, as information:   ", np.abs(tells[:, 1]).mean())
```

## How sure is it?

A SHAP value is exact for the model at hand, so it has no error bar of its own. What is
uncertain is the model: with other students in the training data it would have been another
one. Every model is fitted again on 20 random halves of its training students, and each test
student is explained by all of them. The spread of a value over models fitted on *half* the
students estimates its standard error for all of them (the delete-half jackknife), and gives
the range `value ± t × spread`.

- **Firm** means the range excludes zero, so the direction holds up.
- The dashboard also says in how many of the 20 refits the main reason stayed the same.
- **What the range promises** is where the average explanation of models trained on other
  classes lies. This is tested on simulated courses, where new classes can be had for free.
- **What it does not promise** is the truth. A model that is wrong in the same way whichever
  students it learns from is wrong with a narrow range.

The refits keep the hyperparameters and the calibration slope fixed, so uncertainty from
choosing those is not included. Halves are used instead of bootstrap samples because copies of
one student on both sides of the EBM's early-stopping split make it overfit.

## A rule for one student

After the anchors of Ribeiro et al. (2018): at most three conditions the student meets, such
that the model decides at least 95% of all students who meet them the same way (Wilson's
one-sided 95% limit, not just the observed share). Among such rules, the one that covers the
most students. The original method makes up students by mixing values from different ones; here
the share is counted over real training students, so it means what an advisor would take it to
mean. When there is no such rule, the closest is shown and called that.

## A small tree for the whole model

A regression tree of eight leaves fitted to the model's log-odds. It is only as good as its
fidelity on students it was not fitted to, which is always shown with it, next to what always
giving the more common decision would reach.

## Similar students

The 50 training students most like this one who succeeded, next to the 50 most like them who did
not. "Like" is measured only on what a student cannot change now: the prerequisites they
came with, their stress and their device. A habit stands out when the successful group did
better at it than the other, and better than this student, by at least a quarter of a standard
deviation. Only medians of groups are shown, never a person. What goes together with success
need not cause it; on simulated students the true gain from following the example is measured.

## Effect curves

Accumulated local effects (Apley and Zhu, 2020) add up how the prediction changes between
neighbouring values, over students who really have about that value. A partial dependence curve
instead asks the model about every student with every value, including combinations that do
not occur. The dashboard shows the ALE curve with the band of the students' own (ICE) curves.

## Interactions, and features that go together

With ten features there are 1,024 sets of known features, few enough to evaluate them all, so
these values are exact for every model:

- **Interaction values** split an explanation into each feature's own effect and what pairs do
  together. A model that adds its features up has none.
- **Interventional SHAP values** (used in the rest of this project) ask what the *model does*
  with a feature. **Conditional** ones ask what the feature *tells us* about the student,
  through whatever it goes together with. The unknown features are then drawn from their
  distribution given the known ones, a Gaussian copula (Aas, Jullum and Løland, 2021). Use the
  first to decide what to change: device reliability has no effect of its own on mastery, and
  the conditional values still give it credit, because it goes together with practice.
