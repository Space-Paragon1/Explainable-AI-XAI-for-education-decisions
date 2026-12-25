# XAI-ED

Explanations and advice that can be checked, for programs that flag students who may need support.

```bash
pip install xai-ed
```

On macOS, XGBoost and LightGBM also need `brew install libomp`.

## Is your explanation method right?

The simulator knows the true effect of every feature, so explanations can be marked like an exam:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xai_ed.groundtruth import make_course, score_explanations

course = make_course(n_train=1800, n_test=600, seed=0)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(course.X_train, course.y_train)

# Put your own method here: any (students × features) array will do
z = model[0].transform(course.X_test) - model[0].transform(course.background).mean(axis=0)
score = score_explanations(z * model[1].coef_[0], course.truth())["local"]["metrics"]
print(f"ranks the reasons as the truth does: {score['rank_correlation']:.2f}")  # 1 is perfect
print(f"students given a wrong reason: {score['wrong_reason']:.0%}")
```

## The whole pipeline

```bash
xai-ed run --n 600 --models logreg,ebm
```

This makes a class of simulated students, trains and calibrates the models, explains every prediction,
audits fairness and writes `outputs/report.md`. `xai-ed --help` lists the other commands.

The web app, the API and the notebooks are not in this package. They are in the
[repository](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions), which also has the
[documentation](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/tree/master/docs).

## Before you use it on anybody

It has been tested on simulated and public data, not in a university. Read
[what it is not for](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/docs/model-card.md) first. It must
not be used to punish, select or track students.

MIT licence.
