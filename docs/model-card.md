# Model Card: XAI-ED early-warning models

This card follows [Mitchell et al. (2019)](https://doi.org/10.1145/3287560.3287596). It covers the
seven models `make all` trains. The numbers come from that run; `outputs/report.md` has
all of them, with intervals.

## What it is

| | |
|---|---|
| Task | Estimate the probability that a student will master the course, six weeks in, and flag those who may need support |
| Models | Glass boxes: logistic regression, sparse GAM, Explainable Boosting Machine, points scorecard. Black boxes: Random Forest, XGBoost, LightGBM |
| Inputs | Ten course records: study time, practice, quizzes, hints, attendance, days since last activity, a stress survey, prerequisites, device reliability |
| Not inputs | Gender, socioeconomic status, first-generation status. They are used only to check for unfairness |
| Output | A calibrated probability, a flag, a refer-to-a-human signal, reasons, and advice |
| Threshold | Chosen on training students so that 80% of those at risk are flagged |
| Versions | Each model file has a manifest with its SHA-256, data hash, settings, code version and library versions |
| Licence | See `LICENSE` |

## Intended use

Helping a trained advisor decide **whom to offer support first**, in a course like the one the
model was trained on. The advisor decides; the model supplies an order, reasons and options.

It is also meant for research on explanations, and for teaching.

**The shipped models are trained on simulated students. Do not use them on real ones.** An
institution must train on its own records, repeat every check on this card, and run a pilot
first.

## Out of scope

Do not use these models, or models trained with this code, to:

- **punish**: grades, probation, dismissal, loss of funding or housing, disciplinary action;
- **select**: admissions, scholarships, or who may take a course;
- **track**: sort students into ability groups or steer them away from a subject;
- **judge staff** by the predictions made about their students;
- **decide alone**: no action should follow from a flag that no person has looked at;
- **watch**: collect more about students than the course already records.

The software has no function for any of these. A flag is not a fact about a student: of those
given a probability of 0.4, four in ten do master the course.

## How good it is

On 600 simulated test students (23% at risk). *Truth* decides with the probabilities the
outcomes were drawn from, so no model can be expected to beat it.

| Model | ROC-AUC [95% CI] | At-risk students flagged | Flags that are right | Calibration error |
|---|---|---|---|---|
| Logistic regression | 0.788 [0.742, 0.831] | 77% | 38% | 0.030 |
| Random Forest | 0.783 [0.737, 0.829] | 75% | 37% | 0.029 |
| XGBoost | 0.786 [0.738, 0.831] | 83% | 37% | 0.022 |
| LightGBM | 0.788 [0.744, 0.832] | 84% | 35% | 0.023 |
| EBM | 0.794 [0.749, 0.836] | 71% | 39% | 0.048 |
| Sparse GAM | 0.786 [0.741, 0.830] | 75% | 39% | 0.047 |
| Scorecard | 0.743 [0.697, 0.788] | 79% | 33% | 0.052 |
| *Truth* | 0.798 [0.752, 0.841] | 78% | 40% | 0.026 |

**About six flags in ten are false alarms, even with perfect knowledge.** That is the price of
finding four at-risk students in five, and the reason a flag may only ever lead to an offer.

On real students, the best model reaches 0.72 after two weeks and 0.79 after eight in the Open
University data, and 0.79 at the start of the year and 0.97 after two graded periods in the UCI
data. The last is easy: the third grade is mostly predicted by the second.

**Recommended: a glass box.** The EBM matches the best black box on accuracy, and the glass
boxes' explanations are closer to the truth.

## Who it fails

Two harms count: *missed support* (at risk, not flagged) and a *needless flag* (on track,
flagged). On 600 audit students that no other stage reads:

- **First-generation students are flagged without need more often**, by 18 to 22 points in
  every model. This is more than chance explains.
- **At-risk high-SES students are missed more often than low-SES ones**: by 30 points for logistic
  regression, 25 for LightGBM and 26 for the EBM, again more than chance explains. For the other
  models it is undecided. Low-SES students, in turn, tend to be flagged without need more often
  (7 to 12 points, which chance could explain).
- **Gender** shows no gap that chance cannot explain.
- Combinations of all three groups are too small to judge for missed support.

**Most of the gap is not the model's fault, and that does not make it fair.** On 20,000 new
students, deciding with the true probabilities still leaves gaps of 15 and 16 points between
SES thirds, because the groups are at risk at different rates. One threshold cannot give both
equal error rates.

**"I cannot tell" is less reliable for some.** The refer-to-a-human signal is built to be right for 90% of
students overall. Within groups it holds for 84–89% of at-risk high-SES students and, for every model but the
scorecard, 85–87% of on-track low-SES students.

**A missing record counts against a student who is on track.** On simulated courses, six in ten of them
are flagged without need when their survey, placement check or a quiz is missing, and five in ten had it been
there. The gap adds about the same in every group, but low-SES and first-generation students have gaps more
often. Ask for the record before acting on the flag.

The records also give groups away: from the ten inputs, low SES and first-generation status can
be guessed with an ROC-AUC of 0.69. Leaving demographics out does not make a model blind to them.

[Responsible use](responsible-use.md) lists what was tried to narrow the gaps, and what it cost.

## What the reasons are worth

- SHAP values are exact for the model. They are not exact for the world: an exact explanation of
  a wrong model is a wrong explanation.
- Every reason carries a range, from 20 models refitted on random halves of the class. For the GAM and logistic regression the
  main reason nearly always holds; for LightGBM it holds for one student in three.
- Reasons say what the model used, not what caused the outcome.
- Advice is judged on what would truly happen. The plans shown raise the true probability by 6 to
  24 points on average, depending on the model, for the flagged students every method can advise.

## What it gives away

An attacker who can query a model can sometimes tell whether a student was in its training data.
The attack scores 0.52–0.53 (0.5 is guessing) for logistic regression, the GAM, the EBM and the
scorecard; 0.61 for XGBoost and LightGBM; and 0.67 for Random Forest.

## Before using it anywhere

1. Train on your own students, and check that the outcome means what you think it means.
2. Run `xai-ed equity` and `xai-ed advice`, and write down which trade-off you chose and why.
3. Set up access keys, the decision log and a way for students to object
   ([operations](operations.md)).
4. Check every new class with `xai-ed monitor`.
5. Go through the checklist in [responsible use](responsible-use.md) with your data protection
   officer.
