<!-- Written by scripts/paper.py from paper.md.in and the results. Edit paper.md.in, not paper.md. -->

# An exact explanation of a wrong model: scoring reasons and advice in educational early warning

Alex Chidera Umeasalugo

*Draft. Not peer reviewed, not submitted.*

## Abstract

Early-warning systems tell advisors which students may fail, and more and more often why, and what
the student should change. Whether those reasons and that advice are right is rarely tested, because
real data do not say why a student struggled. We build a benchmark in which they do: a simulated
course with a known causal structure, on which every student's true reasons and the true result of
following any advice can be computed. We score 7 models, from a points scorecard to
gradient boosting, on 10 simulated courses, and repeat every check that needs no ground
truth on two public datasets. Three findings stand out. (1) SHAP values, exact for the model, can
be wrong about the world: with ordinary hyperparameters, gradient boosting gives 27% of
students at least one false main reason, and ranks reasons no better than a single list for
everyone. (2) Counterfactual advice promises more than it delivers: 48% of the
promised gain for LightGBM, against 99% for an Explainable Boosting Machine. (3) The
effort that advice asks for is unequal: students of low socioeconomic status are asked for
1.5 to 1.9 times as much, and support from the institution removes 27% to 54% of
that gap. The best glass-box model explains itself better than the best black box, at no cost in
accuracy.

## 1. Introduction

A flag alone helps nobody. So systems that predict which students are at risk now show feature
attributions, mostly SHAP (Lundberg and Lee, 2017) or LIME (Ribeiro et al., 2016), and
counterfactual advice (Wachter et al., 2018). An advisor who reads "low attendance" will talk about
attendance. If the reason is false, the talk is wasted; if the advice does not work, a student has
worked for nothing.

Explanations are usually judged by whether they are faithful *to the model*. Exact methods are, by
construction. But the advisor's question is about the *student*. The two agree only as far as the
model is right, not only in its predictions but also in how it gets there.

We ask:

- **RQ1** How often are the reasons that a model gives true?
- **RQ2** What does a student gain who follows the advice?
- **RQ3** Who has to make the effort, and what can an institution do about it?
- **RQ4** What can be checked on real students, where the truth is unknown?

## 2. Related work

**Judging explanations.** Methods often disagree (Krishna et al., 2024), also about students: five
explainers applied to the same models of the same online courses did not agree on what mattered (Swamy et
al., 2022), nor did university teachers on which explanation to trust (Swamy et al., 2023). Synthetic data
with known effects are used to score attributions in general (Liu et al., 2021; Agarwal et al., 2022). We
simulate students, whose circumstances cause their behaviour, and add the second half: advice, scored by
its true effect.

**Glass boxes.** Rudin (2019) argues that for high-stakes decisions, explaining a black box is worse
than using a model that can be read. We measure one part of that claim.

**Recourse.** Ustun et al. (2019) search for the least costly change that flips a decision; Karimi et al.
(2021) argue that it must follow causal effects. Gupta et al. (2019) equalise the distance to the
decision between groups. We measure effort in places in the class, and ask what happens when the
institution moves first.

**Fairness.** When groups are at risk at different rates, no calibrated score can have equal error
rates (Kleinberg et al., 2017; Chouldechova, 2017). We quantify how much of a gap this explains.

## 3. The benchmark

**The course.** A structural causal model draws 3,000 students: circumstances (socioeconomic
status, first-generation status), what follows from them (device, stress, preparation), behaviour
(study time, practice, attendance) and the outcome, mastery. The log-odds of mastery are nearly
additive, with diminishing returns and one interaction. The outcome is drawn from the true
probability, so perfect prediction is impossible: the truth itself has an ROC-AUC of 0.80.
Demographics are never model inputs.

**True reasons.** The true Shapley values of the outcome model, for every student, with the same
background as the explanations. We score the ranking of a student's reasons (Kendall's τ), and count
students given a *wrong reason*: one of the three main ones that truly has no effect or the opposite
one. The baseline gives everyone the model's average ranking.

**True gain.** The rise in the *true* probability once a student has followed the advice. *Delivered* is
the true rise divided by the promised one.

**Effort.** How many places in the class a change is: from the 40th to the 60th percentile is 20 points.
Learning missed prerequisites counts double. A group's *burden* is the effort asked of its average
member, those who are not flagged included.

**Models.** Glass boxes: logistic regression, a sparse additive model, an Explainable Boosting Machine
(EBM) and a points scorecard. Black boxes: Random Forest, XGBoost and LightGBM. All are calibrated;
thresholds flag 80% of at-risk students in training. We use hand-set hyperparameters and ones
tuned by nested search.

**Uncertainty.** Everything is repeated on newly simulated courses with newly trained models. Intervals
are 95% t-intervals over courses. The best glass box and the best black box are each chosen by
training performance, and compared with Holm correction.

## 4. Results

### 4.1 Exact explanations can be wrong

| Model | τ | One list for all, τ | Given a wrong reason | Advice delivered |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.61 (0.61) | 0.42 (0.43) | 10% (10%) | 86% (86%) |
| Random Forest | 0.51 (0.55) | 0.44 (0.45) | 12% (11%) | 72% (92%) |
| XGBoost | 0.37 (0.55) | 0.42 (0.43) | 22% (8%) | 55% (76%) |
| LightGBM | 0.38 (0.60) | 0.39 (0.45) | 27% (4%) | 48% (78%) |
| Explainable Boosting | 0.61 (0.58) | 0.44 (0.46) | 8% (6%) | 99% (90%) |
| Sparse GAM | 0.63 (0.67) | 0.45 (0.45) | 3% (2%) | 91% (96%) |
| Points Scorecard | 0.39 (0.54) | 0.37 (0.43) | 17% (12%) | 18% (20%) |

*Means over 10 courses; in brackets, with tuned hyperparameters. τ: agreement with the true
ranking of reasons.*

LightGBM's reasons rank no better (τ = 0.38) than one list for everyone (0.39). SHAP
is not at fault: it reports what the model learned, and the model learned noise. Tuning raises τ to
0.60, and ROC-AUC by only 0.03. **Someone who looks only at accuracy would
hardly notice that the explanations were wrong.**

The best glass box (Explainable Boosting) beats the best black box (Random Forest) by 0.10 [0.07, 0.13] in τ, and delivers
27 [21, 33] points more of what its advice promises. Tuned, the differences are 0.07 [0.04, 0.10]
and 18 [10, 26].

### 4.2 Advice keeps part of its promise

A search for the change that most raises a *model's* prediction finds the model's mistakes as readily
as the student's needs. Searching for the *least effort* instead, following knock-on effects, and
asking that 90% of refitted models agree, changes what is found:

| Model | Search | Finds advice | Effort | Gain | Gain per 10 effort | Holds |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Greedy | 100% | 74 | 22 | 3.0 | 90% |
| Logistic Regression | Least effort, robust | 97% | 59 | 22 | 3.8 | 77% |
| Random Forest | Greedy | 58% | 35 | 14 | 3.9 | 53% |
| Random Forest | Least effort, robust | 89% | 42 | 17 | 4.1 | 72% |
| XGBoost | Greedy | 60% | 29 | 9 | 3.1 | 47% |
| XGBoost | Least effort, robust | 94% | 39 | 13 | 3.4 | 57% |
| LightGBM | Greedy | 53% | 23 | 7 | 2.8 | 45% |
| LightGBM | Least effort, robust | 94% | 35 | 11 | 3.2 | 55% |
| Explainable Boosting | Greedy | 93% | 72 | 22 | 3.1 | 68% |
| Explainable Boosting | Least effort, robust | 94% | 59 | 23 | 3.9 | 74% |
| Sparse GAM | Greedy | 96% | 78 | 24 | 3.1 | 90% |
| Sparse GAM | Least effort, robust | 97% | 63 | 24 | 3.8 | 87% |
| Points Scorecard | Greedy | 10% | 10 | 2 | 2.5 | 73% |
| Points Scorecard | Least effort, robust | 90% | 29 | 6 | 2.0 | 87% |

*5 courses. Finds advice: share of flagged students. Gain: true rise in the probability of
mastery, in points. Holds: share for whom it also works in a model trained on another class.*

For all models but logistic regression more students get advice, and for tree models it holds for
another class more often. For logistic regression and the additive model it holds *less* often: the greedy search asks for more than is
needed, and what is spare protects against a change of model.

### 4.3 The burden is unequal, and the institution can carry some of it

| Model | Low SES | High SES | Gap | Gap with support |
| --- | --- | --- | --- | --- |
| Logistic Regression | 43 | 23 | 20 | 13 |
| Random Forest | 42 | 25 | 17 | 8 |
| XGBoost | 43 | 24 | 19 | 10 |
| LightGBM | 41 | 22 | 19 | 10 |
| Explainable Boosting | 45 | 24 | 21 | 12 |
| Sparse GAM | 42 | 25 | 17 | 11 |
| Points Scorecard | 46 | 30 | 16 | 11 |

*Effort asked of the average member of a group. With support: after the institution has lent devices,
tutored on prerequisites and eased deadlines where needed.*

The gap remains for a model that knows the true probabilities (17 points). It comes mostly
from unequal circumstances, not from the model. Support removes 27% to 54% of it, depending on the model.

The same holds for error rates. Between thirds of socioeconomic status, deciding with the true
probabilities leaves gaps of 15 points in missed support and 16
in needless flags. Trained models lie close to that.

### 4.4 Real students

| Data | When | Best glass box | Best black box |
| --- | --- | --- | --- |
| Open University (OULAD) | End of week 2 | Explainable Boosting 0.721 | XGBoost 0.720 |
| Open University (OULAD) | End of week 4 | Explainable Boosting 0.753 | XGBoost 0.751 |
| Open University (OULAD) | End of week 8 | Sparse GAM 0.790 | Random Forest 0.791 |
| UCI Student Performance | Start of the year | Sparse GAM 0.787 | Random Forest 0.741 |
| UCI Student Performance | After the first period | Sparse GAM 0.948 | Random Forest 0.937 |
| UCI Student Performance | After the second period | Sparse GAM 0.971 | Random Forest 0.963 |

*ROC-AUC on students of a later course (OULAD) or in cross-validation (UCI).*

Here, too, the best glass box is about as accurate as the best black box. What can be checked without
a ground truth, such as whether refitted models give the same reasons, is in the repository.

## 5. Limitations

- **One kind of world.** The simulated outcome is nearly additive, which suits additive models. With
  strong interactions the glass boxes could lose.
- **Invented sizes.** The simulator's effects are plausible, not estimated. Only comparisons between
  methods should be read from it, not sizes.
- **Effort is not effort.** Places in the class ignore that an hour costs a student with a job more. The
  true inequality is probably larger.
- **Nobody was asked.** Whether advisors decide better with these explanations is unknown. A study is
  designed (`docs/study/protocol.md`), not carried out.

## 6. What follows

Check reasons against a known truth before showing them to anyone. Prefer a model that can be read
unless a black box shows a gain. Judge advice by what it does, not by whether it flips the prediction.
Before asking a student to change, ask what the institution can.

## Ethics

All simulated students are invented. The public datasets were anonymised by their publishers and are used
under CC BY 4.0. No person took part. The software is meant to help offer support; its model card
forbids punitive use, selection and tracking.

## Reproducibility

`make all` computes every number here from a seed. `make paper` puts them into this text. The benchmark
can score any explanation method: see `docs/explanation-benchmark.md`.

## References

- Agarwal, C., Krishna, S., Saxena, E., Pawelczyk, M., Johnson, N., Puri, I., Zitnik, M., Lakkaraju, H. (2022). OpenXAI: Towards a transparent evaluation of model explanations. *NeurIPS Datasets and Benchmarks*. arXiv:2206.11104.
- Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data* 5(2), 153–163. arXiv:1703.00056.
- Cortez, P., Silva, A. (2008). Using data mining to predict secondary school student performance. *5th Future Business Technology Conference (FUBUTEC)*, 5–12. hdl:1822/8024.
- Gupta, V., Nokhiz, P., Roy, C. D., Venkatasubramanian, S. (2019). Equalizing recourse across groups. arXiv:1909.03166.
- Karimi, A.-H., Schölkopf, B., Valera, I. (2021). Algorithmic recourse: from counterfactual explanations to interventions. *FAccT*, 353–362. doi:10.1145/3442188.3445899.
- Kleinberg, J., Mullainathan, S., Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. *ITCS*, 43:1–43:23. doi:10.4230/LIPIcs.ITCS.2017.43.
- Krishna, S., Han, T., Gu, A., Wu, S., Jabbari, S., Lakkaraju, H. (2024). The disagreement problem in explainable machine learning: A practitioner's perspective. *Transactions on Machine Learning Research*. arXiv:2202.01602.
- Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data* 4, 170171. doi:10.1038/sdata.2017.171.
- Liu, Y., Khandagale, S., White, C., Neiswanger, W. (2021). Synthetic benchmarks for scientific research in explainable machine learning. *NeurIPS Datasets and Benchmarks*. arXiv:2106.12543.
- Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 4765–4774. arXiv:1705.07874.
- Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. *KDD*. doi:10.1145/2939672.2939778.
- Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence* 1, 206–215. doi:10.1038/s42256-019-0048-x.
- Swamy, V., Radmehr, B., Krco, N., Marras, M., Käser, T. (2022). Evaluating the explainers: Black-box explainable machine learning for student success prediction in MOOCs. *EDM*. arXiv:2207.00551.
- Swamy, V., Du, S., Marras, M., Käser, T. (2023). Trusting the explainers: Teacher validation of explainable artificial intelligence for course design. *LAK*. doi:10.1145/3576050.3576147.
- Ustun, B., Spangher, A., Liu, Y. (2019). Actionable recourse in linear classification. *FAT\**, 10–19. doi:10.1145/3287560.3287566.
- Wachter, S., Mittelstadt, B., Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law & Technology* 31(2), 841–887.
