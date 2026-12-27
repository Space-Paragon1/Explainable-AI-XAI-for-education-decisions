# Settings

<!-- Written by scripts/reference.py from the code: change that, then run make reference -->

Set them as environment variables, or in a file `.env` in the folder where you start the software; [`.env.example`](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/.env.example) is a start. Lists are JSON: `XAI_ED_MODELS='["logreg", "ebm"]'`. `xai-ed config` prints the values in force. The commands take the most used ones as options.

## Paths

| Variable | Default | |
|---|---|---|
| `XAI_ED_DATA_DIR` | `data` in the project |  |
| `XAI_ED_OUTPUTS_DIR` | `outputs` in the project |  |

## Data and split

| Variable | Default | |
|---|---|---|
| `XAI_ED_N_STUDENTS` | `3000` |  |
| `XAI_ED_DATA_SEED` | `42` |  |

Simulator 2.0 scenario (baseline, new_cohort, device_loan) or the first, linear simulator (legacy); see xai_ed.simulator

| Variable | Default | |
|---|---|---|
| `XAI_ED_SCENARIO` | `baseline` | One of `baseline`, `new_cohort`, `device_loan`, `legacy`. |

Prediction time: the features as recorded by the end of this week of the 6-week measurement window (see xai_ed.weekly). 6, the whole window, is the simulator's own.

| Variable | Default | |
|---|---|---|
| `XAI_ED_PREDICTION_WEEK` | `6` |  |

Records an institution would hold: complete (none) or with the enrolment survey, placement check and weekly quizzes missing not at random (mnar; see xai_ed.missingness)

| Variable | Default | |
|---|---|---|
| `XAI_ED_MISSING_DATA` | `none` | One of `none`, `mnar`. |
| `XAI_ED_SPLIT_SEED` | `42` |  |
| `XAI_ED_TEST_SIZE` | `0.2` |  |

Students only the fairness report sees (0: report fairness on the test set)

| Variable | Default | |
|---|---|---|
| `XAI_ED_AUDIT_SIZE` | `0.2` |  |

## Models and the decision rule

| Variable | Default | |
|---|---|---|
| `XAI_ED_MODELS` | `["logreg", "rf", "xgb", "lgbm", "ebm", "gam", "scorecard"]` | Any of `logreg`, `rf`, `xgb`, `lgbm`, `ebm`, `gam`, `scorecard`. |
| `XAI_ED_RANDOM_STATE` | `42` |  |
| `XAI_ED_CALIBRATION_FOLDS` | `5` |  |
| `XAI_ED_BACKGROUND_SIZE` | `200` |  |
| `XAI_ED_HYPERPARAMETERS__LOGREG__C` | `1.0` | inverse L2 penalty |
| `XAI_ED_HYPERPARAMETERS__LOGREG__MAX_ITER` | `2000` |  |
| `XAI_ED_HYPERPARAMETERS__LOGREG__SOLVER` | `lbfgs` |  |
| `XAI_ED_HYPERPARAMETERS__RF__N_ESTIMATORS` | `300` |  |
| `XAI_ED_HYPERPARAMETERS__RF__MAX_DEPTH` | not set |  |
| `XAI_ED_HYPERPARAMETERS__RF__MIN_SAMPLES_SPLIT` | `4` |  |
| `XAI_ED_HYPERPARAMETERS__RF__MIN_SAMPLES_LEAF` | `2` |  |
| `XAI_ED_HYPERPARAMETERS__RF__MAX_FEATURES` | `sqrt` | One of `sqrt`, `log2`. |
| `XAI_ED_HYPERPARAMETERS__RF__N_JOBS` | `-1` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__N_ESTIMATORS` | `300` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__MAX_DEPTH` | `6` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__LEARNING_RATE` | `0.05` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__SUBSAMPLE` | `0.8` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__COLSAMPLE_BYTREE` | `0.8` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__N_JOBS` | `-1` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__MIN_CHILD_WEIGHT` | `1.0` |  |
| `XAI_ED_HYPERPARAMETERS__XGB__REG_LAMBDA` | `1.0` | L2 penalty on leaf values |
| `XAI_ED_HYPERPARAMETERS__LGBM__N_ESTIMATORS` | `300` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__MAX_DEPTH` | `6` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__LEARNING_RATE` | `0.05` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__SUBSAMPLE` | `0.8` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__COLSAMPLE_BYTREE` | `0.8` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__N_JOBS` | `-1` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__NUM_LEAVES` | `31` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__MIN_CHILD_SAMPLES` | `20` |  |
| `XAI_ED_HYPERPARAMETERS__LGBM__REG_LAMBDA` | `0.0` | L2 penalty on leaf values |
| `XAI_ED_HYPERPARAMETERS__LGBM__SUBSAMPLE_FREQ` | `0` |  |
| `XAI_ED_HYPERPARAMETERS__EBM__OUTER_BAGS` | `8` |  |
| `XAI_ED_HYPERPARAMETERS__EBM__INTERACTIONS` | `3` | pairwise terms; 0 for a pure GAM |
| `XAI_ED_HYPERPARAMETERS__EBM__LEARNING_RATE` | `0.015` |  |
| `XAI_ED_HYPERPARAMETERS__EBM__MAX_LEAVES` | `2` |  |
| `XAI_ED_HYPERPARAMETERS__EBM__MIN_SAMPLES_LEAF` | `4` |  |
| `XAI_ED_HYPERPARAMETERS__EBM__N_JOBS` | `-1` |  |
| `XAI_ED_HYPERPARAMETERS__GAM__N_KNOTS` | `6` |  |
| `XAI_ED_HYPERPARAMETERS__GAM__DEGREE` | `3` |  |
| `XAI_ED_HYPERPARAMETERS__GAM__SMOOTHING` | `0.01` | second-difference penalty |
| `XAI_ED_HYPERPARAMETERS__GAM__N_PENALTIES` | `20` | group-lasso penalties tried by CV |
| `XAI_ED_HYPERPARAMETERS__GAM__CV` | `5` |  |
| `XAI_ED_HYPERPARAMETERS__GAM__ONE_SE_RULE` | `true` |  |
| `XAI_ED_HYPERPARAMETERS__SCORECARD__N_BINS` | `4` |  |
| `XAI_ED_HYPERPARAMETERS__SCORECARD__MAX_FEATURES` | `6` |  |
| `XAI_ED_HYPERPARAMETERS__SCORECARD__MAX_POINTS` | `5` |  |

The operating point: how each threshold is chosen, on training data only (see xai_ed.policy). Only the active policy's parameters change the models; the others are still reported for comparison.

| Variable | Default | |
|---|---|---|
| `XAI_ED_DECISION_POLICY` | `recall` | One of `recall`, `cost`, `capacity`. |
| `XAI_ED_TARGET_AT_RISK_RECALL` | `0.8` |  |
| `XAI_ED_COST_MISSED_AT_RISK` | `5.0` | relative to one unneeded outreach |
| `XAI_ED_COST_UNNEEDED_OUTREACH` | `1.0` |  |
| `XAI_ED_OUTREACH_CAPACITY` | `0.2` | share of students advisors can reach |

Conformal prediction sets (see xai_ed.conformal): at level 1 - alpha for each outcome, a student whose set holds both outcomes is referred to a human

| Variable | Default | |
|---|---|---|
| `XAI_ED_CONFORMAL_ALPHA` | `0.1` |  |
| `XAI_ED_CONFORMAL_ALPHAS_REPORT` | `[0.05, 0.1, 0.15, 0.2, 0.3]` |  |

## Evaluation and explanations

| Variable | Default | |
|---|---|---|
| `XAI_ED_BOOTSTRAP_SAMPLES` | `2000` |  |
| `XAI_ED_CI_LEVEL` | `0.95` |  |
| `XAI_ED_CAPACITY_REPORT` | `[0.05, 0.1, 0.2]` |  |
| `XAI_ED_MATCHED_FLAG_RATE` | not set | None: training at-risk rate |
| `XAI_ED_CV_FOLDS` | `5` |  |
| `XAI_ED_CV_REPEATS` | `3` |  |
| `XAI_ED_RUN_CV` | `true` |  |
| `XAI_ED_RUN_LIME` | `true` |  |
| `XAI_ED_LIME_N` | `100` |  |
| `XAI_ED_LIME_NUM_SAMPLES` | `1000` |  |
| `XAI_ED_FAIRNESS__DISPARATE_IMPACT_MIN` | `0.8` | 80% rule |
| `XAI_ED_FAIRNESS__EQUAL_OPPORTUNITY_MAX_GAP` | `0.1` |  |
| `XAI_ED_FAIRNESS__DEMOGRAPHIC_PARITY_MAX_GAP` | `0.1` |  |

"How early can we predict?": the models refitted on the features of every week (None: every trained model)

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_TIMELINE` | `true` |  |
| `XAI_ED_TIMELINE_MODELS` | not set |  |

"What do missing records cost?": the models with no missing values, filled gaps with was-missing flags, filled gaps only, and trained on complete records only, compared on the same students (None: every trained model)

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_MISSING` | `true` |  |
| `XAI_ED_MISSING_MODELS` | not set |  |

"Is tuning worth it?": nested cross-validation on the training students. Each outer fold tunes every model on its own training part (tuning_trials Optuna trials, scored by an inner CV) and is scored next to the hand-set hyperparameters (None: every trained model). See xai_ed.tuning.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_NESTED` | `true` |  |
| `XAI_ED_NESTED_MODELS` | not set |  |
| `XAI_ED_NESTED_FOLDS` | `5` |  |
| `XAI_ED_NESTED_REPEATS` | `2` |  |
| `XAI_ED_INNER_FOLDS` | `3` |  |
| `XAI_ED_TUNING_TRIALS` | `20` |  |

Benchmarks on public datasets (see xai_ed.datasets and xai_ed.benchmark). Each is read from data_dir/external/<name>, where ``xai-ed fetch`` puts it, and listed as not downloaded when it is not there. None: every dataset, every model of ``models``.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_BENCHMARKS` | `true` |  |
| `XAI_ED_BENCHMARK_DATASETS` | not set |  |
| `XAI_ED_BENCHMARK_MODELS` | not set |  |

Repeats of the cross-validation, for datasets too small for one test set

| Variable | Default | |
|---|---|---|
| `XAI_ED_BENCHMARK_REPEATS` | `5` |  |

Are the explanations right? (see xai_ed.quality) Scored against the simulator's true effects on the test students, with the quality_top_k most important features as the reasons given, then repeated on quality_cohorts freshly simulated courses (0: skip), because a different class would have trained different models. None: every model.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_QUALITY` | `true` |  |
| `XAI_ED_QUALITY_TOP_K` | `3` |  |
| `XAI_ED_QUALITY_COHORTS` | `10` |  |
| `XAI_ED_QUALITY_MODELS` | not set |  |

Do explanations hold up where the truth is not known? (see xai_ed.explanation_checks) On the main dataset and on every benchmark dataset, for checks_students test students: do the reasons drive the prediction, and do they stay the same when the model is fitted again on checks_refits random halves of the training students? checks_removal_students of them for the slower first question. It also uses quality_top_k, and the fresh courses of quality_cohorts to measure what the checks are worth. None: every model.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_CHECKS` | `true` |  |
| `XAI_ED_CHECKS_STUDENTS` | `200` |  |
| `XAI_ED_CHECKS_REMOVAL_STUDENTS` | `100` |  |
| `XAI_ED_CHECKS_REFITS` | `8` |  |
| `XAI_ED_CHECKS_MODELS` | not set |  |

How sure is each student's explanation? (see xai_ed.confidence) Every trained model is fitted again on confidence_refits random halves of the training students; the spread of a SHAP value over them gives its range. confidence_courses simulated courses test whether the ranges hold what they promise (0: skip the test).

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_CONFIDENCE` | `true` |  |
| `XAI_ED_CONFIDENCE_REFITS` | `20` |  |
| `XAI_ED_CONFIDENCE_COURSES` | `5` |  |

More ways to explain, each one tested (see xai_ed.methods): rules for the first methods_students test students, SHAP values that account for related features for the first methods_related, a small tree that imitates each model, and effect curves.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_METHODS` | `true` |  |
| `XAI_ED_METHODS_STUDENTS` | `200` |  |
| `XAI_ED_METHODS_RELATED` | `30` |  |

Who is missed and who is flagged without need, and what would help? (see xai_ed.equity_audit) Every model is audited; the mitigations are tried on equity_models, trained on equity_courses simulated courses and judged on equity_fresh new students. The missing-data stage judges the same models that way on records with gaps.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_EQUITY` | `true` |  |
| `XAI_ED_EQUITY_MODELS` | `["logreg", "xgb"]` | Any of `logreg`, `rf`, `xgb`, `lgbm`, `ebm`, `gam`, `scorecard`. |
| `XAI_ED_EQUITY_COURSES` | `5` |  |
| `XAI_ED_EQUITY_FRESH` | `20000` |  |

Advice that asks for the least effort and holds up (see xai_ed.recourse_audit): it must work for the model and most of advice_refits refits on half the students. Compared with other ways to find advice, and between groups, on advice_courses simulated courses of advice_students test students each (0: skip the comparison). None: every model.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_ADVICE` | `true` |  |
| `XAI_ED_ADVICE_REFITS` | `10` |  |
| `XAI_ED_ADVICE_COURSES` | `5` |  |
| `XAI_ED_ADVICE_STUDENTS` | `1000` |  |
| `XAI_ED_ADVICE_MODELS` | not set |  |

What models give away about their students, and what a guarantee costs (see xai_ed.privacy): draws of the noise per level, and how many students must look alike in an export.

| Variable | Default | |
|---|---|---|
| `XAI_ED_RUN_PRIVACY` | `true` |  |
| `XAI_ED_PRIVACY_DRAWS` | `200` |  |
| `XAI_ED_EXPORT_K` | `10` |  |

Use by people (see xai_ed.access, oversight, narrative and caseload). Without a key file everything is open: fine on your own computer, never on a server.

| Variable | Default | |
|---|---|---|
| `XAI_ED_API_KEYS_FILE` | not set |  |
| `XAI_ED_RATE_LIMIT_PER_MINUTE` | `120` |  |
| `XAI_ED_NARRATIVE_WRITER` | not set | "module:function"; None: the built-in sentences |

Or a language model behind any server that speaks the common chat format (see xai_ed.writer): its address up to /v1, a model it has, and a file with the key if it wants one. writer_options go into each request as they are, such as {"temperature": 0.3}.

| Variable | Default | |
|---|---|---|
| `XAI_ED_WRITER_URL` | not set |  |
| `XAI_ED_WRITER_MODEL` | not set |  |
| `XAI_ED_WRITER_KEY_FILE` | not set |  |
| `XAI_ED_WRITER_TIMEOUT` | `30` | seconds, for the whole answer |
| `XAI_ED_WRITER_OPTIONS` | `{}` |  |
| `XAI_ED_ADVISOR_CAPACITY` | not set | students an advisor can see today |
| `XAI_ED_LIVE_MODEL` | `ebm` | the model whose results students see. One of `logreg`, `rf`, `xgb`, `lgbm`, `ebm`, `gam`, `scorecard`. |

The folder of a study (see xai_ed.study). While it is set, anybody can open the study's own pages, and everything else needs a key even without a key file.

| Variable | Default | |
|---|---|---|
| `XAI_ED_STUDY_DIR` | not set |  |

How Canvas or Moodle may open this software (see xai_ed.lti). Needs a key otherwise, too.

| Variable | Default | |
|---|---|---|
| `XAI_ED_LTI_FILE` | not set |  |

A public demonstration with simulated students: open to everybody, and nothing is saved

| Variable | Default | |
|---|---|---|
| `XAI_ED_DEMO` | `false` |  |

Your own datasets, as "module:NAME" of a DatasetAdapter (see docs/datasets.md)

| Variable | Default | |
|---|---|---|
| `XAI_ED_DATASET_ADAPTERS` | `[]` |  |

Processes for cross-validation, tuning and benchmarks (-1: every core). Models are fitted on one thread each there, so this changes how long a run takes, never its results.

| Variable | Default | |
|---|---|---|
| `XAI_ED_WORKERS` | `-1` |  |

## Logging

| Variable | Default | |
|---|---|---|
| `XAI_ED_LOG_LEVEL` | `INFO` |  |
| `XAI_ED_LOG_FORMAT` | `text` | One of `text`, `json`. |
