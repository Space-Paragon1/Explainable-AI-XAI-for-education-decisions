# API

<!-- Written by scripts/reference.py from the code: change that, then run make reference -->

Send your key as `Authorization: Bearer xai_…`. A key with the role `admin` may call everything. [Operations](../operations.md#the-api) has the short version, and a running server shows this list at `/docs`, where you can try it.

| Status | Meaning |
|---|---|
| 401, 403 | No valid key; a key that does not allow this |
| 404 | No such student, model or result |
| 409 | Somebody was faster, or this has been answered |
| 413, 422 | Too large; a value that cannot be used, and why |
| 429 | Too many requests: wait as long as `Retry-After` says |

## Operations

### GET `/healthz`

**Is the process alive?**

Who: anybody, without a key.

### GET `/readyz`

**Can it answer?**

503 until the data and at least one verified model are loaded.

Who: anybody, without a key.

### GET `/metrics`

**Request counts and times for Prometheus.**

Who: researcher.

## Screens

### GET `/v1/me`

**Whose key is this, and what may they see?**

The role decides which area of the web app opens. Students are told nothing else.

Who: student, advisor, equity, researcher.

### GET `/v1/queue`

**Every flagged student and what was decided.**

Like ``/caseload``, but students stay in it once somebody has decided, with that decision.
``today`` marks the day's list, which does not change while an advisor works through it.

Who: advisor.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |
| `order` | query | `need`, `reach` | Default `need`. |
| `capacity` | query | integer ≥ 1 or null |  |

### GET `/v1/flagged`

**The flagged students, for research.**

Estimates, groups and effort; nothing an advisor decided or a student said.

Who: researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |

### GET `/v1/students/{student_id}`

**Everything about one student.**

The record, the reasons and how firm they are, the plan and the weeks. Decisions and
objections are added for advisors only.

Who: advisor, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |
| `model` | query | string | Which model |

### POST `/v1/students/{student_id}/what-if`

**The estimate after a change.**

Nothing is saved. A change also moves what it is known to lead to.

Who: advisor, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |

Send: [WhatIfRequest](#whatifrequest)

### GET `/v1/students/{student_id}/page`

**A student's own page.**

From the model in use (``XAI_ED_LIVE_MODEL``); no score, label or comparison.

Who: advisor, student.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |
| `language` | query | `en`, `es`, `fr` | Default `en`. |

## Predictions

### POST `/v1/batch`

**Predict for up to 1,000 students.**

Who: advisor, researcher.

Send: [BatchRequest](#batchrequest)

Answer (200): [BatchResponse](#batchresponse)

### POST `/v1/batch/csv`

**Predict for a class list sent as CSV.**

The body is the file itself (``Content-Type: text/csv``) with ``student_id`` and every
feature. Rows that cannot be used are left out and listed under ``problems``.

Who: advisor, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |

Answer (200): [BatchResponse](#batchresponse)

### POST `/v1/jobs/lime`

**A LIME explanation in the background.**

LIME takes seconds; ask ``GET /v1/jobs/{id}`` for the result.

Who: advisor, researcher.

Send: [LIMERequest](#limerequest)

Answer (202): [Job](#job)

### GET `/v1/jobs/{job_id}`

**Is a job done?**

Who: advisor, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `job_id` | path | string |  |

Answer (200): [Job](#job)

### POST `/v1/predict`

**Predict mastery probability for a student.**

Calibrated P(mastery), the flag and risk tier, and the conformal prediction set:
``conformal.refer_to_human`` is true when the set holds both outcomes (or none) at
the configured level, i.e. the model cannot tell and an advisor should decide.

Who: advisor, researcher.

Send: [PredictRequest](#predictrequest)

Answer (200): [Prediction](#prediction)

### POST `/v1/explain/shap`

**SHAP explanation for a student.**

Exact SHAP values for the submitted features, computed live (TreeExplainer,
LinearExplainer or the glass boxes' closed form take milliseconds). Values are in
calibrated log-odds of mastery:
``base_value + sum(shap_values)`` equals the model's log-odds for this student.
``groups`` adds them up over what the student does, knows and lives with. With the
``student_id`` of a test student, ``confidence`` holds each value's margin (half its
range), whether its direction is firm, and how often refitted models agree.

Who: advisor, researcher.

Send: [ExplainSHAPRequest](#explainshaprequest)

### POST `/v1/explain/rule`

**The few facts that decide a student's prediction.**

A rule of at most three conditions the student meets. ``precision`` is the share of the
training students who meet it that the model decides the same way; ``found`` is false when
no rule reaches 95% with confidence, and the most precise one is returned.

Who: advisor, researcher.

Send: [ExplainRequest](#explainrequest)

### POST `/v1/explain/similar`

**What similar students who succeeded did.**

Medians over the training students most like this one in what they cannot change, those who
succeeded next to those who did not. Groups only: no individual student is described.

Who: advisor, researcher.

Send: [SimilarRequest](#similarrequest)

### POST `/v1/explain/interactions`

**Which pairs of features matter together.**

Exact Shapley interaction values in log-odds, strongest pair first: what a pair adds
beyond each feature on its own. Empty for a model that adds its features up.

Who: advisor, researcher.

Send: [ExplainRequest](#explainrequest)

### POST `/v1/explain/counterfactual`

**Counterfactual — minimal edits to flip prediction.**

Who: advisor, researcher.

Send: [CounterfactualRequest](#counterfactualrequest)

### POST `/v1/explain/lime`

**LIME local explanation for a student.**

Who: advisor, researcher.

Send: [LIMERequest](#limerequest)

## Students

### GET `/v1/caseload`

**Whom to see first.**

The flagged students nobody has decided about yet; those who contested their flag first.
``order`` is ``need`` (least likely to reach mastery) or ``reach`` (least effort left).

Who: advisor.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |
| `order` | query | `need`, `reach` | Default `need`. |
| `capacity` | query | integer ≥ 1 or null |  |

Answer (200): [CaseloadRow](#caseloadrow)

### GET `/v1/students/{student_id}/narrative`

**A student's explanation in sentences.**

Every sentence is checked against the explanation it describes. The student version says
nothing about circumstances a student did not choose, and gives no score.

Who: advisor, student.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |
| `model` | query | string | Which model |
| `audience` | query | `student`, `advisor` | Default `student`. |
| `language` | query | `en`, `es`, `fr` | Default `en`. |

Answer (200): [NarrativeResponse](#narrativeresponse)

### GET `/v1/students/{student_id}/advice`

**The least effort that would help.**

Up to three plans, whether refitted models agree with them, and what the institution can
do first. 404 for a student who is not flagged.

Who: advisor.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |
| `model` | query | string | Which model |

### GET `/v1/students/{student_id}/report.pdf`

**A student's page as PDF.**

Who: advisor, student.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |
| `model` | query | string | Which model |
| `audience` | query | `student`, `advisor` | Default `student`. |
| `language` | query | `en`, `es`, `fr` | Default `en`. |

## Results

### GET `/v1/class/report.pdf`

**The class as PDF, naming nobody.**

Who: advisor, equity, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |

### GET `/v1/equity`

**Who is missed, who is flagged without need, what would help.**

Who: advisor, equity, researcher.

### GET `/v1/advice-quality`

**Is the advice worth its effort, and whom does it burden?**

Who: advisor, equity, researcher.

### GET `/v1/models/{name}/curves`

**Calibration, ROC and what a threshold does.**

Who: advisor, equity, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `name` | path | string |  |

### GET `/v1/advice/effort`

**What the plans ask of each group.**

Median effort of this class's plans, alone and once support is in place.

Who: advisor, equity, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |

### GET `/v1/privacy`

**What the models give away about their students.**

Who: advisor, equity, researcher.

### GET `/v1/monitoring`

**Every check of a new class, oldest first.**

Who: advisor, equity, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string or null |  |

### GET `/v1/models/metrics`

**Metrics for all available models on test set.**

Who: advisor, equity, researcher.

### GET `/v1/leaderboard`

**The models on every dataset, simulated and public.**

One board per dataset and prediction point, with confidence intervals and the best
glass box tested against the best black box. Public datasets that have not been
downloaded are listed under ``datasets`` with ``"status": "not_downloaded"``.

Who: advisor, equity, researcher.

### GET `/v1/explanation-quality`

**Are the explanations and the advice right?**

Every model's explanations and counterfactual advice scored against the simulator's
truth, on the test students and on freshly simulated courses. 404 when the quality
stage has not run, or was skipped because the data has no such truth.

Who: advisor, equity, researcher.

### GET `/v1/explanation-checks`

**Do the explanations hold up, on real students too?**

Checks that need no known truth, for every model on the main dataset and on each
downloaded public one: do the reasons given drive the prediction, and do they stay the
same when the model is fitted again? ``validity`` says how well each check goes together
with being right, measured on simulated courses. 404 when the checks stage has not run.

Who: advisor, equity, researcher.

### GET `/v1/explanation-confidence`

**How sure are the explanations?**

For every model, how firm its explanations of the test students are, and whether the
ranges keep their promise on simulated courses. 404 when the stage has not run.

Who: advisor, equity, researcher.

### GET `/v1/explanation-methods`

**Rules, a small tree and effect curves, each tested.**

For every model: how often a short rule decides a prediction and whether it holds for new
students, a small tree that imitates the model and its fidelity, the effect curve of each
feature, and SHAP values that account for related features. 404 when the stage has not run.

Who: advisor, equity, researcher.

### GET `/v1/models/{name}/manifest`

**Provenance of a trained model.**

Who: advisor, equity, researcher.

| Parameter | Where | Type | |
|---|---|---|---|
| `name` | path | string |  |

### POST `/v1/fairness`

**Group-level fairness analysis.**

Who: advisor, equity, researcher.

Send: [FairnessRequest](#fairnessrequest)

### POST `/v1/models/compare`

**Do two models differ? DeLong's AUC test and McNemar at a matched flag rate.**

Who: advisor, equity, researcher.

Send: [CompareRequest](#comparerequest)

## Oversight

### POST `/v1/decisions`

**Agree with a flag or overrule it.**

Kept in an append-only log. Deciding against the model needs one of the reasons in
``xai_ed.oversight.REASONS``.

Who: advisor.

Send: [DecisionRequest](#decisionrequest)

### POST `/v1/students/{student_id}/contest`

**This does not reflect my situation.**

Stays open until somebody answers it, and puts the student first in the caseload.

Who: advisor, student.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |

Send: [ContestRequest](#contestrequest)

### GET `/v1/students/{student_id}/contests`

**A student's contests and the answers.**

Who: advisor, student.

| Parameter | Where | Type | |
|---|---|---|---|
| `student_id` | path | string |  |

### GET `/v1/contests`

**Every contest, with its answer if it has one.**

Who: advisor.

### POST `/v1/contests/{contest_id}/answer`

**Answer a contest.**

Who: advisor.

| Parameter | Where | Type | |
|---|---|---|---|
| `contest_id` | path | string |  |

Send: [AnswerRequest](#answerrequest)

### GET `/v1/decisions/groups`

**How often advisors said no, by group.**

A group's share is null until enough students in it have a decision.

Who: equity.

| Parameter | Where | Type | |
|---|---|---|---|
| `model` | query | string | Which model |

### GET `/v1/oversight`

**How often models are overruled, and why.**

Counts only. ``first_broken_line`` is null while the log has not been tampered with.

Who: equity.

## Learning platforms

### POST `/v1/lti/session`

**The key for a visit from a course.**

A ticket works once, within a minute. The key works for eight hours.

Who: anybody, without a key.

Send: [TicketRequest](#ticketrequest)

## Study

### GET `/v1/study`

**What the study is about.**

404 unless ``XAI_ED_STUDY_DIR`` names a study. Needs no key, like the rest of the study.

Who: anybody, without a key.

| Parameter | Where | Type | |
|---|---|---|---|
| `x-participant` | header | string or null |  |

### POST `/v1/study/join`

**Agree and take part.**

The code goes into the header ``X-Participant`` from now on. It is not stored and cannot be
looked up again.

Who: anybody, without a key.

| Parameter | Where | Type | |
|---|---|---|---|
| `x-participant` | header | string or null |  |

Send: [JoinRequest](#joinrequest)

### GET `/v1/study/now`

**The step a participant is at.**

The software's estimate and the explanation are only here after the first decision.

Who: anybody, without a key.

| Parameter | Where | Type | |
|---|---|---|---|
| `x-participant` | header | string or null |  |

### POST `/v1/study/answer`

**Answer the step, and get the next.**

409 when the step has been answered already; ask for ``/v1/study/now`` again.

Who: anybody, without a key.

| Parameter | Where | Type | |
|---|---|---|---|
| `x-participant` | header | string or null |  |

Send: [StudyAnswer](#studyanswer)

### POST `/v1/study/stop`

**Stop taking part.**

Who: anybody, without a key.

| Parameter | Where | Type | |
|---|---|---|---|
| `x-participant` | header | string or null |  |

## What is sent and answered

### AnswerRequest

| Field | Type | |
|---|---|---|
| `outcome` | string |  |
| `note` | string |  |

### BatchRequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `students` | list of StudentRow |  |

### BatchResponse

| Field | Type | |
|---|---|---|
| `model` | string |  |
| `predictions` | list of StudentPrediction |  |
| `problems` | list of object | Default `[]`. |
| `n_rows` | integer |  |
| `ignored_columns` | list of string | Default `[]`. |

### CaseloadRow

| Field | Type | |
|---|---|---|
| `student_id` | string |  |
| `at_risk` | number |  |
| `model_cannot_tell` | boolean |  |
| `next_step` | string |  |
| `effort` | number or null |  |
| `support` | list of string |  |
| `contested` | boolean |  |
| `today` | boolean |  |

### CompareRequest

| Field | Type | |
|---|---|---|
| `model_a` | string | Default `"rf"`. |
| `model_b` | string | Default `"logreg"`. |
| `flag_rate` | number > 0 < 1 or null | Share of students each model flags for the McNemar test (default: the training at-risk rate, or XAI_ED_MATCHED_FLAG_RATE). Optional. |

### ContestRequest

| Field | Type | |
|---|---|---|
| `note` | string | Default `""`. |
| `about` | list of `study_time_min`, `practice_completion_rate`, `avg_quiz_score`, `quiz_attempts`, `hint_usage_rate`, `attendance_rate`, `days_since_last_activity`, `stress_index`, `prereq_mastery`, `device_reliability` | The records that are wrong, if any. Optional. |

### CounterfactualRequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `features` | StudentFeatures |  |

### DecisionRequest

| Field | Type | |
|---|---|---|
| `student_id` | string |  |
| `model` | string |  |
| `support` | boolean | Does the student get support? |
| `reason` | string or null | Needed when you decide against the model. Optional. |
| `note` | string | Default `""`. |

### ExplainRequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `features` | StudentFeatures |  |

### ExplainSHAPRequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `features` | StudentFeatures |  |
| `student_id` | string or null | A test student's id adds how sure each SHAP value is, when the features are the ones recorded for them. Optional. |

### FairnessRequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `group_col` | string | One of: gender, ses_index, first_gen. Default `"gender"`. |

### Job

| Field | Type | |
|---|---|---|
| `id` | string |  |
| `status` | `waiting`, `running`, `done`, `failed` |  |
| `result` | object or null | Optional. |
| `error` | string or null | Optional. |

### JoinRequest

| Field | Type | |
|---|---|---|
| `agreed` | `True` | 18 or older, has read the sheet, and agrees |
| `experience` | `under_3`, `3_to_10`, `over_10` |  |
| `work` | `advisor`, `tutor`, `teacher`, `other` |  |
| `institution` | `university`, `college`, `school`, `other` |  |

### LIMERequest

| Field | Type | |
|---|---|---|
| `model` | string | Default `"rf"`. |
| `features` | StudentFeatures |  |
| `num_samples` | integer ≥ 50 ≤ 2000 | Default `300`. |

### NarrativeResponse

| Field | Type | |
|---|---|---|
| `student_id` | string |  |
| `audience` | string |  |
| `language` | string |  |
| `text` | string |  |
| `sentences` | list of string |  |
| `source` | `template`, `writer` |  |

### PredictRequest

| Field | Type | |
|---|---|---|
| `model` | string | One of: logreg, rf, xgb, lgbm. Default `"rf"`. |
| `features` | StudentFeatures |  |

### Prediction

A calibrated estimate and the decision it leads to.

| Field | Type | |
|---|---|---|
| `prediction` | `at-risk`, `on-track` |  |
| `flagged_at_risk` | boolean |  |
| `mastery_probability` | number |  |
| `at_risk_probability` | number |  |
| `decision_threshold` | number |  |
| `risk_tier` | string |  |
| `conformal` | object or null | Optional. |
| `missing_features` | list of string | Default `[]`. |
| `missing_note` | string or null | Optional. |

### SimilarRequest

| Field | Type | |
|---|---|---|
| `features` | StudentFeatures |  |

### StudyAnswer

| Field | Type | |
|---|---|---|
| `step` | string | The step this answers, as it was given |
| `support` | boolean or null | Optional. |
| `sure` | integer ≥ 0 ≤ 100 or null | Optional. |
| `answers` | list of integer or null | Optional. |

### TicketRequest

| Field | Type | |
|---|---|---|
| `ticket` | string |  |

### WhatIfRequest

| Field | Type | |
|---|---|---|
| `model` | string |  |
| `changes` | object | Habits to try, by feature, at their new value. Optional. |
| `with_support` | boolean | Start from what support makes possible? Default `true`. |

### StudentRow

| Field | Type | |
|---|---|---|
| `student_id` | string |  |
| `features` | StudentFeatures |  |

### StudentPrediction

| Field | Type | |
|---|---|---|
| `prediction` | `at-risk`, `on-track` |  |
| `flagged_at_risk` | boolean |  |
| `mastery_probability` | number |  |
| `at_risk_probability` | number |  |
| `decision_threshold` | number |  |
| `risk_tier` | string |  |
| `conformal` | object or null | Optional. |
| `missing_features` | list of string | Default `[]`. |
| `missing_note` | string or null | Optional. |
| `student_id` | string |  |

### StudentFeatures

One student's features. Values that come from a record that can be missing (the
enrolment survey, the placement check, the weekly quizzes) may be ``null`` when the
record was not completed; they must still be sent, so a forgotten field is an error.
Activity logs and attendance are recorded automatically and are never null.

| Field | Type | |
|---|---|---|
| `study_time_min` | number ≥ 0 ≤ 900 |  |
| `practice_completion_rate` | number ≥ 0 ≤ 1 |  |
| `avg_quiz_score` | number ≥ 0 ≤ 100 or null |  |
| `quiz_attempts` | integer ≥ 0 ≤ 25 |  |
| `hint_usage_rate` | number ≥ 0 ≤ 1 |  |
| `attendance_rate` | number ≥ 0 ≤ 1 |  |
| `days_since_last_activity` | number ≥ 0 ≤ 30 |  |
| `stress_index` | number ≥ 0 ≤ 1 or null |  |
| `prereq_mastery` | number ≥ 0 ≤ 1 or null |  |
| `device_reliability` | number ≥ 0 ≤ 1 or null |  |
