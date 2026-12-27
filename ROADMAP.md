# XAI-ED Roadmap: From Research Prototype to World-Class

**Baseline:** commit `d2fc513` · **Audit date:** 16 Dec 2026 · **Horizon:** about 7 months, 7 phases

This roadmap comes from a full read of the codebase plus a run of the pipeline: the 46 tests, then
`scripts/run_all.py` for LogReg and Random Forest. The numbers in the audit below were measured
on that run, not estimated. The appendix lists how each one was reproduced.

---

## 1. Where the project stands

### What is already strong

- **Clean modular core.** `src/` keeps data generation, training, evaluation, explanation,
  counterfactuals, translation and fairness in separate, readable modules.
- **Explanations for two audiences.** The same attribution drives a student message and an
  instructor report. Few XAI projects do this.
- **Breadth.** Four model families, SHAP and LIME, counterfactuals, three fairness axes, a REST API,
  a 9-tab dashboard and four notebooks.
- **Equity built into the data.** SES and first-generation effects are part of the generator, so
  fairness analysis has a real gap to find.
- **A test suite exists and passes** (46/46).

### Audit findings

Severity: 🔴 gives users a wrong answer · 🟠 weakens a scientific claim · 🟡 hurts engineering quality or adoption.

| # | Finding | Evidence | Sev. |
|---|---------|----------|------|
| 1 | **The dashboard shows SHAP and LIME explanations for the wrong student.** `run_all.py` explains a *random sample* of the test set and saves rows in sample order. The dashboard and Instructor Report read those rows by test-set position. | [run_all.py:80](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/scripts/run_all.py#L80), [dashboard.py:218](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/dashboard.py#L218), used at L457, L504 and L1001. Verified: 10 of 10 checked students showed another student's top features. Only 25 of 600 test students have any stored explanation. | 🔴 |
| 2 | **`POST /explain/shap` with `student_index` returns HTTP 500.** A `dict` is passed where the translator expects a list. Even when fixed, this path explains a CSV row while predicting from the request's features. | [app.py:294](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/app.py#L294), [translator.py:101](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/translator.py#L101). Verified: 500 with `student_index`, 200 without. | 🔴 |
| 3 | **The class the system exists to find (at-risk) is not the one being measured.** Precision, recall and F1 are reported for "mastery", and the threshold is fixed at 0.5. At that threshold RF **misses 44% of at-risk students** (at-risk recall 0.56). | [evaluate.py:21](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/evaluate.py#L21). At-risk PR-AUC is about 0.59 for both models. | 🔴 |
| 4 | **"Mastery probability" is not a probability.** `class_weight="balanced"` pulls the mean prediction to 0.59 (LogReg) or 0.66 (RF) against a true base rate of 0.765. Risk tiers and intervention urgency are cut on these values. | [train_model.py:37](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/train_model.py#L37), [translator.py:56](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/translator.py#L56) | 🟠 |
| 5 | **McNemar calls LogReg and RF "significantly different" (p = 0.0013) when their AUCs are 0.802 and 0.803.** The test compares two different operating points, not two models. The six pairwise tests are also not corrected for multiplicity. | [evaluate.py:91](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/evaluate.py#L91), [run_all.py:162](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/scripts/run_all.py#L162) | 🟠 |
| 6 | **Fairness pass/fail flags carry no uncertainty.** Gender's equal-opportunity gap is 0.030, but its 95% bootstrap interval (0.008 to 0.113) crosses the 0.10 threshold. SES fails the 80% rule (disparate impact 0.65, EO gap 0.18), and there is no mitigation path. | [fairness.py:135](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/fairness.py#L135) | 🟠 |
| 7 | **The burden of change falls on low-SES students, and some advice is not the student's to act on.** 62% of RF-flagged students are low-SES, and they need 6.8 counterfactual steps against 4.8 for high-SES students. 21% of counterfactuals tell the student to "reduce stress". Device reliability shows up in student-facing text as a factor "holding you back". | [counterfactual.py:14](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/counterfactual.py#L14), [translator.py:28](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/translator.py#L28) | 🟠 |
| 8 | **SHAP values cannot be compared across models.** RF attributions are in probability units, XGB/LGBM in log-odds, and LogReg uses approximate KernelExplainer where an exact LinearExplainer exists. RF also scales its inputs, against its own docstring, so its beeswarm shows standardized values. | [explain.py:97](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/explain.py#L97), [train_model.py:42](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/train_model.py#L42) vs [L28](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/train_model.py#L28) | 🟠 |
| 9 | **The simulator cannot separate model families.** The label is a linear-logistic function of the features, so tree ensembles have nothing extra to learn. The README says the mastery rate is about 82%; it is 76.5%. | [data_gen.py:126](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/data_gen.py#L126) | 🟠 |
| 10 | **Reproducibility and infrastructure gaps.** No CI. No pinned versions. No `pyproject.toml`. Python ≥ 3.10 is required but undeclared. XGBoost and LightGBM need `libomp` on macOS, which is undocumented and broke the run. Notebooks are committed without outputs. An empty `outputs/metrics.json` is tracked. No LICENSE. The split logic is copied into three places. `dashboard.py` is 1,046 lines. `app.py`, `explain.py`, `lime_explain.py`, `translator.py` and `train_model.py` have no tests at all. | repo-wide | 🟡 |

**After Phase 0 (16 Dec 2026):** findings 1, 2, 3, 4 and 8 are fixed. Finding 7 is fixed for
wording and advice (students are no longer told to reduce stress or blamed for device access);
the recourse-cost gap by SES remains Phase 4 work. Finding 9: the README claim is corrected; the
linear simulator is Phase 2 work. Finding 5: with every model's threshold set for the same
at-risk recall, LogReg vs RF is no longer significant (p = 0.73), but the six tests are still
uncorrected for multiplicity. Finding 10: Python ≥ 3.10 and `libomp` are documented, the empty
`metrics.json` is gone, the split lives in one file, and the API, explainers, translator and
calibration now have tests; CI, pinning, packaging, a LICENSE and splitting `dashboard.py` remain
for Phase 1. Finding 6 is unchanged.

**After Phase 1 (16 Dec 2026):** finding 10 is fixed: CI on every push, a lockfile, packaging,
a LICENSE, notebooks rendered with outputs, and the dashboard split into pages.

**After the first Phase 2 milestone (16 Dec 2026):** finding 5 is fixed. McNemar's test now
compares models that flag the same number of students (the training at-risk rate, 23.5%),
DeLong's test compares their ROC-AUCs, and both are Holm-corrected across the six pairs. No
pair differs on either test: the largest AUC difference is 0.023 (LogReg vs LightGBM, 95% CI
−0.003 to 0.049, Holm p = 0.46), and LogReg vs RF has McNemar Holm p = 0.36.

**After the second Phase 2 milestone (17 Dec 2026):** finding 9 is fixed. The data now comes
from a structural causal model with a nonlinear outcome, and every student carries a true
P(mastery). The models still cannot be told apart, but now the reason is measured: on the 600
test students the true probabilities themselves reach only ROC-AUC 0.798, and every model is
within 0.017 of that ceiling (no gap significant). The nonlinearity shows in the probabilities
instead: LogReg and RF are on average 0.056 from the truth, XGBoost and LightGBM 0.074.

**After the third Phase 2 milestone (17 Dec 2026):** three glass boxes (an EBM, a sparse GAM
and a points scorecard) are trained and audited like the black boxes. The best glass box, the
EBM, matches the best black box (ROC-AUC difference +0.006 [−0.013, 0.024]) and is the closest
of all seven models to the true probabilities (mean error 0.035). A scorecard with 5 features
and whole points costs about 0.04 ROC-AUC.

**After the fourth Phase 2 milestone (17 Dec 2026):** every prediction carries a conformal
prediction set, and a student whose set holds both outcomes is referred to an advisor. At 90%
for each outcome the sets keep their promise on the test set, and they show how much the ten
features can settle: about half the students fall in the refer band (45–57%), and asking for
80% instead refers 11–24%.

**After the fifth Phase 2 milestone (17 Dec 2026):** the prediction time is a setting. The
features are built from weekly records, a model at week *k* sees only weeks 1 to *k*, and every
model is refitted at each week. After one week the models are within 0.05 ROC-AUC of their
week-6 selves; the glass boxes lose least.

**After the sixth Phase 2 milestone (17 Dec 2026):** records go missing not at random (the
enrolment survey, the placement check and weekly quizzes, more often for students who are
struggling), and every model fills a gap with the median plus a "was missing" flag. Training
on complete records only, the usual shortcut, rates the students with a gap 0.11–0.16 too
high; the flags bring that back to about what it is with no gaps, at a cost of at most 0.012
ROC-AUC.

**After the seventh Phase 2 milestone (21 Dec 2026):** hyperparameters are tuned inside nested
cross-validation, and the fairness report has 600 audit students of its own. Tuning helps only
the boosted trees (LightGBM +0.033 ROC-AUC, XGBoost +0.023), by making them almost as simple as
the glass boxes, which they then match but do not beat. Finding 6 gains evidence: 3 of 21
fairness verdicts change between two random groups of 600 students.

**After the eighth Phase 2 milestone (22 Dec 2026):** the models meet real students. On the
Open University dataset (OULAD), trained on earlier cohorts and tested on the latest, ROC-AUC
goes from 0.72 at week 2 to 0.79 at week 8, and the best glass box and the best black box
cannot be told apart at any week. Finding 6 is fixed for uncertainty: every fairness gap has an
interval, and a rule the students cannot settle is called undecided. Mitigation remains
Phase 4 work.

**After the first Phase 3 milestone (22 Dec 2026):** explanations and advice are scored against
the simulator's truth, for every model, on ten fresh courses. An exact explanation of an
overfitted model is a wrong explanation: with the hand-set hyperparameters, XGBoost and LightGBM
give 22% and 27% of students a main reason that is not true (the sparse GAM 3%), and only half
of the rise their advice promises is real. Tuning repairs most of it. The best glass box still
explains itself better than the best black box.

**After the second Phase 3 milestone (22 Dec 2026):** explanations are also checked on real
students, where nobody knows the truth. SHAP describes every model faithfully, but trained on
other students XGBoost and LightGBM would give about one Open University student in four a
different main reason (the sparse GAM one in twelve). On simulated courses these checks go
together with being right without proving it, and students whose reasons change after a refit
are the ones given wrong reasons more often.

**After the third Phase 3 milestone (23 Dec 2026), Phase 3 is complete:** every SHAP value shown
has a range from models trained on other halves of the students, and the dashboard fades the
reasons that might as well point the other way. At a nominal 95% the ranges hold what new
classes would give 90–96% of the time. They do not hold the truth: the Random Forest's narrow
ranges miss it six times in seven. A reason that is firm is wrong 1–4% of the time.

### What is already within reach

The data generator is known, so **explanations and recourse can be scored against ground truth**,
which most XAI work cannot do. Since the second Phase 2 milestone the simulator returns each
feature's exact true effect for every student (its interventional SHAP value under the true
outcome model), and Phase 3 now measures how faithful each model's explanations are.
Combine that with a real dataset, fairness-aware recourse and a human-subjects study, and the
project has a credible path to LAK, EDM, AIED or FAccT.

---

## 2. North star

> **XAI-ED is the reference open-source system for trustworthy early-warning in education. Every
> prediction is calibrated, every explanation is measured for faithfulness, every recommendation is
> actionable and fair to the student, and every claim is reproducible from one command.**

Each phase is judged by the KPIs below. "Today" is the value measured during this audit.

| KPI | Today | Target | Phase |
|-----|-------|--------|-------|
| Displayed explanations that belong to the displayed student | 0/10 sampled (25/600 have any) | 100% of test students | 0 |
| Documented API paths that return 500 | 1 | 0 | 0 |
| CI on every PR | none | lint + types + tests + notebooks | 1 |
| Line coverage | untested modules: API, explainers, translator, trainer | ≥ 85% overall | 1 |
| Fresh clone → all results | manual, platform-dependent | `make all`, identical on CI | 1 |
| Reported metrics with confidence intervals | 0 | all | 2 |
| Calibration (ECE) | uncalibrated (mean p 0.59–0.66 vs 0.765) | ≤ 0.03 | 0, 2 |
| At-risk recall at the chosen operating point | 0.56 (RF @ 0.5) | set by an explicit cost/capacity policy, reported with CI | 2 |
| Real-world datasets | 0 (now 2: OULAD and UCI) | ≥ 1 (OULAD) | 2 |
| Same main reason after a refit, real students | not tracked; now tracked for all seven models (OULAD 68–92%, UCI 50–76%) | tracked per model and dataset | 3 |
| Explanation faithfulness vs ground truth | not tracked (0.90 global, RF, ad hoc); now tracked for all seven models, local (τ 0.37–0.63) and global | tracked per model, local and global | 3 |
| SES disparate impact | 0.65 | ≥ 0.80, or a documented, chosen trade-off | 4 |
| Recourse-cost gap, low vs high SES | 6.8 vs 4.8 steps (unmeasured in repo) | measured with a cost model, reported, reduced | 4 |
| Model Card and Datasheet | none | published | 4 |
| Advisor usability sessions | 0 | ≥ 5 | 5 |
| Pre-registered user study | none | 1 completed | 6 |

---

## 3. Phases at a glance

Assumes one developer-researcher working part time. After Phase 1, Phases 2–4 can overlap or be
split across contributors.

| Phase | Theme | Weeks | Gate to exit |
|-------|-------|-------|--------------|
| **0** | Stop showing wrong answers | 1–2 | Explanations match the student shown; no 500s; calibrated probabilities |
| **1** | Engineering foundation | 3–5 | CI green; `make all` reproduces results; ≥ 85% coverage |
| **2** | Modeling rigor and real data | 6–11 | CIs on every metric; OULAD benchmark; decision-focused thresholds |
| **3** | XAI you can measure | 9–14 | Explanation-quality report per model, including ground-truth faithfulness |
| **4** | Fairness, recourse and responsible AI | 12–17 | Fairness report with CIs and mitigations; recourse-cost gap measured; Model Card |
| **5** | Human-centered product | 16–23 | Role-based apps, hardened API v1, advisor usability test |
| **6** | Validation, publication and community | 20–30+ | User study run; paper submitted; v1.0 released |

```mermaid
gantt
    title XAI-ED roadmap (assumes kickoff Monday 4 Jan 2027)
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Foundation
    P0 Stop showing wrong answers      :p0, 2027-01-04, 14d
    P1 Engineering foundation          :p1, after p0, 21d
    section Science
    P2 Modeling rigor and real data    :p2, after p1, 42d
    P3 XAI you can measure             :p3, 2027-03-01, 42d
    P4 Fairness, recourse, responsible AI :p4, 2027-03-22, 42d
    section Impact
    P5 Human-centered product          :p5, 2027-04-19, 56d
    P6 Validation and publication      :p6, 2027-05-17, 84d
```

---

## Phase 0 — Stop showing wrong answers (weeks 1–2)

**Goal:** everything a student or instructor sees today is correct. This phase comes first because
an explainability tool that explains the wrong person is worse than no tool at all.

**Status: complete (16 Dec 2026).** Evidence for the exit criteria:
- *Explanations match live SHAP:* `tests/test_explain.py` checks, for every model, that stored
  SHAP equals live SHAP for 25 random students looked up by ID from a store whose rows are
  shuffled on disk; `scripts/test_project.py` (now `tests/test_artifacts.py`) does the same on
  the full run (max error 0); the
  dashboard test checks that every SHAP view for several students and models comes from the
  stored row.
- *Every documented API call returns 2xx:* `tests/test_api.py` (13 calls, including the old
  `student_index` request that used to return 500).
- *Calibrated probabilities:* on the 600-student test set, mean predicted P(mastery) is
  0.759–0.765 against 0.765 observed, and ECE is 0.027–0.033 for all four models;
  `tests/test_calibration.py` checks calibration on held-out students.
- At-risk recall on the test set is 0.77–0.79 for every model (RF was 0.56), at precision
  0.39–0.43. The test suite grew from 46 to 184 tests.

**Explanations and identity**
- [x] Add a stable `student_id` column in `data_gen.py` and key every artifact by it, never by row position.
- [x] Compute **full** SHAP vectors (all 10 features, not top-5 strings) for **every** test student and store them as Parquet. TreeExplainer takes milliseconds per row.
- [x] Point the dashboard and API at the ID-keyed store, or compute live with caching. Remove positional indexing at `dashboard.py` L457, L504 and L1001.
- [x] Regression test: stored SHAP equals live SHAP for a random sample of students.
- [x] Fix or delete the precomputed branch of `POST /explain/shap` ([app.py:278–305](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/app.py#L278)). Live TreeExplainer is fast enough to drop it.

**One source of truth for the split**
- [x] `run_all.py` writes `outputs/splits.json` (train/test IDs). The API, dashboard and notebooks read it instead of re-deriving the split in three places.

**Honest probabilities and metrics**
- [x] Make the positive class explicit: **at-risk = 1**. Report at-risk recall, precision and PR-AUC.
  *Done differently:* the stored label stays `mastery = 1`, which the dataset, API and notebooks
  depend on; every at-risk metric (`at_risk_recall`, `at_risk_precision`, `at_risk_pr_auc`,
  `flag_rate`) treats at-risk as the positive class.
- [x] Calibrate outputs with `CalibratedClassifierCV` (isotonic or sigmoid) and handle imbalance through the threshold, not `class_weight`. Re-derive risk tiers from calibrated probabilities.
  *Done differently:* Platt scaling on 5-fold out-of-fold scores in `CalibratedModel` (the idea
  behind `CalibratedClassifierCV(method="sigmoid", ensemble=False)`), so calibrated log-odds
  stay an affine function of one base model and SHAP stays exact. The threshold is chosen on
  the same out-of-fold predictions to flag 80% of at-risk students. Tiers: High risk / Elevated
  risk / On track, always consistent with the flag.
- [x] Unify the SHAP output space across models (log-odds everywhere, or probability with an interventional background), and say which in the UI. Use `LinearExplainer` for LogReg.
- [x] Fix the RF preprocessing/docstring mismatch ([train_model.py:42](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/train_model.py#L42)).

**Language that does no harm**
- [x] Remove `stress_index` from student "actions" and never present `device_reliability` as the student's fault. Route both to the instructor/institution view as structural factors.
- [x] Rewrite student copy in asset-based, growth-oriented language ("what could help most this week"), not "factors holding you back".

**Housekeeping**
- [x] Document `brew install libomp` and Python ≥ 3.10 in the README. Delete the empty `outputs/metrics.json`. Move screenshots to `docs/images/` with names that have no spaces. Correct the 82% mastery-rate claim.

**Exit criteria:** 100% of displayed explanations match live SHAP for the displayed student; every documented API call returns 2xx in tests; probabilities pass a calibration check.

---

## Phase 1 — Engineering foundation (weeks 3–5)

**Goal:** anyone can clone the repo, run one command and get the same numbers, and every change is checked automatically.

**Status: complete (16 Dec 2026).** Evidence for the exit criteria:
- *`make all` reproduces `metrics.json` exactly:* three runs from scratch, two of them at the
  same time to vary thread timing, gave byte-identical `metrics.json`, `fairness.json`,
  `report.md` and `splits.json`, and the committed dataset regenerates byte for byte. The
  check found one real source of drift: Random Forest summed its trees in thread order, which
  moved ROC-AUC in the fifth digit. Fitted forests now predict in tree order. The nightly
  workflow repeats this comparison on Linux.
- *Coverage ≥ 85%:* 91.5% from 244 tests (was 184), about 75 seconds.
- *`docker compose up` serves the API and dashboard:* the pipeline container finishes, the API
  answers every endpoint with all four models loaded, the dashboard's health check passes and
  its pages render, and model manifests carry the git commit passed in at build time.
- *CI green:* the first push to GitHub passed every job: lint and types, the tests on Ubuntu
  and macOS with Python 3.11 and 3.12, the notebooks, and the Docker build.
- Across operating systems, Logistic Regression and LightGBM match exactly; Random Forest and
  XGBoost differ slightly between the macOS and Linux builds of the same library versions
  (ROC-AUC within 0.003). Thread count was ruled out, so results are reproducible per platform.

**Packaging and configuration**
- [x] `pyproject.toml` with a `src/xai_ed/` package layout, Python 3.11+, and a `uv.lock` (or pinned `requirements.lock`). The stale `requirements.txt` is gone; `pip install -e ".[all]"` still works without uv.
- [x] One typed config (pydantic-settings or Hydra) for seeds, paths, hyperparameters, thresholds and fairness tolerances. Remove the duplicate `ModelName` definitions ([config.py:36](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/config.py#L36), [train_model.py:13](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/train_model.py#L13)) and the hard-coded model lists in `app.py`, `dashboard.py` and `run_all.py`.
  *Done with pydantic-settings:* `xai_ed.settings.Settings`, read from defaults, `.env`, the
  environment (`XAI_ED_*`) and CLI options; `.env.example` lists every field.
- [x] A **service layer** (`xai_ed/service.py`) shared by the API and the dashboard for loading models, data, splits and explanations. This removes the duplicated loaders at [app.py:47](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/app.py#L47) and [dashboard.py:113](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/dashboard.py#L113).

**Reproducibility**
- [x] A pipeline (DVC stages or a Makefile): `data → train → explain → evaluate → fairness → report`, with caching.
  *Done with a Makefile* over the new `xai-ed` CLI. Each stage has a stamp that depends on its
  code and on the settings that affect it, so editing `fairness.py` reruns only fairness and the
  report, and changing the log level reruns nothing. DVC would add remote storage for large
  artifacts, which this project does not need yet.
- [x] A model manifest saved next to each model: git SHA, data hash, library versions, metrics, config. Consider `skops` instead of raw pickle so loading a model can't run arbitrary code.
  *Done differently:* models stay in joblib, and the API and dashboard check each file's
  SHA-256 against its manifest before unpickling, refusing a file that does not match. This
  catches a swapped or corrupted model, but a pickle is still trusted code; revisit `skops` if
  models ever come from outside the pipeline.
- [x] Execute the notebooks in CI (`nbmake` on a small *n*), and publish rendered versions so GitHub readers see output.
  Rendered copies live in `docs/notebooks/`; the render script turns local paths into relative
  ones and refuses to save output that still contains one.

**Quality gates**
- [x] `ruff` (lint + format), `mypy` (strict on `xai_ed/core`) and `pre-commit`.
  Strict mypy flags apply to the settings, config, decision, data loader, manifest, logging,
  service and CLI modules; the numeric modules get standard checking for now.
- [x] GitHub Actions: lint, types and tests on {ubuntu, macos} × {3.11, 3.12}; coverage gate ≥ 85%; nightly full pipeline; Docker build.
- [x] New tests: translator golden-file tests; Hypothesis property tests for counterfactual bounds and monotonicity. Fold `scripts/test_project.py` into pytest. (API contract tests, SHAP additivity and an end-to-end pipeline test on *n* = 600 landed in Phase 0.)
  `scripts/test_project.py` became `tests/test_artifacts.py`; `make verify` runs it against a
  real run with the quality bars on.

**Developer experience**
- [x] Structured logging (`structlog` or `logging`) instead of `print`.
  *Done with the standard library:* `event key=value` lines, or one JSON object per line with
  `--log-format json`.
- [x] `Dockerfile` and `docker-compose.yml` for the API and dashboard, plus `.env.example`.
- [x] Split `dashboard.py` into a Streamlit multipage app (`pages/`, `components/`).
  Pages live in `ui/pages/`, shared pieces in `ui/components.py` and `ui/context.py`.

**Exit criteria:** CI green on every PR; `make all` on a fresh clone reproduces `metrics.json` exactly; coverage ≥ 85%; `docker compose up` serves the API and dashboard.

---

## Phase 2 — Modeling rigor and real data (weeks 6–11)

**Goal:** every number survives peer review, and results hold beyond one synthetic dataset.

**Status: complete (22 Dec 2026).** Evidence for the exit criteria:
- *Every reported metric has a CI:* every model metric on the test students, repeated and
  nested cross-validation, the timeline, the missing-data comparison, conformal coverage and
  both benchmarks have 95% intervals, and now so do the fairness gaps and every group's rates.
  The explanation metrics (SHAP–LIME agreement, counterfactual flip rates) still have none:
  measuring explanations properly is Phase 3.
- *A leaderboard covers synthetic and OULAD data:* seven models on seven boards (the simulated
  course, OULAD at weeks 2, 4 and 8, UCI at three points of the year), in `report.md`, the API
  (`GET /leaderboard`), the dashboard, notebook 02 and the [README](README.md#real-students).
- *The operating point is chosen by a stated policy:* `XAI_ED_DECISION_POLICY`, the same one on
  every dataset, fitted on training predictions only.
- *The glass-box vs black-box comparison is published:* one test per board, between champions
  picked on training data. No board shows a significant difference after the Holm correction.
- One KPI of this phase is not met everywhere: ECE ≤ 0.03 holds for three of the seven models
  on the simulated course (0.022–0.052 across them) and for none on OULAD (0.04–0.07), where
  the latest cohort differs from the ones the models learned from.

The eight milestones, in order. The first, evaluation that holds up (most of 2c), was done on
16 Dec 2026:
- Every test metric in `metrics.json`, the report, the API and the dashboard carries a 95%
  percentile-bootstrap interval (2,000 resamples of test students, seeded, so reruns are
  byte-identical). The metrics themselves now come from one vectorized implementation, checked
  against scikit-learn on generated inputs with heavy ties.
- The operating point is chosen by a stated policy (`XAI_ED_DECISION_POLICY`): catch a target
  share of at-risk students (the default, 80%), minimise a stated cost, or flag what advisors can
  reach. The report shows all three, with the cost ratio each threshold implies: the 80% target
  amounts to valuing a missed at-risk student at about 4 unneeded outreaches.
- Finding: with intervals and corrected tests, **the four models cannot be told apart** on this
  dataset. That is what finding 9 predicted for a linear simulator, and it is the case for 2a.
- Found on the way: counterfactuals reported edits rounded *after* scoring them, and the
  property tests found a Random Forest student whose rounded edits moved P(mastery) by 0.011.
  Edits are now rounded before they are scored, so they reproduce the reported probability.

The second milestone, Simulator 2.0 (most of 2a), is done (17 Dec 2026):
- `src/xai_ed/simulator.py` samples an explicit causal graph, each variable from its declared
  parents only. Mastery depends on nine features through diminishing returns, a prerequisite
  threshold, a practice × prerequisite interaction, an accelerating cost of inactivity and an
  inverted U for stress; 3% of labels are flipped. Device reliability has no direct effect and
  gender none at all: two known nulls for Phase 3 and Phase 4.
- Every student carries `true_p_mastery`, and `true_effects` gives each feature's exact SHAP
  value for the true log-odds (checked against brute-force Shapley values to 1e-10).
- The evaluate stage scores the true probabilities like a model (the ceiling) and every model
  against them: DeLong's test of the ROC-AUC gap, and mean and RMS error from the true P(mastery).
  The report, the API and notebook 02 show it.
- Scenarios (`XAI_ED_SCENARIO`): `baseline`, `new_cohort` (a poorer cohort, same mechanisms) and
  `device_loan` (a do-intervention for the bottom SES third; with the same seed every other
  student is unchanged, so the two datasets give each student's causal effect). The first
  simulator is kept as `legacy` and reproduces the old dataset byte for byte.

The third milestone, glass-box baselines (part of 2c), is done (17 Dec 2026):
- Three glass boxes join the black boxes in every stage (training, calibration, thresholds,
  SHAP, LIME, counterfactuals, fairness, the API and the dashboard): the Explainable Boosting
  Machine (InterpretML, 3 pairwise terms), a sparse GAM (cubic splines, group lasso chosen by
  cross-validation with the one-standard-error rule, second-difference smoothing) and a points
  scorecard (round cut points, at most 6 features, 0–5 points per bin). With logistic
  regression that makes four glass boxes and three black boxes.
- Their SHAP values come from a closed form for additive models, checked against brute-force
  Shapley values over all feature coalitions, so they are as exact as TreeExplainer's.
- The evaluate stage picks the best glass box and the best black box on out-of-fold training
  ROC-AUC and tests them once with DeLong's test; the report, the API, notebook 02 and the
  dashboard show the result, the scorecard's points and the shape functions.
- Finding: the EBM matches the Random Forest (+0.006 [−0.013, 0.024], p = 0.56) and is the
  closest model to the true probabilities (mean error 0.035, against 0.052–0.075 for the
  others). The sparse GAM keeps 8 of 10 features and gives device reliability a flat curve,
  which is right: its effect runs only through behaviour. The scorecard (5 features, flag at 4
  points) is 0.031–0.037 ROC-AUC below the EBM, GAM and logistic regression (Holm p ≤ 0.047).
- Still open from the EBM: its three pairwise terms are not the simulator's one interaction
  (practice × prerequisite mastery). Phase 3's benchmark measures this: no model ranks it first.

The fourth milestone, uncertainty (the last 2c item), is done (17 Dec 2026):
- `xai_ed.conformal`: class-conditional (Mondrian) prediction sets, so at-risk students are
  covered at the level on their own. Calibration scores are the out-of-fold training
  predictions the threshold already uses; no data is set aside. Written directly rather than
  with MAPIE: the method is a few lines of numpy, and MAPIE would refit models the pipeline
  has already fitted.
- A student whose set holds both outcomes (or none) is referred to a human: `/predict` returns
  the set and `refer_to_human` (API 3.2.0), the student overview shows a warning and the
  instructor report recommends an advisor before any automatic action.
- The evaluate stage tests each model's sets on the test set (coverage for each outcome, the
  share referred, accuracy when the set is one outcome, all with intervals), the share
  referred at 95–70%, and whether the flag threshold lies inside the band (then the sets never
  contradict the flag). Report section, notebook 02 and the Model Comparison page.
- Finding: at 90% the sets cover 90–94% of at-risk and 88–91% of on-track test students. The
  refer band runs from about 0.62 to 0.91 and holds 45–57% of students; the glass boxes refer
  the fewest. Sets with one outcome are right 79–81% of the time: coverage is not accuracy,
  because every student a set misses has a set with one outcome.
- The guarantee is marginal over students. Phase 4 checked it within groups: it falls short for some.

The fifth milestone, weekly trajectories and prediction time (part of 2a), is done
(17 Dec 2026):
- `xai_ed.weekly`: weekly records for weeks 1–6 that add up exactly to each student's features
  (window means, total quiz attempts, days since last activity at the end), so week 6 is the
  committed dataset byte for byte. Behaviours share one engagement trend per student, which
  stress makes more likely to fade; days since last activity come from the times of the
  student's activities. The weekly draws use their own random stream.
- What is observable at week *k* is now stated per feature: means of weeks 1 to *k* for the
  behaviours, attempts so far, the inactivity at the end of week *k*, and the three enrolment
  features from day one. A test scrambles every later week and checks that nothing at week *k*
  moves. `avg_quiz_score` is the mean of in-course quizzes taken by week *k*, so it is
  legitimately observable; the outcome is the end-of-course result, and the true P(mastery)
  is a ceiling, not a target, before week 6.
- `XAI_ED_PREDICTION_WEEK` (`--week`) runs the whole pipeline at an earlier week. The
  timeline stage refits every model at every week, on the same students and policy, and tests
  each against itself at week 6 (DeLong, Holm-adjusted). Report section, `timeline` in
  `/models/metrics` (API 3.3.0), a chart on the Model Comparison page, each student's weeks on
  the Student Overview, the week in the instructor report, notebooks 01 and 02.
- Finding: at week 1 the models reach 0.740–0.765 ROC-AUC against 0.749–0.792 at week 6
  (true ceiling 0.798). What a student brings to the course carries most of the signal. The
  glass boxes lose least (GAM 0.015, EBM 0.023, logistic regression 0.026) and the boosted
  trees most (0.040–0.047). After the Holm correction only LightGBM (weeks 1–2) and the Random
  Forest (week 1) are significantly worse; unadjusted, four of seven week-1 intervals exclude
  zero. Recall stays near target at every week; the price of predicting early is more flags.
- Found on the way: tying each student's mean gap between activities loosely to their final
  inactivity made the days since last activity jump from about 3 at weeks 1–5 to 5.5 at
  week 6. The mean gap is now the one at which the student's inactivity is typical, and the
  weekly averages match the end of the window apart from two real limits (at most 7 days at
  week 1, and *d* − 7 at week 5 for a student last active *d* > 7 days before the end).

The sixth milestone, records missing not at random (the last 2a item), is done (17 Dec 2026):
- `xai_ed.missingness`: the enrolment survey (stress, device) goes missing more often when
  stress is high and SES low, the placement check (prerequisite mastery) when mastery is low
  and for first-generation students, and a week's graded quiz when that week's score would be
  low. Each depends on the missing value itself, so the gaps are not ignorable. A skipped
  quiz drops one week, so the quiz average flatters students who skip their bad weeks. The
  draws use their own random stream; `XAI_ED_MISSING_DATA=mnar` trains on the gappy records,
  and the default keeps the published dataset byte for byte.
- Every model now fills a gap with the training median and adds a "was missing" column per
  feature that had gaps in training. On complete data it is the old model bit for bit. The
  flag's SHAP value is folded into its feature's, so explanations keep ten values and still
  add up. Counterfactuals leave gaps alone, LIME explains complete records only (the API
  says why with a 422), and the texts say "not recorded" and ask for the record, not
  a behaviour change. API 3.4.0 accepts `null` for the four record-based features and
  reports `missing_features`; every dashboard page handles a student with gaps.
- The missing-data stage trains each model four ways on the same split (no gaps, fill +
  flag, fill only, complete records only) and scores them on the same students, overall and
  for the students with a gap, against the true probabilities. Report section, `missing_data`
  in `/models/metrics`, the Model Comparison page, notebooks 01 and 02. The test pipeline now
  runs on gappy records, so the API, dashboard and artifact tests all meet them.
- Fixed on the way: `xai-ed run --week 3` (or `--missing mnar`) without `--regen-data`
  kept the existing dataset and labelled the results with settings that data never had.
  The data stage now warns when it keeps a dataset the settings would not generate.
- Finding: 27% of students have a gap, 34% in the lowest SES third against 20% in the
  highest, and a third of them are at risk against 18% of the others. Training on complete
  records only loses 0.02–0.06 ROC-AUC for six models (significant for four) and rates the
  students with a gap 0.11–0.16 too high. Filling alone leaves +0.04–0.08; with the flag it is
  +0.01–0.04, about the no-gap level, and 84–93% of at-risk students with a gap are flagged.
  Against no gaps the flags cost 0.003–0.012 ROC-AUC, none significant. The scorecard kept no
  flag and loses 0.028 (Holm p = 0.047): coarse bins leave no room for a gap.
- The flags make the models flag more of the students with a gap (62–75% against
  58–67% with no gaps). That is the right call for a group that is more often at risk, but
  gaps follow SES and first-generation status. Checked within groups, and with gaps that depend
  less and more on the missing values, on 26 Dec 2026: see the findings of Phase 4.

The seventh milestone, nested cross-validation with tuning and a held-out audit set (the last
2c item), is done (21 Dec 2026):
- The split has three parts: 1,800 students to train, 600 to test, 600 to audit. The audit
  students come out of training, so the test set is the same as before. Only the fairness
  report reads them, and it names the students it was measured on (`evaluated_on`). A test
  scrambles everything recorded about them and checks that no metric, comparison or tuning
  result moves.
- `xai_ed.tuning`: 5-fold outer cross-validation repeated twice, with a 20-trial Optuna search
  scored by 3-fold inner cross-validation inside every outer fold, for all seven models. It
  reports the gain the search promised next to the gain delivered on held-out folds, with
  Nadeau & Bengio's corrected t-test, Holm-adjusted. Report section and figure, `nested_cv` in
  `/models/metrics` (API 3.5.0), the Model Comparison page and notebook 02. Ordinary
  cross-validation is now repeated three times, with corrected intervals.
- Finding: tuning is worth it only for the boosted trees. LightGBM gains 0.033 ROC-AUC
  (Holm p = 0.004) and XGBoost 0.023 (interval above zero, Holm p = 0.11); no other gain
  reaches 0.01 or is significant. They gain by getting simpler (single splits for LightGBM in
  7 of 10 folds, depth 1 or 2 for XGBoost in 7 of 10) and end level with the glass boxes
  (0.82 against 0.83), not ahead of them. For all seven
  models the search promised more than it delivered.
- Finding: the 600-student test set hid this. There the hand-set LightGBM cannot be told
  apart from the best model (0.788 against 0.794); over ten folds it is the weakest (0.786
  against 0.826).
- Finding: on the audit students every model fails on first-generation status and all but the
  scorecard on SES, while all pass on gender. The same models measured on the test students
  get a different verdict in 3 of the 21 checks, so a pass or a fail on 600 students is
  partly luck. That is the case for intervals on the fairness gaps in Phase 4 (ticket 10).
- With 600 fewer training students, results moved a little: only logistic regression is still
  significantly worse at week 1 than at week 6, and the was-missing flags now cost the EBM a
  significant 0.018 ROC-AUC against no gaps (Holm p = 0.039).
- Open: the pipeline keeps the hand-set hyperparameters. Adopting the tuned ones for XGBoost
  and LightGBM would change every published number for those models, so it is left as a
  decision; the report lists what the search found. The nested stage takes about 15 minutes
  on 8 cores, most of it in the EBM and the sparse GAM.

The eighth milestone, real data (2b), is done (22 Dec 2026):
- `xai_ed.datasets`: one interface for every dataset. A `DatasetSpec` declares the features,
  demographics and prediction points, and a `read` function turns the files into one table per
  point; `pandera` checks both the source files and the tables and reports every problem at
  once. A demographic cannot be declared as a feature. `docs/datasets.md` shows how an
  institution adds its own data, and a test runs that example.
- `xai-ed fetch` downloads OULAD (47 MB) and UCI Student Performance (41 KB) from the UCI
  archive, only when asked, and keeps a file only if its SHA-256 matches. Neither is in the
  repository or the Docker image.
- `xai_ed.benchmark` trains the seven models with the same hyperparameters, calibration and
  policy as on the simulated course. OULAD is split by time: the models learn from earlier
  cohorts and are tested on 2014J, with nobody on both sides and half of the cohort kept for
  the fairness audit. UCI is too small for a test set, so it gets repeated cross-validation.
- What a model sees at week *k* is what was known then: a test changes everything recorded
  after the cutoff and checks that no input moves, and the OULAD features of 60 random
  enrolments were recomputed from the raw files by separate code with no mismatch. Students who
  have already left are not predicted (spotting them is easy and useless).
- Finding: **on real students, waiting pays off.** On the same 4,206 OULAD students ROC-AUC
  rises by 0.05–0.08 from week 2 to week 8 for every model, each interval above zero.
- Finding: **readable models cost nothing here either.** The best glass box is the EBM at every
  week, level with the best black box (differences 0.001, 0.004 and 0.000; all p ≥ 0.20). On
  UCI the best glass box is ahead by 0.034, 0.012 and 0.008, not significant after the Holm
  correction. The scorecard costs 0.03–0.05 ROC-AUC on OULAD against the best model.
- Finding: **a threshold does not travel perfectly to a new cohort.** Set for 80% recall on
  earlier cohorts, it catches 74–84% on the latest, and probabilities are 0.04–0.07 off (ECE).
  The at-risk rate fell from 44–47% to 38–41%, but that is not the whole story. In a one-off
  check on logistic regression and LightGBM, correcting the average alone brings ECE at week 2
  from 0.06 down to 0.01–0.02, but raises it at week 8 (0.05–0.07 to 0.07–0.08): by then, what
  a given behaviour says about the outcome has changed too.
- Finding: **age is the clearest fairness gap.** At every week every model misses more of the
  at-risk students of 35 and over (21–36%) than of the younger ones (15–24%). Gaps by declared
  disability and by area deprivation are mostly undecided: 400 to 900 students per group cannot
  settle them.
- Fairness intervals came forward from Phase 4 (ticket 10), because the exit criteria ask for
  an interval on every metric. A model passes only when it clearly keeps every rule and fails
  when it clearly breaks one; otherwise it is undecided.
- Finding: **600 students are too few to clear a model.** On the simulated course none of the 63
  checks (seven models, three groups, three rules) is a clear pass, 15 are clear fails and 48
  are undecided. Every model clearly fails on first-generation status, logistic regression and
  the EBM also on SES, and gender, which affects nothing in the simulator, cannot be cleared.
- Open: a tutor's mark is assumed to be known 14 days after hand-in, as OULAD does not record
  when it was returned. The nightly workflow does not download the datasets, so the benchmark
  is only checked on made-up files in the same format there. Drift between cohorts needs more
  than a correction of the average (see above); it belongs with monitoring in Phase 5.

### 2a. Simulator 2.0: a structural causal model
- [x] Write the causal DAG down explicitly (SES → device, study time; first-gen → prerequisite mastery; study time → quiz score …) and generate data by sampling it.
- [x] Add nonlinearities and interactions (diminishing returns on study time, prerequisite thresholds) and label noise.
- [x] Weekly trajectories: records for each week that add up to the features.
- [x] Missing data that is not missing at random, built on the weekly records.
- [x] Return the **true** p(mastery) and the true per-feature effects, so Phase 3 can score against them.
- [x] Named scenarios: baseline, distribution shift (new cohort), and a policy change (e.g. a device-loan programme).
- [x] Define *prediction time*. `avg_quiz_score` sits very close to the outcome, so decide which features are legitimately observable at week *k*.

### 2b. Real data
- [x] **OULAD** (Open University Learning Analytics Dataset: about 32k students, demographics including IMD deprivation band, disability and age, daily VLE clickstream) as the primary real benchmark, framed as early warning at weeks 2, 4 and 8.
- [x] UCI Student Performance as a small secondary benchmark.
- [x] Dataset adapters with schema validation (`pandera`), so new institutions plug in through one interface.

### 2c. Evaluation that holds up
- [x] Nested cross-validation with Optuna tuning, repeated stratified CV, and a held-out audit set used only for the final fairness report.
  Tuning is searched inside each outer fold and scored on the part held out, so the report
  shows promised and delivered gains. The audit set is 600 students no other stage reads.
- [x] Bootstrap 95% CIs on every metric. DeLong's test for AUC differences. McNemar only at matched operating points, with Holm correction.
  Test metrics, capacity metrics and expected cost have intervals; DeLong reports the AUC
  difference with its own interval. Fairness gaps got theirs with the eighth milestone.
- [x] Calibration: ECE, reliability diagrams, Brier decomposition.
- [x] **Decision-focused evaluation:** pick the threshold from an explicit cost of a missed at-risk student versus an unnecessary outreach; report precision@k under advisor capacity (e.g. top 10% of a cohort); decision-curve analysis (net benefit).
  Three policies (`recall`, `cost`, `capacity`), each fitted on out-of-fold training
  predictions; precision and recall at 5%, 10% and 20% capacity; decision curves in the
  report, notebook 02 and the dashboard, which also has a what-if panel for costs and capacity.
- [x] **Glass-box baselines:** Explainable Boosting Machine (InterpretML), a sparse GAM and a point-based scoring system. If one matches the black boxes, say so; for high-stakes decisions that is the result that matters (Rudin, 2019).
  One matches: the EBM, against the best black box, on a test of champions chosen on training
  data. Reported in `report.md`, notebook 02, the API (`glass_vs_black`) and the dashboard.
- [x] **Uncertainty:** conformal prediction (MAPIE) with coverage guarantees, plus an "uncertain: refer to a human" band.
  Class-conditional sets from the out-of-fold predictions (written directly; no MAPIE needed),
  tested on the test set. A student the sets cannot decide is referred to an advisor in the
  API, the dashboard and the instructor report.

**Exit criteria:** every reported metric has a CI; a leaderboard covers synthetic and OULAD data; the operating point is chosen by a stated policy; the glass-box vs black-box comparison is published.

---

## Phase 3 — XAI you can measure (weeks 9–14)

**Goal:** turn "we show SHAP and LIME" into "we can show these explanations are faithful, stable and useful". This phase is the project's clearest research contribution.

**Status: complete (23 Dec 2026).** The first milestone, the ground-truth evaluation harness, is done
(22 Dec 2026):
- `xai_ed.groundtruth` is a benchmark that stands on its own: simulated courses, each feature's
  true effect on each student, and what truly happens to a student who follows a piece of
  advice. It scores any (students × features) array and any set of edits.
  [docs/explanation-benchmark.md](docs/explanation-benchmark.md) explains the scores, and a test
  runs its example.
- The new stage `xai-ed quality` runs it on every model: SHAP and LIME against the true Shapley
  values, counterfactual advice against the true P(mastery) (with and without knock-on effects,
  next to the best possible and to random advice), and interactions. Intervals over the test
  students say nothing about another class having trained another model, so every model is also
  fitted on ten fresh courses, with hand-set and with tuned hyperparameters. Results are in the
  report, the API (`GET /explanation-quality`, API 3.7.0), a new dashboard page and notebook 03.
- The SHAP and Counterfactual pages say, next to each explanation, how often this model gives a
  wrong reason and how much of its promise its advice keeps.
- Finding: **an exact explanation of a wrong model is a wrong explanation.** With the hand-set
  hyperparameters, XGBoost's and LightGBM's SHAP values rank a student's reasons no better than
  one list for everyone (τ 0.37 and 0.38, against 0.42 and 0.39). Tuned, they reach 0.55 and
  0.60. This is a stronger case for adopting the tuned hyperparameters than ROC-AUC was.
- Finding: **the best glass box explains itself better than the best black box**, each picked on
  prediction and paired by course: τ +0.10 [0.07, 0.13] hand-set and +0.07 [0.04, 0.10] tuned;
  27 [21, 33] and 18 [10, 26] points more of the promised rise delivered.
- Finding: **advice promises more than it delivers**, because the search looks for whatever
  raises the prediction, the model's mistakes included. Of the test students whom a model's
  advice takes to "on track", 19% (Random Forest) to 54% (logistic regression) truly get there.
  Recourse in Phase 4 should be judged on the true gain, not on the flip rate.
- Finding: SHAP and LIME agreeing is no proof. They agree best about the scorecard, where both
  are far from the truth. LIME beats SHAP only on the overfitted boosted trees, whose noise it
  smooths over.
- Found on the way: SHAP's interventional tree algorithm stores split points in single precision,
  so a student exactly on a split could take the wrong branch, and the values no longer added
  up (by up to 0.22 log-odds). The pipeline's own SHAP values use the other algorithm and were
  never affected. `ShapExplainer(interventional_trees=True)` works around it, checked against
  brute force.
- Limits: the simulated outcome is nearly additive, which suits additive models, and it is one
  outcome model. The measures that need no ground truth, for OULAD, are the next milestone.

The second milestone, checks where the truth is not known, is done (22 Dec 2026):
- `xai_ed.faithfulness` measures any model and any (students × reasons) array: deletion and
  insertion between a random order and the best one, sensitivity-n, agreement between refits and
  for an almost identical student. Columns that spell out one fact (OULAD's seven courses) are
  one reason. [docs/explanation-checks.md](docs/explanation-checks.md) explains the measures, and
  a test runs its example.
- The new stage `xai-ed checks` runs them, and remove-and-retrain, on every model for the
  simulated course, OULAD and UCI, and then asks what the checks are worth on ten simulated
  courses. Results are in the report, the API (`GET /explanation-checks`, API 3.8.0), a new
  dashboard page and notebook 03.
- Finding: **SHAP describes every model faithfully** (deletion 0.93–1.00 on OULAD, where one list
  for everyone gets 0.41–0.63), so what separates the models is stability. The sparse GAM and
  logistic regression keep the main reason for 92% of OULAD's students after a refit, XGBoost
  and LightGBM for 76% and 72%. On UCI's 519 training students no model keeps more than 76%.
- Finding: **the checks help but are no proof.** Over 14 models on ten courses they correlate
  with being right at 0.33 to 0.71 (Spearman): agreement after a refit (0.48 to 0.71) at least
  as well as faithfulness (0.47 to 0.48), agreement for a nudged student least. The scorecard passes deletion (0.98) with reasons far from the truth (τ 0.40).
- Finding: **for one student, instability is a real warning.** In all 14 models, students whose
  reasons change after a refit are given a wrong one more often (LightGBM 42% against 15%,
  sparse GAM 9% against 2%). This is the case for the next milestone: show it next to each
  explanation.
- Found on the way: refits on bootstrap samples make the EBM train for 62,000 rounds instead of
  2,400, because copies of the same student sit on both sides of its early-stopping split. The
  checks refit on random halves instead, which come closest to training on another class.
- Found on the way: on OULAD the points scorecard predicts better *without* its own four top
  reasons (ROC-AUC 0.769 against 0.740). Its search steps from three features straight to seven,
  so it is left with three where it may use six. To fix: search between the last two steps.
- Decision: neither OpenXAI nor Quantus. Quantus evaluates PyTorch and TensorFlow networks, and
  OpenXAI its own pre-trained networks and logistic regressions; all seven models here would
  need wrapping. The measures follow the same published definitions and are tested on cases with
  known answers.
- Limits: the remove-and-retrain losses compare sets of reasons, not explanations of one
  student; the refit agreement holds the hyperparameters fixed; and on real students a check can
  raise a warning but never prove an explanation right.

The third milestone, how sure an explanation is and other ways to explain, is done (23 Dec 2026):
- `xai_ed.confidence` gives every SHAP value a range. Each model is fitted again on 20 random
  halves of its training students, whose spread estimates the standard error (the delete-half
  jackknife). The stage `xai-ed confidence` stores the ranges per student and tests them on five
  simulated courses. The SHAP page draws them, fades uncertain reasons and says how often the
  main reason survives a refit; the instructor report and the API say the same.
- The stage `xai-ed methods` adds, for every model: a rule per student with at most three
  conditions, a tree of eight leaves with its fidelity, effect curves next to the truth, exact
  Shapley interactions, conditional SHAP values, reasons in three groups, and what similar
  students who succeeded did. A new dashboard page and three endpoints show them (API 3.9.0).
  [docs/explanation-methods.md](docs/explanation-methods.md) explains each, and a test runs its
  example. No new dependency.
- Finding: **the ranges keep their promise, which is not the truth.** They hold the average
  explanation of models trained on new classes 90–96% of the time, but the true effect only 14%
  (Random Forest) to 96% (LightGBM) of the time. A model that understates every effect does so
  whichever students it sees, so its narrow range is no comfort.
- Finding: **firm reasons can be relied on more.** One of the top three reasons is wrong 1–4% of
  the time when its range excludes zero. When it does not, 15–18% for the scorecard and the black
  boxes and 6% for the EBM. For LightGBM two reasons in
  three are not firm.
- Finding: **glass boxes can be explained in a sentence.** A short rule decides 80–92% of their
  predictions and 26–38% of the black boxes'; the rules hold for 96–99% of new students.
- Finding: **an example is decent advice.** Doing as similar successful students did truly raises
  a flagged student's P(mastery) by 11–14 points, more than XGBoost's and LightGBM's own
  advice does, though the effort differs. Phase 4 compares advice at equal effort.
- Finding: conditional SHAP values are somewhat closer to their own truth than interventional
  ones, but they credit device reliability, which has no effect of its own, in every model. The
  project keeps the interventional ones, which answer "what should change?".
- Limits: the ranges hold the hyperparameters and the calibration slope fixed; the conditional
  values assume a Gaussian copula; and the similar students are matched on three facts only.

**Ground-truth evaluation harness**
- [x] Global and local faithfulness: rank correlation and top-k precision between attributions and the simulator's true contributions, per model and per student.
- [x] Counterfactual **validity under the true model**: does the recommended change actually raise the *true* p(mastery), not just the model's?

**Standard metrics where there is no ground truth (OULAD)**
- [x] Faithfulness: deletion/insertion curves, ROAR (remove-and-retrain), sensitivity-n.
- [x] Stability: attribution variance across seeds, bootstrap-retrained models and small input perturbations (local Lipschitz estimate).
  Done with random halves in place of bootstrap samples, and as agreement of the rankings for an
  almost identical student in place of a Lipschitz constant, whose units differ between models.
- [x] Agreement: replace the top-5 overlap ([dashboard.py:536](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/dashboard.py#L536)) with Kendall τ, top-k Jaccard and sign agreement, framed around the "disagreement problem" (Krishna et al., 2022).
- [x] Consider OpenXAI or Quantus for standard implementations. Decided against both, see above.

**Better explanation methods**
- [x] SHAP with interventional vs conditional backgrounds. SES makes features correlated, and the two answer different questions.
  Path-dependent SHAP is compared too, for the tree models, and differs little from
  interventional (at most 0.06 τ).
- [x] Grouped attributions (behavior / prior knowledge / context), SHAP interaction values, PDP/ICE/ALE plots.
- [x] Anchors (rule explanations), a global surrogate tree with a fidelity score, and example-based explanations ("students like you who succeeded did …").
- [x] Uncertainty on attributions (bootstrap CIs), shown in the UI. From random halves in place of bootstrap samples, for the reason given above.

**Exit criteria:** an explanation-quality report is generated per model per dataset; the dashboard shows how confident each explanation is; the ground-truth benchmark is reusable as a standalone module. **All met.**

---

## Phase 4 — Fairness, recourse and responsible AI (weeks 12–17)

**Goal:** measure fairness properly, offer ways to improve it, and make sure the advice the system gives does not put extra burden on disadvantaged students.

**Status: complete (23 Dec 2026).** Evidence for the exit criteria:
- *Fairness report with intervals, intersectional groups and at least two mitigations:* `xai-ed equity`
  counts missed support and needless flags for SES, first-generation status, gender and all three
  together, with intervals, a permutation test and a minimum group size, and compares four remedies on
  five fresh courses.
- *Recourse-cost gap measured and reduced:* `xai-ed advice`. Low-SES students are asked for 1.5 to 1.9
  times the effort; support from the institution removes 27–54% of the gap.
- *Published:* [Model Card](docs/model-card.md), [Datasheet](docs/datasheet.md),
  [responsible use](docs/responsible-use.md).

Findings:
- **Most of the gap would remain with perfect knowledge.** Deciding with the true probabilities leaves 15
  and 16 points between SES thirds, as much as the models do. The groups are at risk at different
  rates, so one threshold cannot treat both alike.
- **The two harms fall on different groups.** At-risk high-SES students are missed more; low-SES and
  first-generation students are flagged without need more. A single gap hides this.
- **The simplest remedy is the best value**: a threshold per group, half way, takes 16 points to 9 at
  almost no cost for logistic regression. It must know the group. Constrained training costs most and
  does little for XGBoost, which memorises its training data.
- **Cheaper advice has less to spare.** Holding plans to 90% agreement among refits makes them last for
  tree models, but for logistic regression and the GAM the step-by-step advice still holds more often,
  because it asks for more.
- **"I cannot tell" is not equally reliable for all.** The conformal sets promise 90% over everyone. On
  20,000 new students they hold for 84–89% of at-risk high-SES students and, scorecard aside, for 85–87% of
  on-track low-SES ones. Sets calibrated per group would repair this, at the price of using the group.
- **Missing records treat groups alike, and cost students who are on track** (26 Dec 2026). A gap raises
  needless flags by 8–11 points, in every group about the same; how far SES thirds and generations are apart
  does not move beyond chance. But low-SES and first-generation students have more gaps, so more of
  them pay. Six on-track students in ten with a gap are flagged without need. Training on complete records only
  stays the worst way when gaps depend twice as strongly on the missing value; when they do not depend on it at
  all, the ways are about equally good. Only synthetic gaps were tried.

**Fairness measurement**
- [x] Move to Fairlearn's `MetricFrame`. Frame harms explicitly: **missed support** (at-risk students not flagged) and **stigma** (on-track students flagged). Equalized odds on both, plus calibration within groups.
  Written here, without Fairlearn: see
  [decision 4](docs/decisions/0004-own-implementations.md).
- [x] Bootstrap CIs on every gap, a minimum group size, and **intersectional** groups (SES × first-gen × gender).
  Missed support cannot be judged for combinations of three groups with 600 audit students.
- [x] Make tolerances configurable instead of hard-coded 0.10 / 0.80 ([fairness.py:135](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/src/fairness.py#L135)), and show "inconclusive" when the CI straddles the threshold.
- [x] Proxy audit: how well do the academic features predict SES or first-gen status? Do attributions differ systematically by group?
  Low SES and first-generation status can be told with ROC-AUC 0.69, gender with 0.54.

**Mitigation**
- [x] Pre-processing (reweighing), in-processing (`ExponentiatedGradient` with equalized odds) and post-processing (`ThresholdOptimizer`).
- [x] Plot the fairness–accuracy Pareto front so an institution chooses its trade-off explicitly and on the record.

**Recourse 2.0**
- [x] Replace greedy hill-climbing with **diverse** (DiCE) and **minimum-cost** (optimization-based) counterfactuals.
  Exhaustive search over at most three changes, up to three different plans.
- [x] A per-feature effort/cost model, enforced immutable and non-actionable features, plausibility checks (stays in-distribution), and **causal recourse** that respects the Phase 2 DAG (Karimi et al., 2021).
- [x] Robustness: does the recourse still work after the model is retrained?
- [x] **Recourse-cost gap** by group as a first-class fairness metric (today: 6.8 vs 4.8 steps, low vs high SES).
- [x] Split recommendations into **student-actionable** levers (practice, attendance) and **institution-actionable** ones (device loans, flexible scheduling, tutoring), so structural problems get structural answers.

**Governance**
- [x] A **Model Card** and a **Datasheet** with intended use and explicit out-of-scope uses (no punitive use, no admissions or tracking decisions).
- [x] A regulatory note: FERPA/GDPR data handling, and an EU AI Act checklist. Systems that evaluate learning outcomes in education are listed as high-risk in Annex III, which brings risk management, logging, human oversight and transparency duties.
  The duties for Annex III now apply from 2 December 2027.
- [x] Human oversight: advisor overrides with logged reasons, and a contest route for students ("this doesn't reflect my situation").
- [x] Privacy experiments: differentially private training or DP synthetic data (`diffprivlib`), and k-anonymity on exports.
  Membership attack, private logistic regression at six levels, anonymised export.

**Exit criteria:** a fairness report with CIs, intersectional groups and at least two mitigations compared; the recourse-cost gap is measured and reduced; Model Card and Datasheet are published.

---

## Phase 5 — Human-centered product (weeks 16–23)

**Goal:** go from a research dashboard to something advisors and students could actually use in a pilot.

**Status: the software is done (23 Dec 2026); the sessions with advisors are not.** The first half of the
exit criteria is met: Docker, access keys with roles, and an audit log ([operations](docs/operations.md)).
The second half needs people. Open:
- sessions with at least five advisors, and acting on what they find. Ready: [the guide](docs/pilot/usability-sessions.md),
  [invitation and consent](docs/pilot/materials.md), and `make pilot-session`, which sets one up;
- human raters for the texts, and native speakers for the Spanish and French ones. Ready:
  [what to check](docs/pilot/language-review.md) and `make language-sheet`;
- a language model whose texts people have judged (none is needed: templates are the default). Three were tried on
  25 Dec 2026, and one, for students only, is worth rating ([results](docs/pilot/text-ratings.md#what-three-models-did));
- the link from Canvas and Moodle, built on 24 Dec 2026, works from two real versions of Moodle. For
  Canvas, [the workflow](.github/workflows/trials.yml) that repeats this trial can now build one from its source;
  that part has not been run yet;
- an accessibility audit by somebody who uses a screen reader. Checked so far, on all 17 pages of the web app and
  the study: an automated scan (axe) for WCAG 2.2 AA in a real browser, light and dark, from 1,280 pixels down to 320;
  contrast of at least 8:1 where the scan could not tell; colours that colour-blind readers can tell apart; and
  the caseload and a case of the study with the keyboard alone.

Since 24 Dec 2026 a web app in `web/` gives each role its own area
([why](docs/decisions/0008-web-app.md)). The Streamlit dashboard still runs beside it.

**Role-based experiences**
- [x] **Student:** encouraging, specific, two or three actions at most, no raw risk score by default, and a way to say "this is wrong".
- [x] **Advisor:** a caseload queue ranked by risk and actionability that respects capacity, a per-student brief, and override with reason.
- [x] **Equity officer:** fairness and recourse monitoring over time.
- [x] **Researcher:** today's tabs, kept as an expert mode.
- [ ] Accessibility: WCAG 2.1 AA, colour-blind-safe palettes, a light theme (today's charts hard-code a dark layout), mobile layouts.
  *Partly done:* all but the audit with a screen reader ([what to try](docs/pilot/screen-reader.md)).

**Natural-language explanations**
- [ ] LLM-generated narratives grounded **strictly** in the SHAP and recourse JSON.
  *Partly done:* any language model can be connected, also one on your own computer, and what it leaves out is
  caught as well as what it gets wrong ([how](docs/operations.md#narratives)). Three real models were tried. They
  got past the checks with a few wrong statements, which are refused now. No text has been judged by a person.
- [x] Automatic faithfulness checks (every named factor and direction must match the attribution), reading-level control, multilingual output, and a template fallback.
  All planted mistakes are caught. They are worded like the templates, which is the easy case; 15 freely
  worded sentences are judged rightly too.
- [ ] Evaluate with both automatic checks and human raters.
  *Partly done:* `xai-ed texts` tries a model, makes blinded sheets for raters and adds up what they say
  ([guide](docs/pilot/text-ratings.md)). The automatic half is done for three models; the other half needs at
  least three people.

**API v1**
- [x] Versioned routes (`/v1`), typed response models, auth (API keys or OAuth2), rate limiting, request IDs.
- [x] Make CPU-bound endpoints plain `def` (run in FastAPI's threadpool). Today they are `async def` and block the event loop ([app.py:227](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/app.py#L227) onward).
- [x] A batch scoring endpoint, background jobs for slow explainers, `/healthz` and `/readyz`, Prometheus metrics.
- [x] Stop using test data as LIME's training distribution ([app.py:361](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/d2fc513/app.py#L361)).

**Integration and operations**
- [x] xAPI event ingestion (`xai-ed events`); validated CSV import.
- [ ] An LTI 1.3 tool for Canvas and Moodle; Caliper events.
  *Partly done:* both are built. On 25 Dec 2026 five invented people opened XAI-ED from a real Moodle 4.5 and 5.3,
  and each got what they should ([how to set it up](docs/operations.md#open-it-from-canvas-or-moodle)). The same trial
  with a Canvas built from its source is written, but has not been run.
- [x] Monitoring for data, calibration, fairness and explanation drift (Evidently or custom), with a retraining policy and model versioning.
  `xai-ed monitor`. On simulated classes it raises a false alarm at most 5% of the time and always
  notices a device-loan programme. A poorer cohort passes, rightly: the model still fits it.
- [x] PDF reports per student and per cohort.

**Exit criteria:** a pilot-ready deployment (Docker, auth, audit log); usability sessions with at least 5 advisors, with findings logged and acted on.

---

## Phase 6 — Validation, publication and community (weeks 20–30+)

**Goal:** show it works with people, and make it easy for others to build on.

**Status: prepared, not carried out (24 Dec 2026).** What can be written is written: the
[protocol](docs/study/protocol.md) with its sample size, the software that runs it and its analysis, a
[paper draft](docs/paper/paper.md) whose numbers come from the results, and the files of an open project. What is left needs the maintainer or other people:
ethics approval, participants, submission, publishing the site and a demo, and the 1.0.0 release with a DOI.

**Human-subjects study**
- [ ] Pre-register on OSF and get IRB/ethics approval.
  *Partly done:* the protocol and [a draft of the application](docs/study/ethics-application.md) are written.
- [ ] Between-subjects conditions: no explanation, SHAP, counterfactual, LLM narrative.
  *Partly done:* the software that runs the study is built (`make study`), with sentences from templates
  instead of a language model. It needs participants.
- [ ] Measures: decision accuracy, **appropriate reliance** (over- and under-reliance), trust calibration, time on task, and the System Causability Scale. Run with advisors and students.
  *Partly done:* all are recorded, and the analysis is written and tested on made-up answers. The questionnaire
  has to be entered: it is not ours to copy.

**Papers**
1. A ground-truth benchmark for explanations and recourse in educational early warning (EDM or LAK).
2. Recourse fairness: who carries the burden of change? (FAccT or AIES).
3. How explanations affect advisor decisions (CHI, L@S or AIED).

**Open-source maturity**
- [x] LICENSE (MIT or Apache-2.0), CONTRIBUTING, CODE_OF_CONDUCT, SECURITY.md, issue and PR templates.
- [ ] Semver releases, a PyPI package (`xai-ed`), Conventional Commits. Today's history is mostly "New" and "Modified".
  *Partly done:* the package is built and tried on its own, and a workflow publishes a version when started by
  hand ([how](docs/releasing.md)). Nothing has been released.
- [ ] A docs site (MkDocs Material) with tutorials, API reference and architecture decision records.
  *Partly done:* the site is complete and builds without warnings, and a workflow publishes it when started
  by hand. It has not been published.
- [ ] `CITATION.cff`, a Zenodo DOI per release, and `make paper` to regenerate every figure and table.
  *Partly done:* all but the DOI.
- [ ] A hosted demo (Hugging Face Spaces or Streamlit Community Cloud) on synthetic data.
  *Partly done:* `make demo` shows it here, and the files for a Space are in `demo/`
  ([how](docs/releasing.md#the-public-demonstration)). It is not online.

**Exit criteria:** user study completed; at least one paper submitted; v1.0.0 released with DOI; public benchmark and leaderboard online.

---

## 4. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Results hold only on synthetic data | OULAD in Phase 2; report synthetic and real results side by side |
| Scope creep across seven phases | Each phase has a hard exit gate; Phase 0–1 items block everything else |
| An LLM narrative misstates the model | Grounded generation, automatic factor/direction checks, template fallback |
| Use for punitive tracking | Model Card out-of-scope uses, no punitive endpoints, human oversight and contestability |
| Slow explainers in the request path | Exact TreeExplainer/LinearExplainer, caching, background jobs for LIME |
| Privacy when piloting with real institutions | Start with public anonymized data; data-use agreements and IRB before any pilot; DP experiments |
| Fairness "fixes" that hide harm | Always show the Pareto front and CIs; mitigation is a documented institutional choice |

---

## 5. Start here: the first 10 tickets

1. ✅ Add `student_id`; key every stored explanation by it (fixes finding 1).
2. ✅ Store full SHAP vectors for all test students as Parquet; add the stored-vs-live regression test.
3. ✅ Fix or remove the precomputed branch of `/explain/shap`; add API contract tests (finding 2).
4. ✅ Write `outputs/splits.json` once and read it everywhere.
5. ✅ Flip the positive class to at-risk; add at-risk recall, precision and PR-AUC (finding 3). Done as at-risk metrics; the label is unchanged.
6. ✅ Calibrate the models and re-derive risk tiers (finding 4).
7. ✅ Take stress and device reliability out of student-facing actions; rewrite the student copy (finding 7).
8. ✅ Add `pyproject.toml`, a lockfile, ruff, and a GitHub Actions workflow that runs the test suite.
9. ✅ Document `libomp` and the Python version; remove the empty `outputs/metrics.json`.
10. ✅ Add bootstrap CIs to the fairness gaps and show "inconclusive" when a CI crosses its threshold (finding 6).

---

## Appendix: how the audit numbers were produced

Measured on 16 Dec 2026, Python 3.12, scikit-learn 1.10, SHAP 0.54, NumPy 2.5, on the then-committed
`data/student_data.csv` (the first simulator; `--scenario legacy` reproduces it):

- `pytest tests/`: 46 passed.
- `python scripts/run_all.py --models logreg,rf`: XGBoost and LightGBM could not load without `libomp` on macOS.
- Test set: LogReg AUC 0.802, RF AUC 0.803; McNemar p = 0.0013.
- Explanation mismatch: for test students 0–9, the stored RF top-5 SHAP features were compared with live TreeExplainer output for (a) the student the dashboard shows and (b) the student at the same position in `X_test.sample(300, random_state=42)`. They matched (b) and never (a).
- Fairness: `compute_fairness_metrics` on the RF test set, plus 300 bootstrap resamples for the equal-opportunity gap CI.
- Recourse: `generate_counterfactual` on all 142 students RF predicts at-risk, grouped by SES tercile.
- Ground truth: the true importance of each feature is the mean absolute centred term of the generator's logit (exact SHAP of the true model), compared with RF mean |SHAP| by Spearman correlation.
- API: `fastapi.testclient.TestClient` against `app.py` with the trained models.

### References

- Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*.
- Vovk, V., Gammerman, A., Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Vovk, V. (2015). Cross-conformal predictors. *Annals of Mathematics and Artificial Intelligence*.
- Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2021). Predictive inference with the jackknife+. *Annals of Statistics*.
- Krishna, S. et al. (2022). The disagreement problem in explainable machine learning: A practitioner's perspective.
- Karimi, A.-H., Schölkopf, B., Valera, I. (2021). Algorithmic recourse: from counterfactual explanations to interventions. *FAccT*.
- Mothilal, R. K., Sharma, A., Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations (DiCE). *FAT\**.
- Ustun, B., Spangher, A., Liu, Y. (2019). Actionable recourse in linear classification. *FAT\**.
- Baker, R. S., Hawn, A. (2022). Algorithmic bias in education. *International Journal of Artificial Intelligence in Education*.
- Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*.
- Holzinger, A., Carrington, A., Müller, H. (2020). Measuring the quality of explanations: the System Causability Scale. *KI – Künstliche Intelligenz*.
