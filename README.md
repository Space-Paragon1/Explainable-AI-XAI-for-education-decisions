# Explainable AI for Educational Decision-Making (XAI-ED)

> An end-to-end explainable AI pipeline for flagging students who may need support —
> with calibrated probabilities, an explicit at-risk decision rule, exact SHAP explanations
> stored per student, LIME and counterfactuals, fairness auditing, an interactive
> dashboard, a REST API, reproducible notebooks and a test suite.

---

## Overview

XAI-ED bridges the gap between machine learning and transparent educational
decision-making. Opaque "black-box" predictions raise ethical, pedagogical and trust
concerns in education. This project embeds explainability at every layer of the system —
from model training and evaluation to student-facing language, instructor reports,
counterfactual recommendations and group-level fairness auditing.

**Key contributions:**

1. **Dual-audience explanations** — The same SHAP computation produces an asset-based
   message for the student ("What's working for you", "What could help most this week")
   *and* a technical instructor report with the risk tier, threshold, SHAP feature table,
   structural factors and a counterfactual summary. Students never see numbers, and are
   never told that stress or device access is something they did wrong; those appear only
   in the instructor view, as circumstances with suggested institutional support.
2. **Exact, consistent explanations** — SHAP uses TreeExplainer (RF, XGBoost, LightGBM)
   and LinearExplainer (Logistic Regression), all in one output space: calibrated log-odds
   of mastery. For every student, `base_value + sum(SHAP)` equals the model's output.
   Explanations for every test student are stored by `student_id`, and every stored
   explanation is checked against a live one before it is shown.
3. **Calibrated probabilities and an explicit decision rule** — Each model is calibrated
   (Platt scaling on out-of-fold scores) and given a decision threshold chosen on training
   data to catch 80% of at-risk students. Models report at-risk recall, precision and
   PR-AUC, and expected calibration error.
4. **Equity-aware dataset** — Demographic features (gender, SES, first-gen) are generated
   with realistic structural correlations (low SES → less study time, attendance and
   device reliability; first-gen → lower prerequisite mastery), producing genuine fairness
   gaps for meaningful bias evaluation.
5. **Actionable counterfactuals** — Greedy hill-climbing over **6 behaviours a student
   controls** (practice, study time, attendance, quiz attempts, prerequisite review,
   hint dependence) finds the smallest change that reaches the model's threshold.
6. **Statistical rigour** — 95% bootstrap intervals on every test metric, DeLong's test
   for differences in ROC-AUC, McNemar's test with both models flagging the same number of
   students, Holm correction across model pairs, the Brier score decomposition, reliability
   diagrams, and 5-fold cross-validation (threshold chosen inside each fold).
7. **Decision-focused evaluation** — the threshold comes from a stated policy (catch a share
   of at-risk students, minimise a stated cost, or fit advisor capacity); the reports show
   the cost ratio each threshold implies, precision and recall when advisors can reach only
   the top 5, 10 or 20%, and decision curves.

The roadmap for the next phases is in [ROADMAP.md](ROADMAP.md).

---

## Requirements

- **Python 3.11 or newer**
- **[uv](https://docs.astral.sh/uv/)** (recommended): installs the exact versions pinned in
  `uv.lock`
- **macOS only:** XGBoost and LightGBM need the OpenMP runtime:

  ```bash
  brew install libomp
  ```

- **Docker** (optional): runs the pipeline, API and dashboard with no local Python setup

---

## Quick Start

### 1. Install

```bash
make install
```

This creates `.venv/` from `uv.lock` with the API, the dashboard and the dev tools, and
installs the pre-commit hooks. Without uv, `pip install -e ".[all]"` installs the package
with the newest compatible versions instead of the locked ones.

### 2. Run the pipeline

```bash
make all
```

| Stage | Make target | Writes |
|-------|-------------|--------|
| Data | `make data` | `data/student_data.csv`, left as is if it already matches the settings |
| Train | `make train` | `outputs/splits.json`, `outputs/models/{model}.joblib` and `{model}.manifest.json` |
| Explain | `make explain` | SHAP for every test student and LIME for 100, keyed by `student_id`, in `outputs/explanations/` |
| Evaluate | `make evaluate` | `outputs/metrics/metrics.json`: test metrics with 95% intervals, decision policies and curves, 5-fold CV, calibration, DeLong and McNemar tests |
| Fairness | `make fairness` | `outputs/metrics/fairness.json`: group metrics per model, with the tolerances used |
| Report | `make report` | `outputs/report.md`: a readable summary of the run |

Make runs only what is out of date. A second `make all` does nothing; editing
`src/xai_ed/fairness.py` reruns fairness and the report; changing a setting that affects
training retrains; changing the log level does nothing. `make verify` then checks the run's
artifacts, including the quality bars (ROC-AUC above 0.70, calibration error below 0.05).

The dashboard, the API, the notebooks and the scripts all read the same
`outputs/splits.json`, so a student is the same student everywhere.

### 3. The `xai-ed` command

Make calls the `xai-ed` command line, which also runs on its own:

```bash
uv run xai-ed run                          # every stage, uncached
uv run xai-ed train --models logreg,rf     # one stage, some models
uv run xai-ed train --policy cost          # thresholds from stated costs
uv run xai-ed explain --skip-lime          # SHAP only (much faster)
uv run xai-ed evaluate --skip-cv
uv run xai-ed data --n 5000 --seed 7 --regen
uv run xai-ed config                       # the effective settings, as JSON
```

Every command takes `--data-dir`, `--outputs-dir`, `--models`, `--log-level` and
`--log-format json`. `python scripts/run_all.py` is the same as `xai-ed run`.

### 4. Configuration

Every setting lives in one place, `xai_ed.settings.Settings`: dataset size and seeds, the
split, the models and their hyperparameters, the decision policy and its costs, bootstrap
intervals, cross-validation, LIME sample sizes, fairness tolerances and logging. Highest priority first, a setting comes
from:

1. a command-line option (`--target-recall 0.85`, `--policy cost`);
2. an environment variable `XAI_ED_<FIELD>`, with `__` for nested fields
   (`XAI_ED_HYPERPARAMETERS__RF__N_ESTIMATORS=500`);
3. a `.env` file (copy [`.env.example`](.env.example), which lists every setting);
4. the default.

`xai-ed config` prints the values in effect.

### 5. Dashboard and API

```bash
make dashboard     # http://localhost:8501
```

```bash
make api           # http://localhost:8000/docs
```

### 6. Docker

```bash
make docker-up
```

This builds one image from `uv.lock`, runs the pipeline once into a named volume (later
starts reuse it), then serves the API on :8000 and the dashboard on :8501. Settings come
from `.env`. `make docker-down` stops it.

### 7. Tests and checks

```bash
make test          # the test suite
```

```bash
make check         # ruff, mypy, and the tests with an 85% coverage gate
```

### 8. Explain one student from the command line

```bash
uv run python scripts/explain_student.py --list
```

```bash
uv run python scripts/explain_student.py --student-id S00042 --model xgb
```

### 9. The research notebooks

The four notebooks, rendered with every table and figure, are in
[`docs/notebooks/`](docs/notebooks/) and can be read on GitHub without running anything.
To run them yourself, open `notebooks/` in Jupyter or VS Code after `make all`.
`make notebooks` executes all four against a small fresh run (as CI does), and
`make notebooks-render` refreshes `docs/notebooks/` from the full run.

`XAI_ED_DATA_DIR` and `XAI_ED_OUTPUTS_DIR` point the pipeline, dashboard, API, notebooks and
scripts at other folders.

---

## How It Works

### Student IDs and the split

Every student has a stable `student_id` (`S00000`–`S02999`). The train/test split is made
once by the train stage and saved to `outputs/splits.json` with the dataset's SHA-256. Every
stored artifact is keyed by `student_id`, never by row position. If the dataset changes
after the split was written, loading it warns you to re-run the pipeline.

### Calibration and the decision threshold

The label is `mastery` (1 = on track, 0 = at risk). Each model is a `CalibratedModel`:

1. A base pipeline trained **without** class weights, so its scores are not pushed away
   from the real base rate.
2. Platt scaling fitted on 5-fold out-of-fold scores of the base model:
   calibrated log-odds of mastery = `a · base_score + b`.
3. A decision threshold chosen on the same out-of-fold predictions by a stated policy.
   Imbalance is handled here, not with `class_weight`.

A student is **flagged for support** when calibrated P(mastery) is below the model's
threshold. The test set is never used to choose anything. `XAI_ED_DECISION_POLICY` (or
`--policy`) picks the policy:

| Policy | The threshold… | Settings |
|---|---|---|
| `recall` (default) | catches a target share of at-risk students | `TARGET_AT_RISK_RECALL` (0.8) |
| `cost` | minimises missed at-risk students × their cost + unneeded outreaches × theirs | `COST_MISSED_AT_RISK` (5), `COST_UNNEEDED_OUTREACH` (1) |
| `capacity` | flags the share of students advisors can reach, highest risk first | `OUTREACH_CAPACITY` (0.2) |

Whatever the policy, a threshold *t* on calibrated probabilities is the best rule exactly
when a missed at-risk student is worth *t* / (1 − *t*) unneeded outreaches. The report shows
this implied cost ratio, and what each of the three policies would have chosen, for every
model.

### Risk tiers

| Tier | Rule |
|------|------|
| **High risk** | Flagged, and P(mastery) < 0.5 |
| **Elevated risk** | Flagged, but P(mastery) ≥ 0.5 |
| **On track** | Not flagged |

Tiers always agree with the flag.

### Explanation stores

| File | Contents |
|------|----------|
| `{model}_shap_values.parquet` | `student_id`, one column per feature, `base_value`, `model_output`, `p_mastery`, `output_space` |
| `{model}_lime_values.parquet` | `student_id`, one LIME weight per feature, `p_mastery` |

The dashboard and scripts look a student up by ID and use the stored SHAP row only if its
`model_output` matches the live model's to within 1e-6; otherwise they recompute it. The
API always computes SHAP live (it takes milliseconds).

### Provenance and reproducibility

Each trained model is saved with a manifest, `{model}.manifest.json`, recording the model
file's SHA-256, the dataset's SHA-256, the git commit and whether the working tree had
uncommitted changes, the settings used, library versions, the platform, the calibration
and the test metrics. Before unpickling a model, the API and the dashboard check its
SHA-256 against the manifest and refuse a file that does not match; the reason appears in
`model_load_errors` at `GET /`, and `GET /models/{name}/manifest` returns the manifest.

Metrics are rounded to 10 significant digits before they are written, so two runs on the
same machine produce byte-identical files. The nightly CI job checks this by running the
full pipeline twice from scratch and comparing the outputs. Across operating systems,
Logistic Regression and LightGBM give identical results. Random Forest and XGBoost differ
slightly between the macOS and Linux builds of the same library versions (ROC-AUC within
0.003, calibration error within 0.01), so compare runs made on the same platform.

---

## Project Structure

```
XAI-ED/
├── src/xai_ed/              The installable package
│   ├── settings.py          Every setting, from defaults, .env, environment or CLI
│   ├── config.py            Paths, feature lists, model names
│   ├── cli.py               `xai-ed`: one pipeline stage or all of them
│   ├── pipeline.py          Stages: data → train → explain → evaluate → fairness → report
│   ├── service.py           XaiService: verified models, data and explanations for the apps
│   ├── manifest.py          Model manifests and SHA-256 verification
│   ├── logs.py              Structured logging (text or JSON lines)
│   ├── data_gen.py          Synthetic dataset generator (stable IDs, equity gaps)
│   ├── data_loader.py       CSV loading, student IDs, the stored train/test split
│   ├── train_model.py       4 base pipelines + CalibratedModel (Platt + threshold)
│   ├── decision.py          One decision rule: threshold, P(mastery), flag
│   ├── evaluate.py          Metrics (vectorized), Brier decomposition, CV, model comparison
│   ├── inference.py         Bootstrap intervals, DeLong, matched McNemar, Holm
│   ├── policy.py            Decision policies, cost, capacity metrics, decision curves
│   ├── explain.py           Exact SHAP (Tree/Linear), per-student Parquet store
│   ├── lime_explain.py      LIME explanations and their Parquet store
│   ├── counterfactual.py    Greedy hill-climbing over 6 controllable behaviours
│   ├── translator.py        Student view + instructor view text, risk tiers
│   └── fairness.py          Group-level fairness metrics + SES auto-binning
├── app.py                   FastAPI REST API
├── dashboard.py             Streamlit entry point: navigation and sidebar
├── ui/                      Dashboard context, shared components and charts
│   └── pages/               One module per page
├── scripts/
│   ├── run_all.py           Same as `xai-ed run`
│   ├── explain_student.py   Full report for one student, by ID
│   └── render_notebooks.py  Execute the notebooks into docs/notebooks/
├── notebooks/               01 data · 02 models · 03 XAI · 04 case studies (outputs stripped)
├── docs/
│   ├── notebooks/           The same notebooks, rendered with their outputs
│   └── images/              Dashboard screenshots
├── tests/                   pytest suite; golden texts in tests/golden/
├── data/
│   └── student_data.csv     3,000 synthetic students with IDs and demographics
├── outputs/                 Written by the pipeline (gitignored)
│   ├── splits.json          Train/test student IDs, seed, dataset SHA-256
│   ├── models/              {model}.joblib + {model}.manifest.json
│   ├── metrics/             metrics.json (test with CIs, policies, CV, tests), fairness.json
│   ├── explanations/        SHAP/LIME Parquet stores, index.json, summary PNGs
│   ├── figures/             Figures saved by the notebooks
│   └── report.md            Summary of the run
├── .github/workflows/       ci.yml (every push), nightly.yml (full run, reproducibility)
├── Makefile                 Cached pipeline and dev tasks (`make help`)
├── pyproject.toml           Package, dependencies, ruff/mypy/pytest settings
├── uv.lock                  Exact versions of every dependency
├── Dockerfile               One image for the pipeline, API and dashboard
├── docker-compose.yml       pipeline → api (:8000) + dashboard (:8501)
├── .env.example             Every setting, documented
└── ROADMAP.md               Phased plan
```

---

## Features

### Models

| Model | Type | Imbalance handling | SHAP explainer | Base score explained |
|-------|------|--------------------|----------------|----------------------|
| Logistic Regression | Linear | Decision threshold | LinearExplainer | log-odds |
| Random Forest | Ensemble (300 trees) | Decision threshold | TreeExplainer | probability |
| XGBoost | Gradient boosting | Decision threshold | TreeExplainer | log-odds |
| LightGBM | Gradient boosting | Decision threshold | TreeExplainer | log-odds |

All SHAP values are reported in calibrated log-odds of mastery (the base score's SHAP
values scaled by the Platt slope), so they are comparable across models.

### Explainability

| Method | Scope | Models | Output |
|--------|-------|--------|--------|
| SHAP (exact) | Global + local | All | Beeswarm PNG, per-student Parquet for every test student |
| LIME | Local (+ global summary) | All (model-agnostic) | Summary PNG, per-student Parquet |
| Counterfactual | Local | All | Minimal edits, steps taken, change in probability |

### Evaluation

| Metric | Description |
|--------|-------------|
| At-risk recall | Share of truly at-risk students who are flagged |
| At-risk precision | Share of flagged students who are truly at risk |
| At-risk PR-AUC | Average precision with at risk as the positive class |
| Flag rate | Share of students flagged |
| ECE | Expected calibration error (10 equal-width bins) |
| ROC-AUC, Brier, MCC | Discrimination, probability accuracy, balanced correlation |
| Accuracy / precision / recall / F1 | For the on-track class, kept for continuity |
| Brier decomposition | Reliability (calibration error), resolution and uncertainty (Murphy, 1973) |
| Precision and recall at k | When advisors can reach only the highest-risk 5, 10 or 20% of students |
| Expected cost | Per student, from the stated costs of a miss and of an unneeded outreach |
| Implied cost ratio | The cost of a miss, in unneeded outreaches, that makes the threshold optimal |
| Decision curves | Net benefit across risk thresholds, against reaching everyone or no one (Vickers & Elkin, 2006) |
| 95% intervals | Percentile bootstrap over test students, 2,000 seeded resamples, for every metric above |
| 5-fold CV (mean ± std) | Threshold chosen inside each training fold |
| DeLong's test | Difference in ROC-AUC between two models on the same students, with its interval |
| McNemar's test | Exact test of who is flagged, with both models flagging the same share of students |
| Holm correction | Across the six model pairs, separately for each test |
| Calibration curves | Reliability diagrams |

### Results

Test set: 600 students, 23.5% at risk. Thresholds were chosen on training data only.
From `make all` (seed 42) on macOS; on Linux the Random Forest and XGBoost figures differ
slightly (see [Provenance and reproducibility](#provenance-and-reproducibility)):

| Model | Threshold | At-risk recall | At-risk precision | At-risk PR-AUC | Flag rate | ROC-AUC | ECE | Mean P(mastery) | CV at-risk recall | CV ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.791 | 0.773 | 0.433 | 0.591 | 0.420 | 0.804 | 0.033 | 0.760 | 0.801 ± 0.017 | 0.837 ± 0.015 |
| Random Forest | 0.821 | 0.766 | 0.425 | 0.590 | 0.423 | 0.803 | 0.033 | 0.765 | 0.825 ± 0.035 | 0.813 ± 0.016 |
| XGBoost | 0.802 | 0.794 | 0.415 | 0.562 | 0.450 | 0.791 | 0.027 | 0.759 | 0.809 ± 0.037 | 0.804 ± 0.018 |
| LightGBM | 0.803 | 0.787 | 0.391 | 0.568 | 0.473 | 0.781 | 0.032 | 0.760 | 0.817 ± 0.031 | 0.803 ± 0.015 |

Reading the table: every model catches about 77–79% of at-risk test students, and about
4 in 10 flagged students are truly at risk, so roughly 42–47% of students are flagged.
That is the cost of an 80% recall target on a dataset where about 1 in 4 students is at
risk; `--target-recall` moves the trade-off. Mean predicted P(mastery) matches the real
rate (0.765), and calibration error is about 0.03.

**How sure are these numbers?** With 600 test students the 95% intervals are wide: ROC-AUC
0.804 [0.765, 0.842] for Logistic Regression and at-risk recall 0.773 [0.707, 0.843]; every
model's recall interval includes the 80% target. The four models cannot be told apart. DeLong's
test finds no ROC-AUC difference between any pair (the largest is 0.023, LogReg vs
LightGBM, interval −0.003 to 0.049, Holm p = 0.46), and with every model flagging the same
23.5% of students, McNemar's test finds no difference in who is flagged (Holm p ≥ 0.36).
Logistic Regression is as good as the tree ensembles, as expected for a dataset whose label
is generated linearly. Bootstrap intervals for ECE sit mostly above the estimate, because
binned ECE is biased upward on resamples that repeat students; read them as a rough range.

**What does a threshold mean?** The 80% recall target implies that one missed at-risk student
is worth about 4 unneeded outreaches (implied cost ratio 3.8–4.6). Stating a ratio of 5
instead (`--policy cost`) gives thresholds of 0.81–0.83 and flags 45–54% of students. If
advisors can reach only the highest-risk 10% of students (60 of 600), about two in three of
them are at risk (precision 0.63–0.68), but they are only 27–29% of all at-risk students.
`outputs/report.md` has the full tables, and the Model Comparison page lets you try other
costs and capacities.

### Fairness Analysis

Group-level metrics across three demographic axes (demographics are never model inputs):

| Axis | Type | Groups |
|------|------|--------|
| Gender | Categorical | Female / Male / Non-binary |
| First-generation student | Binary | First-Gen / Continuing |
| SES index | Continuous (auto-binned) | Low / Medium / High |

Computed per group, with "positive" meaning *predicted on track*:
- **Equal Opportunity Gap** — max − min true positive rate across groups (≤ 0.10)
- **Demographic Parity Gap** — max − min positive prediction rate (≤ 0.10)
- **Disparate Impact Ratio** — min / max positive prediction rate (80% rule: ≥ 0.80)

The tolerances are settings (`XAI_ED_FAIRNESS__DISPARATE_IMPACT_MIN` and so on), and
`outputs/metrics/fairness.json` records the ones used next to each result. In the current
run every model passes on gender and first-generation status and fails on SES: disparate
impact is 0.51–0.58, because the structural gaps built into the data (less study time,
attendance and device reliability for low-SES students) carry through to the predictions.
Mitigation is Phase 4 of the [roadmap](ROADMAP.md).

### Dashboard (9 pages)

Each page is its own module in `ui/pages/` with its own URL. The model and student chosen
in the sidebar stay selected as you move between pages, and every page reads models,
data and stored explanations through the same verified service as the API.

| Page | Contents |
|------|----------|
| Home | Project abstract, architecture, quick metrics |
| Student Overview | Student picked by ID, "flagged for support" badge, calibrated probability, student-friendly explanation |
| SHAP Explanations | Global SHAP and LIME, full 10-feature local SHAP, LIME for the selected student, agreement |
| Counterfactual | Smallest set of behaviour changes that reaches the threshold |
| What-If Simulator | 10 sliders with live prediction |
| Model Comparison | At-risk metrics with 95% intervals, DeLong and McNemar tests (Holm-adjusted), every policy's operating point, a what-if panel for costs and capacity, ROC, calibration and decision curves |
| Fairness Analysis | Gender / first-gen / SES group metrics with pass/fail indicators |
| Research Metrics | CV stability, Brier decomposition, SHAP–LIME agreement (joined on `student_id`), counterfactual flip rates by tier |
| Instructor Report | Technical report with structural factors, downloadable JSON with the full SHAP vector |

The screenshots in `docs/images/` were taken before the Phase 0 changes and will be
replaced.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check, model list, any model that failed to load and why, endpoint index |
| GET | `/models/metrics` | All model metrics on the test set, with the 95% intervals saved by the evaluate stage |
| GET | `/models/{name}/manifest` | Provenance of a trained model: hashes, commit, settings, library versions |
| POST | `/predict` | Calibrated P(mastery), threshold, flag and risk tier |
| POST | `/explain/shap` | Exact SHAP explanation, computed live |
| POST | `/explain/counterfactual` | Minimal edits to reach the threshold |
| POST | `/explain/lime` | LIME local explanation |
| POST | `/fairness` | Group-level fairness analysis |
| POST | `/models/compare` | DeLong's ROC-AUC test and McNemar's test at a matched flag rate |

`/predict` and `/explain/shap` return:

| Field | Meaning |
|-------|---------|
| `prediction` | `"at-risk"` or `"on-track"` |
| `flagged_at_risk` | `true` when P(mastery) < `decision_threshold` |
| `mastery_probability` | Calibrated P(mastery) |
| `at_risk_probability` | 1 − `mastery_probability` |
| `decision_threshold` | The model's threshold |
| `risk_tier` | `High risk`, `Elevated risk` or `On track` |

`/explain/shap` also returns `shap_values` (all 10 features), `base_value`, `output_space`,
`top_features`, `top_contributions` and `student_explanation`. A legacy `student_index`
field in the request is ignored.

An unknown model name returns 404 with the list of available models. Endpoints that need
the dataset (metrics, fairness, model comparison) return 503 with the command to run when the
pipeline has not been run yet.

### Example: Predict

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rf",
    "features": {
      "study_time_min": 250,
      "practice_completion_rate": 0.72,
      "avg_quiz_score": 75,
      "quiz_attempts": 5,
      "hint_usage_rate": 0.3,
      "attendance_rate": 0.88,
      "days_since_last_activity": 2,
      "stress_index": 0.4,
      "prereq_mastery": 0.65,
      "device_reliability": 0.9
    }
  }'
```

### Example: Compare Models

```bash
curl -X POST http://127.0.0.1:8000/models/compare \
  -H "Content-Type: application/json" \
  -d '{"model_a": "rf", "model_b": "logreg", "flag_rate": 0.1}'
```

The answer has two parts. `auc` is DeLong's test: both ROC-AUCs, their `difference` with
`difference_lower` and `difference_upper`, `z` and `p_value`. `mcnemar` is the exact
McNemar test with each model flagging `flag_rate` of the students (default: the training
at-risk rate): `n01` students model A gets wrong and B gets right, `n10` the reverse,
`p_value` and `significant`. A single comparison is not Holm-adjusted; `metrics.json` has
the adjusted p-values for all pairs. API version 3.0.0 changed this response: version 2
returned one McNemar test with each model at its own threshold.

---

## Dataset

3,000 synthetic students: a `student_id`, 10 academic features, 3 demographic features
and 1 target.

### Academic Features (used in model training)

| Feature | Range | Distribution |
|---------|-------|--------------|
| `study_time_min` | 0–900 min/wk | Normal(220, 110), SES-adjusted |
| `practice_completion_rate` | 0–1 | Beta(2.2, 1.8) |
| `avg_quiz_score` | 0–100 | Normal(72, 14), SES-adjusted |
| `quiz_attempts` | 0–25 | Poisson(4.5), first-gen adjusted |
| `hint_usage_rate` | 0–1 | Beta(1.7, 3.0), first-gen adjusted |
| `attendance_rate` | 0–1 | Beta(4.0, 1.6), SES-adjusted |
| `days_since_last_activity` | 0–30 days | Gamma(2.2, 2.2), SES-adjusted |
| `stress_index` | 0–1 | Beta(2.0, 2.2), SES + first-gen adjusted |
| `prereq_mastery` | 0–1 | Beta(2.5, 2.0), first-gen adjusted |
| `device_reliability` | 0–1 | Beta(5.0, 1.8), SES-adjusted |

`stress_index` and `device_reliability` describe circumstances rather than choices. They
stay in the model and the instructor view but are never suggested to students as changes.

### Demographic Features (fairness analysis only — NOT used in training)

| Feature | Values | Equity effect |
|---------|--------|---------------|
| `gender` | 0=female, 1=male, 2=non-binary | Independent (no feature adjustment) |
| `ses_index` | 0.0–1.0 continuous | Low SES: −55 min study, −7% attendance, −12% device reliability |
| `first_gen` | 0/1 (35% prevalence) | First-gen: −9% prereq mastery, fewer quiz attempts, higher hint usage |

### Target

`mastery` — 1 = on track, 0 = at risk. Drawn from a sigmoid of a linear combination of
academic features; the bias term (−6.0) gives about 76% mastery (76.5% for n = 3,000,
seed 42), so about 1 in 4 students is at risk. Low-SES and first-generation students show
materially lower mastery rates, enabling realistic fairness gap analysis.

---

## Counterfactual Engine

Greedy hill-climbing over **6 controllable behaviours**:

| Feature | Direction | Interpretation |
|---------|-----------|----------------|
| `practice_completion_rate` | Increase | Do more practice problems |
| `study_time_min` | Increase | Study longer each week |
| `attendance_rate` | Increase | Attend more sessions |
| `quiz_attempts` | Increase | Take more practice quizzes |
| `prereq_mastery` | Increase | Review prerequisite material |
| `hint_usage_rate` | Decrease | Attempt problems before using hints |

At each step the engine tries every change and applies the one that most increases the
calibrated probability of mastery, stopping when it reaches the model's decision threshold
or the step limit. The result includes `edits`, `steps_taken`, `delta_prob` and
`threshold`. When behaviour changes alone cannot reach the threshold, the instructor report
says structural support is likely needed.

---

## Notebooks

| Notebook | Contents |
|----------|----------|
| `01_data_exploration.ipynb` | Feature distributions by class, correlation heatmap, equity gaps, feature–mastery correlations |
| `02_model_comparison.ipynb` | Calibrated models, at-risk metrics with bootstrap intervals, 5-fold CV, ROC + at-risk precision–recall + calibration curves, DeLong and matched McNemar tests with Holm correction, decision policies, capacity metrics and decision curves, learning curves |
| `03_xai_deep_dive.ipynb` | SHAP global/local (with additivity check), SHAP–LIME agreement by `student_id`, counterfactual flip rates by tier, fairness on all 3 axes |
| `04_case_studies.ipynb` | Four students chosen by rule (strong, near the threshold, elevated risk, high risk): profiles, SHAP, counterfactuals, student and instructor text, radar chart |

Rendered copies with every output are in [`docs/notebooks/`](docs/notebooks/). The
sources in `notebooks/` are committed without outputs (a pre-commit hook strips them), so
diffs show code changes only.

---

## Test Suite

279 tests across 16 modules, about 80 seconds with coverage (92%). CI fails below 85%.
XGBoost and LightGBM cases are left out automatically when those libraries cannot load.

| File | Tests | Coverage |
|------|------:|----------|
| `test_translator.py` | 67 | Student text never mentions stress/device, numbers or blaming words; instructor report routes structural factors; tiers agree with the flag |
| `test_translator_golden.py` | 6 | Student and instructor texts for three risk profiles match the files in `tests/golden/` word for word |
| `test_foundation.py` | 29 | Settings from the environment, hyperparameters reaching the classifier, logging, manifests and tamper detection, the service layer, byte-identical metrics, each pipeline stage, the CLI |
| `test_api.py` | 25 | Every documented endpoint returns 2xx; prediction fields agree; SHAP adds up to the returned probability; saved intervals bracket live metrics; model comparison matches `metrics.json`; 404/422 handling |
| `test_calibration.py` | 18 | Platt fit, threshold meets the at-risk recall target, mean P(mastery) = base rate, no class weights, held-out calibration (ECE), forests predicting in a fixed order |
| `test_explain.py` | 18 | Exact SHAP adds up to the calibrated output for every model, stored SHAP equals live SHAP by ID, rows from another model are recomputed |
| `test_counterfactual.py` | 15 | Controllable features (no stress or device), flip logic, bounds, delta consistency, step limits |
| `test_counterfactual_properties.py` | 8 | Hypothesis-generated students: edits stay in bounds, move each feature the allowed way and touch only controllable ones; P(mastery) never falls and steps are capped; the reported status agrees with the threshold and the edits reproduce the new probability |
| `test_inference.py` | 15 | Vectorized metrics equal scikit-learn on generated inputs with heavy ties; DeLong equals its O(m·n) definition; bootstrap intervals are reproducible, bracket the estimate and narrow with more students; exact McNemar; Holm on a worked example |
| `test_policy.py` | 15 | The cost threshold is the cheapest possible (brute force on generated cohorts); capacity and recall thresholds hit their targets; implied cost ratio; net benefit by its definition; each policy inside the calibrated model |
| `test_artifacts.py` | 15 | The written run: split, models and manifests, calibration, stored SHAP equal to live SHAP, LIME rows, fairness report, intervals, policies and pairwise tests, portable metrics files |
| `test_fairness.py` | 11 | Binning, group metric keys, DI ratio range, SES auto-bin, known-gap detection |
| `test_data_loader.py` | 11 | Stable IDs, split round-trip, stratification, students matched by ID when rows are shuffled, changed-data warning, unknown IDs, legacy CSVs |
| `test_data_gen.py` | 10 | Shape, ranges, target balance, SES gap, first-gen gap, reproducibility |
| `test_evaluate.py` | 12 | Metric keys/ranges incl. at-risk metrics, perfect model, CV structure, matched McNemar, DeLong + McNemar comparison, calibration |
| `test_dashboard.py` | 4 | Headless render of every page for each model and several students, with SHAP shown from the stored rows |

The API, dashboard and artifact tests first run the whole pipeline on a 600-student
dataset in a temporary folder. `make verify` runs `test_artifacts.py` against your own run
instead, with the quality bars switched on. After an intended wording change,
`pytest tests/test_translator_golden.py --update-golden` rewrites the golden files; review
the diff before committing.

---

## Continuous Integration

| Workflow | When | What it does |
|----------|------|--------------|
| [`ci.yml`](.github/workflows/ci.yml) | Every push and pull request | Ruff and mypy; the tests with the 85% coverage gate on Ubuntu and macOS with Python 3.11 and 3.12; the four notebooks against a small run; a Docker build |
| [`nightly.yml`](.github/workflows/nightly.yml) | Every night, or by hand | The full pipeline twice from scratch, compared byte for byte; the artifact checks with quality bars; the run report as the job summary and the metrics and manifests as artifacts |

Both install from `uv.lock` and fail if it is out of date with `pyproject.toml`.
`make install` also sets up the pre-commit hooks (ruff, formatting, notebook output
stripping, mypy), so most problems are caught before a commit.

---

## Technology Stack

| Layer | Library |
|-------|---------|
| ML models | scikit-learn, XGBoost ≥ 2.0, LightGBM ≥ 4.0 |
| XAI | SHAP ≥ 0.51, LIME ≥ 0.2 |
| Dashboard | Streamlit (multipage), Plotly |
| API | FastAPI, Pydantic v2, uvicorn |
| Configuration | pydantic-settings (defaults, `.env`, environment, CLI) |
| Data | pandas ≥ 2.2, numpy ≥ 2.1, pyarrow (Parquet stores) |
| Statistics | NumPy and SciPy (Platt scaling, bootstrap, DeLong, exact McNemar, Holm) |
| Testing | pytest, Hypothesis, pytest-cov, nbmake, httpx |
| Tooling | uv (locked installs), ruff, mypy, pre-commit, nbstripout, Make |
| Delivery | Docker, Docker Compose, GitHub Actions |

---

## Future Work

See [ROADMAP.md](ROADMAP.md) for the phased plan: real LMS data and temporal features,
uncertainty and robustness, fairness mitigation, user studies of the explanations,
deployment and governance.
