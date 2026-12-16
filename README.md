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
6. **Statistical rigour** — 5-fold cross-validation (threshold chosen inside each fold),
   McNemar's test for pairwise model comparison, and reliability diagrams.

The roadmap for the next phases is in [ROADMAP.md](ROADMAP.md).

---

## Requirements

- **Python ≥ 3.10**
- **macOS only:** XGBoost and LightGBM need the OpenMP runtime:

  ```bash
  brew install libomp
  ```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (train + calibrate + evaluate + explain)

```bash
python scripts/run_all.py
```

This will:
- Generate `data/student_data.csv` if it doesn't exist
- Split the students once (stratified, seed 42) and save the split to `outputs/splits.json`
- Train, calibrate and choose a decision threshold for all 4 models (`outputs/models/`)
- Evaluate on the test set, run 5-fold CV and pairwise McNemar tests
- Store SHAP values for **every** test student, keyed by `student_id`
  (`outputs/explanations/{model}_shap_values.parquet`), plus a summary plot
- Store LIME weights for the first 100 test students (`{model}_lime_values.parquet`)
- Save `outputs/metrics/metrics.json`

**Options:**
```bash
python scripts/run_all.py --skip-lime          # Skip LIME (much faster)
python scripts/run_all.py --skip-cv            # Skip cross-validation
python scripts/run_all.py --models logreg,rf   # Train specific models only
python scripts/run_all.py --regen-data         # Re-generate student_data.csv first
python scripts/run_all.py --target-recall 0.85 # Flag more at-risk students
python scripts/run_all.py --lime-n 300         # LIME for more test students
```

The dashboard, the API, the notebooks and the helper scripts all read the same
`outputs/splits.json`, so a student is the same student everywhere.

### 3. Launch the dashboard

```bash
streamlit run dashboard.py
```

### 4. Launch the API

```bash
uvicorn app:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

### 5. Run the tests

```bash
python -m pytest tests/ -v
```

To check the artifacts written by `run_all.py` (split, models, thresholds, stored SHAP
equal to live SHAP, metrics):

```bash
python scripts/test_project.py
```

### 6. Explain one student from the command line

```bash
python scripts/explain_student.py --list
```

```bash
python scripts/explain_student.py --student-id S00042 --model xgb
```

### 7. Run the research notebooks

Open any notebook in `notebooks/` with Jupyter or VS Code and run the cells top to bottom
after `run_all.py`. Figures are saved to `outputs/figures/`.

`XAI_ED_DATA_DIR` and `XAI_ED_OUTPUTS_DIR` point the dashboard, API, notebooks and scripts
at a different data or outputs folder.

---

## How It Works

### Student IDs and the split

Every student has a stable `student_id` (`S00000`–`S02999`). The train/test split is made
once by `run_all.py` and saved to `outputs/splits.json` with the dataset's SHA-256. Every
stored artifact is keyed by `student_id`, never by row position. If the dataset changes
after the split was written, loading it warns you to re-run the pipeline.

### Calibration and the decision threshold

The label is `mastery` (1 = on track, 0 = at risk). Each model is a `CalibratedModel`:

1. A base pipeline trained **without** class weights, so its scores are not pushed away
   from the real base rate.
2. Platt scaling fitted on 5-fold out-of-fold scores of the base model:
   calibrated log-odds of mastery = `a · base_score + b`.
3. A decision threshold chosen on the same out-of-fold predictions so that 80% of truly
   at-risk training students are flagged. Imbalance is handled here, not with
   `class_weight`.

A student is **flagged for support** when calibrated P(mastery) is below the model's
threshold. The test set is never used to choose anything.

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

---

## Project Structure

```
XAI-ED/
├── src/
│   ├── config.py           Paths (env-overridable), feature lists, constants
│   ├── data_gen.py         Synthetic dataset generator (stable IDs, equity gaps)
│   ├── data_loader.py      CSV loading, student IDs, the stored train/test split
│   ├── train_model.py      4 base pipelines + CalibratedModel (Platt + threshold)
│   ├── decision.py         One decision rule: threshold, P(mastery), flag
│   ├── evaluate.py         At-risk metrics, ECE, CV, McNemar, calibration curves
│   ├── explain.py          Exact SHAP (Tree/Linear), per-student Parquet store
│   ├── lime_explain.py     LIME explanations and their Parquet store
│   ├── counterfactual.py   Greedy hill-climbing over 6 controllable behaviours
│   ├── translator.py       Student view + instructor view text, risk tiers
│   ├── fairness.py         Group-level fairness metrics + SES auto-binning
│   └── pipeline.py         The full training/evaluation/explanation pipeline
├── scripts/
│   ├── run_all.py          CLI for src/pipeline.py
│   ├── test_project.py     End-to-end check of the written artifacts
│   └── explain_student.py  Full report for one student, by ID
├── notebooks/              01 data · 02 models · 03 XAI · 04 case studies
├── tests/                  pytest suite (see below)
├── data/
│   └── student_data.csv    3,000 synthetic students with IDs and demographics
├── outputs/                Generated by run_all.py (gitignored)
│   ├── splits.json         Train/test student IDs, seed, dataset SHA-256
│   ├── models/             {model}.joblib (calibrated model + threshold)
│   ├── metrics/            metrics.json (test metrics, CV, calibration, McNemar)
│   ├── explanations/       SHAP/LIME Parquet stores and summary PNGs
│   └── figures/            Figures saved by the notebooks
├── docs/images/            Dashboard screenshots
├── dashboard.py            Streamlit dashboard (9 tabs)
├── app.py                  FastAPI REST API
├── ROADMAP.md              Phased plan
└── requirements.txt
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
| 5-fold CV (mean ± std) | Threshold chosen inside each training fold |
| McNemar's test | Pairwise significance of error patterns (χ², continuity-corrected) |
| Calibration curves | Reliability diagrams |

### Results

Test set: 600 students, 23.5% at risk. Thresholds were chosen on training data only.
From `python scripts/run_all.py` (seed 42):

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
rate (0.765), and calibration error is about 0.03. Logistic Regression is as good as the
tree ensembles here; McNemar tests find no significant difference between Logistic
Regression, Random Forest and XGBoost, while LightGBM makes significantly more errors at
its threshold than each of them (p < 0.05), largely because it flags more students.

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

### Dashboard (9 tabs)

| Tab | Contents |
|-----|----------|
| Home | Project abstract, architecture, quick metrics |
| Student Overview | Student picked by ID, "flagged for support" badge, calibrated probability, student-friendly explanation |
| SHAP Explanations | Global SHAP and LIME, full 10-feature local SHAP, LIME for the selected student, agreement |
| Counterfactual | Smallest set of behaviour changes that reaches the threshold |
| What-If Simulator | 10 sliders with live prediction |
| Model Comparison | At-risk metrics, ECE, thresholds, CV, McNemar, ROC and calibration curves |
| Fairness Analysis | Gender / first-gen / SES group metrics with pass/fail indicators |
| Research Metrics | CV stability, SHAP–LIME agreement (joined on `student_id`), counterfactual flip rates by tier |
| Instructor Report | Technical report with structural factors, downloadable JSON with the full SHAP vector |

The screenshots in `docs/images/` were taken before the Phase 0 changes and will be
replaced.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check, model list, endpoint index |
| GET | `/models/metrics` | All model metrics on the test set |
| POST | `/predict` | Calibrated P(mastery), threshold, flag and risk tier |
| POST | `/explain/shap` | Exact SHAP explanation, computed live |
| POST | `/explain/counterfactual` | Minimal edits to reach the threshold |
| POST | `/explain/lime` | LIME local explanation |
| POST | `/fairness` | Group-level fairness analysis |
| POST | `/models/compare` | McNemar test between two models |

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

### Example: Compare Models (McNemar)

```bash
curl -X POST http://127.0.0.1:8000/models/compare \
  -H "Content-Type: application/json" \
  -d '{"model_a": "rf", "model_b": "logreg"}'
```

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
| `02_model_comparison.ipynb` | Calibrated models, at-risk metrics, 5-fold CV, ROC + at-risk precision–recall + calibration curves, McNemar, learning curves |
| `03_xai_deep_dive.ipynb` | SHAP global/local (with additivity check), SHAP–LIME agreement by `student_id`, counterfactual flip rates by tier, fairness on all 3 axes |
| `04_case_studies.ipynb` | Four students chosen by rule (strong, near the threshold, elevated risk, high risk): profiles, SHAP, counterfactuals, student and instructor text, radar chart |

---

## Test Suite

184 tests across 10 modules (about 20 seconds). XGBoost and LightGBM cases are left out
automatically when those libraries cannot load.

| File | Coverage |
|------|----------|
| `test_data_gen.py` | Shape, ranges, target balance, SES gap, first-gen gap, reproducibility |
| `test_data_loader.py` | Stable IDs, split round-trip, stratification, students matched by ID when rows are shuffled, changed-data warning, unknown IDs, legacy CSVs |
| `test_calibration.py` | Platt fit, threshold meets the at-risk recall target, mean P(mastery) = base rate, no class weights, held-out calibration (ECE) |
| `test_explain.py` | Exact SHAP adds up to the calibrated output for every model, stored SHAP equals live SHAP by ID, rows from another model are recomputed |
| `test_translator.py` | Student text never mentions stress/device, numbers or blaming words; instructor report routes structural factors; tiers agree with the flag |
| `test_evaluate.py` | Metric keys/ranges incl. at-risk metrics, perfect model, CV structure, McNemar, calibration |
| `test_fairness.py` | Binning, group metric keys, DI ratio range, SES auto-bin, known-gap detection |
| `test_counterfactual.py` | Controllable features (no stress or device), flip logic, bounds, delta consistency, step limits |
| `test_api.py` | Every documented endpoint returns 2xx; prediction fields agree; SHAP adds up to the returned probability; 404/422 handling |
| `test_dashboard.py` | Headless render of every tab for each model and several students, with SHAP shown from the stored rows |

The API and dashboard tests run the full pipeline on a 600-student dataset in a temporary
folder first.

---

## Technology Stack

| Layer | Library |
|-------|---------|
| ML models | scikit-learn, XGBoost ≥ 2.0, LightGBM ≥ 4.0 |
| XAI | SHAP ≥ 0.51, LIME ≥ 0.2 |
| Dashboard | Streamlit ≥ 1.35, Plotly ≥ 5.22 |
| API | FastAPI ≥ 0.111, Pydantic v2, uvicorn |
| Data | pandas ≥ 2.2, numpy ≥ 2.1, pyarrow ≥ 15 (Parquet stores) |
| Statistics | scipy ≥ 1.13 (Platt scaling, McNemar) |
| Testing | pytest ≥ 9.0, httpx (API tests) |

---

## Future Work

See [ROADMAP.md](ROADMAP.md) for the phased plan: real LMS data and temporal features,
uncertainty and robustness, fairness mitigation, user studies of the explanations,
deployment and governance.
