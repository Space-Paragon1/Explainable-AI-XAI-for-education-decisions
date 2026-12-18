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
2. **Exact, consistent explanations** — SHAP uses TreeExplainer (RF, XGBoost, LightGBM),
   LinearExplainer (Logistic Regression) and a closed form for the additive glass boxes,
   all in one output space: calibrated log-odds of mastery. For every student, `base_value + sum(SHAP)` equals the model's output.
   Explanations for every test student are stored by `student_id`, and every stored
   explanation is checked against a live one before it is shown.
3. **Calibrated probabilities and an explicit decision rule** — Each model is calibrated
   (Platt scaling on out-of-fold scores) and given a decision threshold chosen on training
   data to catch 80% of at-risk students. Models report at-risk recall, precision and
   PR-AUC, and expected calibration error.
4. **A simulator with ground truth** — Students are drawn from a structural causal model:
   SES and first-generation status shape study time, stress, attendance, preparation and
   device access, and mastery depends nonlinearly on the resulting behaviour (diminishing
   returns, a prerequisite threshold, an interaction, an inverted U for stress). Because
   the outcome model is known, every student has a true P(mastery) and every feature a
   true effect, so models are scored against the best possible prediction and, in Phase 3,
   explanations against the real effects. Scenarios add a distribution shift (a poorer
   cohort) and a policy intervention (lending devices).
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
8. **Glass boxes against black boxes** — an Explainable Boosting Machine, a sparse GAM and a
   points scorecard someone can add up on paper are trained, calibrated and audited exactly
   like the black boxes. The best glass box and the best black box, each chosen on training
   data, are tested head to head (Rudin, 2019: if a readable model does as well, use it).
9. **Knowing when not to decide** — conformal prediction sets with a coverage guarantee for
   each outcome separately. A student whose set holds both outcomes is one the model cannot
   decide at the chosen confidence: the API, the dashboard and the instructor report send
   them to an advisor instead of acting on the flag.
10. **A stated prediction time** — the features are built from weekly records, and a model
   at week *k* sees only weeks 1 to *k*. Every model is refitted at each week of the window
   and tested against itself at week 6, so the report says how early each one can be
   trusted and what waiting costs.
11. **Records missing not at random** — the enrolment survey, the placement check and weekly
   quizzes go missing more often for the students they would show to be struggling. Every
   model fills a gap with the training median plus a "was missing" flag, explanations say
   "not recorded" instead of inventing a value, and a dedicated stage measures what each way
   of handling gaps costs against the simulator's true probabilities.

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
| Data | `make data` | `data/student_data.csv` at the prediction week, and the weekly records it is built from (`data/student_weekly.csv`), left as is if they already match the settings |
| Train | `make train` | `outputs/splits.json`, `outputs/models/{model}.joblib` and `{model}.manifest.json` |
| Explain | `make explain` | SHAP for every test student and LIME for 100, keyed by `student_id`, in `outputs/explanations/` |
| Evaluate | `make evaluate` | `outputs/metrics/metrics.json`: test metrics with 95% intervals, decision policies and curves, 5-fold CV, calibration, DeLong and McNemar tests |
| Timeline | `make timeline` | `outputs/metrics/timeline.json`: every model refitted at weeks 1–6 and tested against week 6 |
| Missing data | `make missing` | `outputs/metrics/missing.json`: every model trained four ways on records with gaps (no gaps, filled and flagged, filled only, complete records only) and tested on the same students |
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
uv run xai-ed timeline                     # how early can we predict?
uv run xai-ed run --week 3 --regen-data    # predict at the end of week 3
uv run xai-ed missing                      # what do missing records cost?
uv run xai-ed run --missing mnar --regen-data   # train on records with gaps
uv run xai-ed data --n 5000 --seed 7 --regen
uv run xai-ed config                       # the effective settings, as JSON
```

Every command takes `--data-dir`, `--outputs-dir`, `--models`, `--log-level` and
`--log-format json`. `python scripts/run_all.py` is the same as `xai-ed run`. Options that
change the data (`--n`, `--scenario`, `--week`, `--missing`) need `--regen-data` when a
dataset already exists: without it the run keeps that dataset and logs a
`data_differs_from_settings` warning. `make` regenerates the data itself when they change.

### 4. Configuration

Every setting lives in one place, `xai_ed.settings.Settings`: dataset size and seeds, the
split, the prediction week, missing records, the models and their hyperparameters, the decision policy and
its costs, bootstrap intervals, cross-validation, LIME sample sizes, fairness tolerances and
logging. Highest priority first, a setting comes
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

### When to refer to a human

A probability of 0.75 does not say whether the model can tell this student apart from
students who reached mastery. A conformal prediction set does: at 90% for each outcome
(`XAI_ED_CONFORMAL_ALPHA=0.1`) it holds every outcome the model cannot rule out.

| Set | Meaning | What the system does |
|-----|---------|----------------------|
| {at-risk} | Only at risk is plausible | Act on the flag |
| {on-track} | Only on track is plausible | No action |
| {at-risk, on-track} | The model cannot tell | Refer to an advisor |

The students whose set holds both outcomes form one band of P(mastery), the refer band. The
sets are class-conditional (Vovk et al., 2005): at-risk students, the minority the system
exists for, are covered at 90% on their own rather than on average with everyone else. They
are calibrated on each model's out-of-fold training predictions, which the threshold already
uses, so no training data is set aside. That is a cross-validation variant of split
conformal (Vovk, 2015; Barber et al., 2021) whose guarantee holds only approximately, so the
evaluate stage tests coverage on the test set with confidence intervals. When the flag threshold lies inside the refer band, a set with
one outcome always agrees with the flag; the report checks this for every model.

### Prediction time

A model trained on features summarized over six weeks cannot be used at week 2, because at
week 2 nobody has six weeks of data. The prediction time is therefore a setting
(`XAI_ED_PREDICTION_WEEK`, `--week`, 1 to 6, default 6), and everything downstream uses the
features as recorded by the end of that week:

| Feature | At the end of week *k* |
|---------|------------------------|
| Study time, practice, quiz score, hints, attendance | Mean of weeks 1 to *k* |
| Quiz attempts | Attempts so far |
| Days since last activity | Its value at the end of week *k* |
| Stress, prerequisite mastery, device reliability | Known at enrolment |

The weekly records add up exactly to the six-week features, so week 6 is the default
dataset byte for byte, and no feature at week *k* changes when a later week does (a test
scrambles the later weeks to check). The outcome and the true P(mastery) stay the
end-of-course ones: before week 6 the true probability knows more than any model can, so
it is a ceiling, not a target.

The timeline stage refits every model at every week, on the same students and with the
same decision policy, and tests each week against the same model at week 6 with DeLong's
test, Holm-adjusted across the earlier weeks. "No significant loss from week *k*" is the
first week from which no week is significantly worse. With 600 test students that is not
the same as no loss, so the report also gives the week 1 interval. The stage takes about
1.5 minutes for all seven models; `XAI_ED_TIMELINE_MODELS` limits it to some and
`--skip-timeline` (or `XAI_ED_RUN_TIMELINE=false`) skips it.

### Missing records

Real records have gaps, and the gaps are not random. `src/xai_ed/missingness.py` removes
three records from the simulated students, each more often when its own value would be
worse, so the observed data cannot recover them (missing not at random):

| Record | Features | More likely missing when |
|--------|----------|--------------------------|
| Enrolment survey | `stress_index`, `device_reliability` | stress is high; SES is low |
| Placement check | `prereq_mastery` | prerequisite mastery is low; first generation |
| A week's graded quiz | that week's quiz score | that week's score would be low; study time is low |

Activity logs and attendance are recorded automatically and never go missing. A skipped
quiz drops one week, so `avg_quiz_score` becomes the mean of the quizzes taken, which
flatters a student who skips their bad weeks; it is missing only when no quiz was taken by
the prediction week. The draws use a random stream of their own, so the complete records
stay available to measure what the gaps cost.

`XAI_ED_MISSING_DATA=mnar` (`--missing mnar`) trains on the records with gaps; the default,
`none`, keeps them complete and the published dataset unchanged. Either way every model
starts by filling a gap with the training median and adding a 0/1 "was missing" column for
each feature that had gaps in training, because when gaps are not random the gap itself is
information. On complete data no column is added and the model is unchanged, bit for bit.
The flag's SHAP value is added to its feature's, so an explanation still has one value per
feature (for a student with no placement check, `prereq_mastery` carries the effect of the
missing check) and still adds up to the model's output. Counterfactuals leave a missing
value alone, LIME explains students with complete records only, and the texts say "not
recorded": the student is asked to take the quiz or the placement check, and the instructor
to ask about a missing survey in person.

The missing-data stage (`make missing`) trains each model four ways on the same split and
tests them on the same students: with no gaps (a reference no institution has), filled and
flagged (the default), filled only, and trained on the students with complete records only.
`XAI_ED_MISSING_MODELS` limits it to some models and `--skip-missing` (or
`XAI_ED_RUN_MISSING=false`) skips it.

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
│   ├── pipeline.py          Stages: data → train → explain → evaluate → timeline → missing → fairness → report
│   ├── service.py           XaiService: verified models, data and explanations for the apps
│   ├── manifest.py          Model manifests and SHA-256 verification
│   ├── logs.py              Structured logging (text or JSON lines)
│   ├── data_gen.py          Synthetic dataset generator (stable IDs, equity gaps)
│   ├── weekly.py            Weekly records and the features known at the end of week k
│   ├── timeline.py          How early can we predict? Models refitted at every week
│   ├── missingness.py       Records missing not at random, with the mechanism known
│   ├── missing_data.py      What do missing records cost? Each model trained four ways
│   ├── data_loader.py       CSV loading, student IDs, the stored train/test split
│   ├── train_model.py       7 base pipelines + CalibratedModel (Platt + threshold)
│   ├── glassbox.py          Sparse GAM, points scorecard, exact SHAP for additive models
│   ├── decision.py          One decision rule: threshold, P(mastery), flag
│   ├── conformal.py         Class-conditional prediction sets, the refer-to-a-human band
│   ├── evaluate.py          Metrics (vectorized), Brier decomposition, CV, model comparison
│   ├── inference.py         Bootstrap intervals, DeLong, matched McNemar, Holm
│   ├── policy.py            Decision policies, cost, capacity metrics, decision curves
│   ├── explain.py           Exact SHAP (Tree/Linear/additive), per-student Parquet store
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
│   ├── metrics/             metrics.json (test with CIs, policies, CV, tests), timeline.json, missing.json, fairness.json
│   ├── explanations/        SHAP/LIME Parquet stores, index.json, summary and shape PNGs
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

| Model | Kind | Type | SHAP explainer | Base score explained |
|-------|------|------|----------------|----------------------|
| Logistic Regression | Glass box | Linear | LinearExplainer | log-odds |
| Explainable Boosting (EBM) | Glass box | Boosted shape functions + 3 pairwise terms (InterpretML) | Closed form | log-odds |
| Sparse GAM | Glass box | Cubic-spline shape functions, group lasso + smoothness penalty | Closed form | log-odds |
| Points Scorecard | Glass box | Whole-number risk points on binned features, at most 6 features | Closed form | log-odds |
| Random Forest | Black box | Ensemble (300 trees) | TreeExplainer | probability |
| XGBoost | Black box | Gradient boosting | TreeExplainer | log-odds |
| LightGBM | Black box | Gradient boosting | TreeExplainer | log-odds |

No model uses class weights; imbalance is handled by the decision threshold. All SHAP values
are reported in calibrated log-odds of mastery (the base score's SHAP values scaled by the
Platt slope), so they are comparable across models.

The glass boxes are additive in the log-odds: an intercept plus terms of one or two
features. For such a model the interventional SHAP value has a closed form (a one-feature
term contributes its value minus its background mean; a pairwise term is split by the
two-player Shapley value), so `src/xai_ed/glassbox.py` computes it exactly; the tests check
it against brute-force Shapley values over all 1,024 feature coalitions. The sparse GAM
chooses its penalty by 5-fold cross-validation with the one-standard-error rule. The
scorecard cuts each feature at round numbers, keeps the features a group lasso selects, and
scales and rounds the coefficients to 0–5 points; its total maps to P(mastery) through the
same Platt calibration as every other model.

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
| Holm correction | Across all model pairs (21 for seven models), separately for each test |
| Glass box vs black box | The best of each kind, chosen on out-of-fold training ROC-AUC, compared once by DeLong's test |
| Conformal sets | Coverage for each outcome, the share referred to a human, and accuracy when the set is one outcome, with 95% intervals; the share referred at 95, 90, 85, 80 and 70% |
| Calibration curves | Reliability diagrams |
| Missing records | Each model with no gaps, gaps filled and flagged, filled only, and trained on complete records only: ROC-AUC, and for the students with a gap at-risk recall, flag rate and bias against the true P(mastery), with intervals; DeLong against the default, Holm-adjusted |

### Results

Test set: 600 students, 22.5% at risk. Thresholds were chosen on training data only.
From `make all` (seed 42) on macOS; on Linux the Random Forest and XGBoost figures differ
slightly (see [Provenance and reproducibility](#provenance-and-reproducibility)):

| Model | Threshold | At-risk recall | At-risk precision | At-risk PR-AUC | Flag rate | ROC-AUC | ECE | Mean P(mastery) | CV at-risk recall | CV ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.813 | 0.756 | 0.378 | 0.576 | 0.450 | 0.785 | 0.025 | 0.774 | 0.797 ± 0.052 | 0.821 ± 0.023 |
| Random Forest | 0.863 | 0.741 | 0.377 | 0.559 | 0.442 | 0.781 | 0.031 | 0.782 | 0.804 ± 0.062 | 0.810 ± 0.028 |
| XGBoost | 0.854 | 0.807 | 0.343 | 0.565 | 0.530 | 0.785 | 0.030 | 0.774 | 0.808 ± 0.045 | 0.794 ± 0.026 |
| LightGBM | 0.848 | 0.837 | 0.352 | 0.574 | 0.535 | 0.792 | 0.031 | 0.775 | 0.821 ± 0.047 | 0.790 ± 0.031 |
| Explainable Boosting | 0.821 | 0.719 | 0.394 | 0.586 | 0.410 | 0.786 | 0.025 | 0.779 | 0.813 ± 0.043 | 0.821 ± 0.029 |
| Sparse GAM | 0.835 | 0.770 | 0.378 | 0.570 | 0.458 | 0.780 | 0.034 | 0.776 | 0.808 ± 0.055 | 0.818 ± 0.021 |
| Points Scorecard | 0.848 | 0.778 | 0.333 | 0.468 | 0.525 | 0.749 | 0.051 | 0.774 | 0.798 ± 0.062 | 0.798 ± 0.018 |
| *True P(mastery)* | 0.832 | 0.763 | 0.402 | | 0.427 | 0.798 | 0.026 | | | |

Reading the table: the models catch 72–84% of at-risk test students, and about 1 in 3
flagged students is truly at risk, so 41–54% of students are flagged. That is the cost of
an 80% recall target on a dataset where about 1 in 4 students is at risk;
`--target-recall` moves the trade-off. Mean predicted P(mastery) matches the real rate
(0.775), and calibration error is about 0.03 (0.05 for the scorecard). The last row is the simulator's own true
probability for each student, evaluated the same way: the best any model could do.

**How sure are these numbers?** With 600 test students the 95% intervals are wide: ROC-AUC
0.785 [0.739, 0.828] for Logistic Regression and at-risk recall 0.756 [0.683, 0.827]. Six
of the seven models cannot be told apart: DeLong's test finds no ROC-AUC difference between
any two of them (the largest is 0.012, LightGBM vs the sparse GAM), and with every model
flagging the same 22.5% of students, McNemar's test finds no difference in who is flagged
(every Holm p = 1). The exception is the points scorecard, whose ROC-AUC is 0.031–0.037
below the EBM, the sparse GAM and Logistic Regression (Holm p ≤ 0.047): the price of whole
points and four bins per feature. Bootstrap intervals for ECE sit mostly above the estimate,
because binned ECE is biased upward on resamples that repeat students; read them as a
rough range.

**Why can't they be told apart?** Because they are all close to the ceiling. The true
probabilities themselves reach only ROC-AUC 0.798 [0.752, 0.841] on these students: the
outcome depends on things no feature records, and 3% of labels are noise. Every model is
within 0.018 of that ceiling except the scorecard (0.049 below). The nonlinear effects do
show up in the probabilities: the EBM is on average 0.035 from each student's true
P(mastery), Logistic Regression, Random Forest and the sparse GAM 0.052–0.056, and XGBoost
and LightGBM 0.074–0.075. With 2,400 training students, the boosted trees' extra flexibility
costs more in variance than it gains in fit, while the EBM's one-feature-at-a-time shape
functions match how the simulator works.

**Glass box or black box?** Chosen on out-of-fold training ROC-AUC, the best glass box is
the EBM (0.820) and the best black box the Random Forest (0.809). On the test set the EBM is
ahead by 0.006 [−0.013, 0.024], DeLong p = 0.56: on this data a model that can be read in
full gives up no measurable accuracy, and its probabilities are the closest to the truth.
The sparse GAM keeps 8 of 10 features and gives device reliability and quiz attempts flat
shape functions, which is right for device reliability (its effect runs only through
behaviour). The scorecard needs 5 features and 9 point values and flags a student at 4
points or more; it is the only model a teacher could apply with a pencil, and it costs
about 0.04 ROC-AUC.

**What does a threshold mean?** The 80% recall target implies that one missed at-risk student
is worth 4 to 6 unneeded outreaches (implied cost ratio 4.4–6.3). Stating a ratio of 5
instead (`--policy cost`) gives thresholds of 0.78–0.85 and flags 33–47% of students. If
advisors can reach only the highest-risk 10% of students (60 of 600), two in three or more
of them are at risk (precision 0.67–0.73; the scorecard 0.58), but they are only 30–33% of
all at-risk students.
**When can the model decide?** At 90% for each outcome, the sets cover 90–94% of at-risk
and 88–91% of on-track test students, as promised within sampling error. The price is that
45–57% of students land in the refer band (P(mastery) between about 0.62 and 0.91): with
these ten features the models cannot tell half the cohort apart at that confidence. The
glass boxes refer the fewest (the GAM and the scorecard 45%, logistic regression 47%) and
LightGBM the most (57%). Asking for 80% instead refers 11–24%; below about 75% the band
closes and students between the two cut-offs get empty sets, so referrals rise again.
Coverage is not accuracy:
every student the sets miss is one with a single-outcome set, so those sets are right
79–81% of the time, not 90%. Every model's flag threshold lies inside its band, so the sets
never contradict the flag.

**How early can we predict?** Test ROC-AUC with each model refitted at the end of each week
(* significantly below the same model at week 6, Holm-adjusted):

| Model | Week 1 | Week 2 | Week 3 | Week 4 | Week 5 | Week 6 | Week 1 − week 6 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.758 | 0.765 | 0.766 | 0.773 | 0.779 | 0.785 | −0.026 [−0.047, −0.005] |
| Random Forest | 0.740* | 0.750 | 0.764 | 0.769 | 0.777 | 0.781 | −0.041 [−0.070, −0.011] |
| XGBoost | 0.745 | 0.751 | 0.765 | 0.764 | 0.779 | 0.785 | −0.040 [−0.074, −0.006] |
| LightGBM | 0.745* | 0.745* | 0.762 | 0.759 | 0.768 | 0.792 | −0.047 [−0.081, −0.013] |
| Explainable Boosting | 0.763 | 0.768 | 0.775 | 0.779 | 0.785 | 0.786 | −0.023 [−0.046, +0.000] |
| Sparse GAM | 0.765 | 0.772 | 0.774 | 0.776 | 0.779 | 0.780 | −0.015 [−0.036, +0.006] |
| Points Scorecard | 0.749 | 0.750 | 0.755 | 0.751 | 0.752 | 0.749 | +0.000 [−0.026, +0.026] |

After one week every model is within 0.05 of its week-6 self, because what a student brings
to the course (prerequisite mastery, stress, device) is known on day one and carries most of
the signal. The glass boxes lose least; the boosted trees, which lean on finer detail in the
behaviour, lose most, and only LightGBM (weeks 1–2) and the Random Forest (week 1) are
significantly worse after the Holm correction. Unadjusted, though, the week 1 interval
excludes zero for four of the seven models: waiting does help, by about 0.02 to 0.05.
At-risk recall stays near its target at every week because each week has its own
threshold; the price of predicting early is paid in flags (logistic regression flags 49% of
students at week 1 against 45% at week 6).

**What do missing records cost?** When the survey, the placement check and quizzes go
missing not at random, 27% of students have a gap at week 6: 34% of the lowest SES third
against 20% of the highest, 36% of first-generation students against 22% of the others. A
third of the students with a gap are at risk, against 18% of the others. Skipped quizzes
also flatter the quiz average: by 0.6 points across all students and 1.1 across at-risk
students. Each
model trained four ways and tested on the same 600 students, 181 of them with a gap (* ROC-AUC
significantly different from "fill + flag", DeLong, Holm-adjusted per model). Bias is the mean
predicted minus the mean true P(mastery) of the students with a gap: positive means the model
thinks they are doing better than they are.

| Model | ROC-AUC: no gaps | fill + flag | fill only | complete records only | Bias (gap): fill + flag | fill only | complete only | At-risk recall (gap): fill + flag | complete only |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.785 | 0.780 | 0.768 | 0.757* | +0.010 | +0.066 | +0.112 | 0.93 | 0.82 |
| Random Forest | 0.781 | 0.778 | 0.770 | 0.727* | +0.038 | +0.075 | +0.162 | 0.84 | 0.67 |
| XGBoost | 0.785 | 0.777 | 0.781 | 0.746 | +0.032 | +0.043 | +0.149 | 0.92 | 0.82 |
| LightGBM | 0.792 | 0.785 | 0.780 | 0.727* | +0.040 | +0.050 | +0.146 | 0.90 | 0.87 |
| Explainable Boosting | 0.786 | 0.774 | 0.773 | 0.755 | +0.026 | +0.046 | +0.145 | 0.85 | 0.74 |
| Sparse GAM | 0.780 | 0.774 | 0.759 | 0.748* | +0.022 | +0.071 | +0.135 | 0.89 | 0.70 |
| Points Scorecard | 0.749* | 0.721 | 0.721 | 0.728 | +0.058 | +0.058 | +0.151 | 0.84 | 0.82 |

The common shortcut, training on the students with complete records (1,774 of 2,400), is the
worst choice. Six of the seven models lose 0.02–0.06 ROC-AUC, four of them significantly,
and it is blind where it matters: it learns from the students who did their records, then
rates the students with a gap 0.11–0.16 too high on average and misses more of them who are
at risk. Filling with the median alone cuts that bias to +0.04–0.08. Adding the "was
missing" flag removes most of the rest: the bias falls to +0.01–0.04, about where it is when nothing is missing (the models
are slightly optimistic for this higher-risk group even then), and the flag lets each model
use the gap itself, so 84–93% of the at-risk students with a gap are flagged. Against no gaps
at all the flags cost 0.003–0.012 ROC-AUC, none of it significant. The exception is the
scorecard: its group lasso kept none of the flags, so it is just "fill only", and it loses
0.028 (Holm p = 0.047). Its few round-numbered bins have no room for a gap. The price of the
flags is paid in outreach: the models flag 62–75% of the students with a gap, against 58–67%
when nothing is missing.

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
run every model fails on SES (disparate impact 0.61–0.73), and six of the seven fail on
first-generation status (all but LightGBM), glass boxes included, because the gaps built into the data (more stress, less study
time and weaker preparation for low-SES and first-generation students) carry through to
the predictions. XGBoost also fails on gender (disparate impact 0.78), although gender
affects nothing in the simulator: with about 200 students per group, a point rule fails by
chance. Intervals for fairness metrics and mitigation are Phase 4 of the
[roadmap](ROADMAP.md).

### Dashboard (9 pages)

Each page is its own module in `ui/pages/` with its own URL. The model and student chosen
in the sidebar stay selected as you move between pages, and every page reads models,
data and stored explanations through the same verified service as the API.

| Page | Contents |
|------|----------|
| Home | Project abstract, architecture, quick metrics |
| Student Overview | Student picked by ID, "flagged for support" badge, calibrated probability, a "refer to an advisor" warning when the model cannot decide, student-friendly explanation, the student's weeks up to the prediction week, which records were not completed |
| SHAP Explanations | Global SHAP and LIME, full 10-feature local SHAP, LIME for the selected student, agreement |
| Counterfactual | Smallest set of behaviour changes that reaches the threshold |
| What-If Simulator | 10 sliders with live prediction; a value that can go unrecorded has a "recorded" box, so you can see what a missing survey or quiz does |
| Model Comparison | At-risk metrics with 95% intervals, DeLong and McNemar tests (Holm-adjusted), the best glass box against the best black box and the points scorecard, each model's refer band and coverage, how early each model can predict (ROC-AUC by week with intervals, against the true ceiling), what missing records cost each model, every policy's operating point, a what-if panel for costs and capacity, ROC, calibration and decision curves |
| Fairness Analysis | Gender / first-gen / SES group metrics with pass/fail indicators |
| Research Metrics | CV stability, Brier decomposition, SHAP–LIME agreement (joined on `student_id`), counterfactual flip rates by tier |
| Instructor Report | Technical report with the week the data was recorded, the conformal set, structural factors and a recommended action (an advisor first when the model cannot decide), downloadable JSON with the full SHAP vector |

The screenshots in `docs/images/` were taken before the Phase 0 changes and will be
replaced.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check, model list, any model that failed to load and why, endpoint index |
| GET | `/models/metrics` | All model metrics on the test set, with the 95% intervals saved by the evaluate stage, and how they change with the prediction week |
| GET | `/models/{name}/manifest` | Provenance of a trained model: hashes, commit, settings, library versions |
| POST | `/predict` | Calibrated P(mastery), threshold, flag, risk tier and conformal set (refer to a human?) |
| POST | `/explain/shap` | Exact SHAP explanation, computed live |
| POST | `/explain/counterfactual` | Minimal edits to reach the threshold |
| POST | `/explain/lime` | LIME local explanation (students with every value recorded) |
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
| `conformal` | `level`, `prediction_set`, `refer_to_human` and the model's `refer_band` |
| `missing_features` | The features sent as `null` (not recorded) |
| `missing_note` | Only when the model never saw one of those features missing in training: it then treats the student as typical there |

`avg_quiz_score`, `stress_index`, `prereq_mastery` and `device_reliability` come from records
that can go uncompleted (the weekly quizzes, the enrolment survey, the placement check), so
they may be `null`. They must still be sent: a field left out is a 422, as is `null` for any
other feature. `/explain/lime` answers 422 for a student with a `null`, because LIME samples
around the student's own values; `/explain/shap` explains the gap itself.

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
returned one McNemar test with each model at its own threshold. Since 3.1.0,
`GET /models/metrics` also returns `glass_boxes` (what each glass box contains, such as the
scorecard's points) and `glass_vs_black` (the head-to-head test). Since 3.2.0, predictions
carry `conformal` and `GET /models/metrics` returns each model's tested `conformal` sets.
Since 3.3.0, `GET /models/metrics` also returns `timeline` (each model's metrics at every
week of the window). Since 3.4.0, the four record-based features may be `null`, predictions
return `missing_features`, and `GET /models/metrics` returns `missing_data` (each model
trained four ways on records with gaps).

---

## Dataset

3,000 synthetic students (`make data`, seed 42): a `student_id`, 10 academic features,
3 demographic features, the `mastery` target, and `true_p_mastery`, each student's true
probability of mastery, kept for evaluation only. The published dataset is complete;
`XAI_ED_MISSING_DATA=mnar make data` (or `xai-ed data --missing mnar --regen`) leaves out
the records students did not complete, as described under [Missing records](#missing-records).

### How the students are generated

`src/xai_ed/simulator.py` is a structural causal model: each variable is drawn from its
causal parents only, in the order of an explicit graph.

```
ses_index, first_gen                 → stress_index, prereq_mastery
ses_index                            → device_reliability
ses_index, stress_index              → study_time_min, attendance_rate
device_reliability, study_time_min,
    prereq_mastery                   → practice_completion_rate
prereq_mastery, first_gen            → hint_usage_rate
practice_completion_rate, first_gen  → quiz_attempts
device_reliability, stress_index     → days_since_last_activity
prereq_mastery, practice, study time,
    hint_usage_rate                  → avg_quiz_score
nine of the ten features             → mastery
```

### Academic features (used in model training)

| Feature | Range | Causes in the simulator |
|---------|-------|-------------------------|
| `study_time_min` | 0–900 min/wk | SES (+), stress (−) |
| `practice_completion_rate` | 0–1 | Device reliability, study time, prerequisite mastery (all +) |
| `avg_quiz_score` | 0–100 | Prerequisite mastery, practice, study time (+); heavy hint use (−) |
| `quiz_attempts` | 0–25 | Practice (+); first-generation (−) |
| `hint_usage_rate` | 0–1 | Prerequisite mastery (−); first-generation (+) |
| `attendance_rate` | 0–1 | SES (+), stress (−) |
| `days_since_last_activity` | 0–30 days | Unreliable device, high stress (+) |
| `stress_index` | 0–1 | Low SES, first-generation (+) |
| `prereq_mastery` | 0–1 | SES (+); first-generation (−) |
| `device_reliability` | 0–1 | Low SES (−) |

`stress_index` and `device_reliability` describe circumstances rather than choices. They
stay in the model and the instructor view but are never suggested to students as changes.

### Demographic features (fairness analysis only, never used in training)

| Feature | Values | Effect in the simulator |
|---------|--------|-------------------------|
| `gender` | 0=female, 1=male, 2=non-binary | None: it causes nothing, so any gender gap is the model's or chance |
| `ses_index` | 0.0–1.0, Beta(2, 2) | Through stress, study time, attendance, preparation and device access |
| `first_gen` | 0/1 (35%) | Through stress, preparation, hint use and quiz attempts |

### Target and ground truth

`mastery`: 1 = on track, 0 = at risk. The log-odds of mastery are a known function of
nine features: diminishing returns on study time and quiz attempts, a steep penalty for
prerequisite mastery below 0.4, practice that pays off more on solid prerequisites,
an accelerating cost of inactivity, an inverted U for stress, and a penalty only for heavy
hint use. Device reliability has **no direct effect**: it matters only through practice
and activity. 3% of labels are flipped, so `true_p_mastery` stays between 0.03 and 0.97.
About 77% of students reach mastery; low-SES students 71% and high-SES 83%,
first-generation 72% and continuing 80%.

Because the outcome model is known, `true_effects` returns each feature's exact SHAP
value for the true log-odds of every student (device reliability's is exactly zero), and
the evaluate stage scores every model against the true probabilities ("Against the
truth" in `outputs/report.md`).

### Scenarios

`--scenario` (or `XAI_ED_SCENARIO`) selects the cohort for `make data` and `xai-ed run`:

| Scenario | What changes |
|----------|--------------|
| `baseline` | The reference cohort (default) |
| `new_cohort` | Distribution shift: poorer students (mean SES 0.40) and 50% first-generation; every mechanism unchanged. Mastery rate 74% |
| `device_loan` | Policy: students in the bottom SES third are lent a reliable device. With the same seed, everyone else is identical to the baseline, so the two datasets give each student's causal effect (+0.03 true P(mastery) on average for low-SES students) |
| `legacy` | The first, linear simulator, unchanged, to reproduce earlier results |

### Weekly records

The features summarize weeks 1–6 of a 12-week course. `data/student_weekly.csv` (one row per
student and week, regenerated by `make data` and not committed) holds the weeks themselves:

- Each student has an engagement trend shared by all their behaviours. Stress makes a fade
  more likely: from week 1 to week 6 the most stressed quarter's weekly study time falls by
  about 60 minutes on average, while the least stressed quarter's rises by about 55.
- Study time, practice, quiz score, hints and attendance vary around the trend from week to
  week, and are then constrained so that the six weeks average exactly to the feature.
- Quiz attempts are split across the weeks following the trend.
- Days since last activity come from the times of the student's activities: gaps between
  them are fairly regular, with a length at which the student's feature is typical, so the
  weekly averages match the end of the window except where they cannot. Nobody can have
  been inactive for more than 7 days at the end of week 1, and a student last active
  *d* > 7 days before the end of week 6 was inactive for exactly *d* − 7 days at the end of
  week 5.

A student's study time at week 1 already correlates 0.88 with its six-week value. Quiz
attempts (0.45 at week 1) and days since last activity say much less early on. The latter
correlates about 0.5 with its week 6 value in weeks 1–4 and only 0.19 at week 5, because a
student active late in week 6 shows, at week 5, the gap before that activity. The legacy
simulator has no weekly records, so its prediction week stays 6. The weekly draws use a
random stream of their own: adding them changed no student in `data/student_data.csv`.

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
| `01_data_exploration.ipynb` | Feature distributions by class, correlation heatmap, equity gaps, feature–mastery correlations, the true outcome model, scenarios, weekly records by outcome and how much each week reveals, who has missing records and how skipped quizzes flatter the quiz average |
| `02_model_comparison.ipynb` | Calibrated models, at-risk metrics with bootstrap intervals, 5-fold CV, ROC + at-risk precision–recall + calibration curves, DeLong and matched McNemar tests with Holm correction, decision policies, capacity metrics and decision curves, the truth comparison, glass box against black box, conformal sets and referrals by confidence level, how early each model can predict, what missing records cost, learning curves |
| `03_xai_deep_dive.ipynb` | SHAP global/local (with additivity check), SHAP–LIME agreement by `student_id`, counterfactual flip rates by tier, fairness on all 3 axes |
| `04_case_studies.ipynb` | Four students chosen by rule (strong, near the threshold, elevated risk, high risk): profiles, SHAP, counterfactuals, student and instructor text, radar chart |

Rendered copies with every output are in [`docs/notebooks/`](docs/notebooks/). The
sources in `notebooks/` are committed without outputs (a pre-commit hook strips them), so
diffs show code changes only.

---

## Test Suite

462 tests across 21 modules, about three minutes with coverage (94%). CI fails below 85%.
XGBoost, LightGBM and EBM cases are left out automatically when those libraries cannot load.

| File | Tests | Coverage |
|------|------:|----------|
| `test_translator.py` | 67 | Student text never mentions stress/device, numbers or blaming words; instructor report routes structural factors; tiers agree with the flag |
| `test_translator_golden.py` | 6 | Student and instructor texts for three risk profiles match the files in `tests/golden/` word for word |
| `test_foundation.py` | 30 | Settings from the environment, hyperparameters reaching the classifier, logging, manifests and tamper detection, the service layer, byte-identical metrics, each pipeline stage, a warning when a kept dataset is not what the settings generate, the CLI |
| `test_api.py` | 31 | Every documented endpoint returns 2xx; prediction fields agree; SHAP adds up to the returned probability; saved intervals bracket live metrics; the truth comparison, the glass boxes, the conformal sets, the timeline and the missing-data comparison are served; each prediction's set agrees with the refer band; model comparison matches `metrics.json`; `null` accepted for record-based features and reported, a gap explained by SHAP and left alone by counterfactuals, LIME's 422 for a gap; 404/422 handling |
| `test_calibration.py` | 18 | Platt fit, threshold meets the at-risk recall target, mean P(mastery) = base rate, no class weights, held-out calibration (ECE), forests predicting in a fixed order |
| `test_explain.py` | 30 | Each model gets its exact explainer; SHAP adds up to the calibrated output for every model, stored SHAP equals live SHAP by ID, rows from another model are recomputed |
| `test_counterfactual.py` | 15 | Controllable features (no stress or device), flip logic, bounds, delta consistency, step limits |
| `test_counterfactual_properties.py` | 8 | Hypothesis-generated students: edits stay in bounds, move each feature the allowed way and touch only controllable ones; P(mastery) never falls and steps are capped; the reported status agrees with the threshold and the edits reproduce the new probability |
| `test_inference.py` | 15 | Vectorized metrics equal scikit-learn on generated inputs with heavy ties; DeLong equals its O(m·n) definition; bootstrap intervals are reproducible, bracket the estimate and narrow with more students; exact McNemar; Holm on a worked example |
| `test_policy.py` | 15 | The cost threshold is the cheapest possible (brute force on generated cohorts); capacity and recall thresholds hit their targets; implied cost ratio; net benefit by its definition; each policy inside the calibrated model |
| `test_artifacts.py` | 21 | The written run: split, models and manifests, calibration, stored SHAP equal to live SHAP, LIME rows, fairness report, intervals, policies and pairwise tests, each model against the true probabilities, the glass boxes' descriptions and plots, a head-to-head test whose champions were picked on training data, a scorecard whose points cut-off flags exactly the students the model flags, conformal sets rebuilt from the models and served unchanged by the API, a timeline that scores the trained models at the prediction week and weekly records that add up to each test student's features, a missing-data comparison that reuses the trained models, students with a gap whose SHAP adds up and who have no LIME rows, portable metrics files |
| `test_fairness.py` | 11 | Binning, group metric keys, DI ratio range, SES auto-bin, known-gap detection |
| `test_data_loader.py` | 11 | Stable IDs, split round-trip, stratification, students matched by ID when rows are shuffled, changed-data warning, unknown IDs, legacy CSVs |
| `test_glassbox.py` | 25 | Closed-form SHAP equals brute-force Shapley values (all 1,024 coalitions) for the GAM, the scorecard and the EBM with its pairwise terms; terms add up; refits are identical; the GAM drops a noise feature and recovers a U shape and a line; its penalty comes from cross-validation; the scorecard's points are whole numbers from 0 to 5, its cut points round, its features capped; settings and a missing InterpretML; the report's verdicts |
| `test_weekly.py` | 29 | Week 6 reproduces every feature exactly in every scenario; records in bounds, seeded and reproducible; the committed dataset unchanged; scrambling later weeks moves nothing at week *k*; features at week *k* by their definition; attempts only accumulate; each week reveals more; stress makes a fade more likely; the prediction-week settings; the data stage at an earlier week; a small timeline end to end; when no loss is significant; the report section; the week in the instructor report |
| `test_conformal.py` | 17 | The finite-sample quantile; each outcome covered at the level over 300 random calibration sets; a model that cannot rank refers almost everyone and a perfect one no one; sets follow the band, empty sets are referred; more confidence refers more; metrics by hand; settings; the instructor report's referral |
| `test_simulator.py` | 20 | The graph is acyclic and each equation sees only its parents; gender and device reliability have no direct effect; labels follow the true probability; true effects equal brute-force Shapley values and add up; the device loan changes only low-SES students and their descendants and never lowers anyone's chances; the new cohort shifts students, not mechanisms |
| `test_data_gen.py` | 41 | Shape, ranges, target balance, SES and first-gen gaps and reproducibility in every scenario; the legacy scenario reproduces the first simulator byte for byte |
| `test_evaluate.py` | 12 | Metric keys/ranges incl. at-risk metrics, perfect model, CV structure, matched McNemar, DeLong + McNemar comparison, calibration |
| `test_dashboard.py` | 9 | Headless render of every page for each model and several students, with SHAP shown from the stored rows; the glass-box comparison, scorecard and refer bands on the Model Comparison page; a student the model cannot decide is referred on the overview and in the instructor report; a student's weeks and the models' timeline are shown; a student with a gap renders on every page, shown as "not recorded" |
| `test_missing.py` | 31 | Only the four record-based features go missing, the survey's two together; seeded, inputs untouched; each record missing more often when its own value is worse, and gappy students more often at risk; skipped quizzes flatter the average, which is missing only when no quiz was taken; no missing data is the published dataset; complete data gives the same model bit for bit; flags only for features with gaps; every model predicts through gaps; SHAP keeps ten values and adds up; counterfactuals and LIME leave gaps alone; the texts ask for the record and never praise a gap; four strategies with reuse, tests and intervals; the stage skips and cleans up |

The API, dashboard and artifact tests first run the whole pipeline on a 600-student
dataset in a temporary folder, with records missing not at random, so they all meet
students with gaps. `make verify` runs `test_artifacts.py` against your own run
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
| ML models | scikit-learn, XGBoost ≥ 2.0, LightGBM ≥ 4.0, InterpretML (EBM) ≥ 0.7 |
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
