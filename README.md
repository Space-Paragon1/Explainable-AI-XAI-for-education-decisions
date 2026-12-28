# Explainable AI for Educational Decision-Making (XAI-ED)

> An end-to-end explainable AI pipeline for flagging students who may need support —
> with calibrated probabilities, an explicit at-risk decision rule, exact SHAP explanations
> stored per student, LIME and counterfactuals, fairness auditing, a web app with an area
> for each role, a REST API, reproducible notebooks and a test suite.

![Demo of the web app: an advisor opens a student, reads the reasons, tries a plan and records a decision; then the student's own page, the fairness review and the comparison of models](docs/images/demo.gif)

*Recorded in the real web app, with simulated students. To try it yourself: `make demo`.*

**Guides, methods and results: [the documentation website](https://space-paragon1.github.io/Explainable-AI-XAI-for-education-decisions/).**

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
   structural factors and a counterfactual summary. Students never see a risk score, and are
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
   true effect, so models are scored against the best possible prediction and explanations
   against the real effects. Scenarios add a distribution shift (a poorer
   cohort) and a policy intervention (lending devices).
5. **Actionable counterfactuals** — Greedy hill-climbing over **6 behaviours a student
   controls** (practice, study time, attendance, quiz attempts, prerequisite review,
   hint dependence) finds the smallest change that reaches the model's threshold.
6. **Statistical rigour** — 95% bootstrap intervals on every test metric, DeLong's test
   for differences in ROC-AUC, McNemar's test with both models flagging the same number of
   students, Holm correction across model pairs, the Brier score decomposition, reliability
   diagrams, and repeated 5-fold cross-validation (threshold chosen inside each fold).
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
12. **Honest tuning and an untouched audit set** — nested cross-validation keeps the
   hyperparameter search (Optuna) apart from the scoring, so the report shows the gain a
   search promised next to the gain it delivered. The fairness report is measured on 600
   students held out for it alone: no model, threshold or comparison ever reads them. Every
   fairness gap has an interval, and a verdict the students cannot settle is called undecided.
13. **Real students** — the same models, calibration and decision policy run on the Open
   University dataset (OULAD: early warning at weeks 2, 4 and 8, trained on earlier cohorts
   and tested on the latest) and on UCI Student Performance, with one leaderboard for all of
   them. A new institution plugs in with one adapter and a validated schema
   ([docs/datasets.md](docs/datasets.md)).
14. **Explanations and advice scored against the truth** — does an explanation name the reasons
   that are real, and does the advice work when a student follows it? The simulator knows, so
   every model is scored on its own test students and again on ten fresh courses. The
   dashboard says next to each explanation how often that model gives a wrong reason. The
   benchmark works for any model or method
   ([docs/explanation-benchmark.md](docs/explanation-benchmark.md)).
15. **Explanations checked on real students** — where nobody knows the truth, every model's
   explanations are still tested: do the reasons drive the prediction, does the student keep
   them when the model is trained on other students, and does the model need them? The simulator
   then says what such checks are worth
   ([docs/explanation-checks.md](docs/explanation-checks.md)).
16. **Every explanation says how sure it is** — each SHAP value has a range from models trained
   on other halves of the students, and the dashboard fades the reasons that might as well
   point the other way. A prediction can also be explained by a short rule, by what similar
   students who succeeded did, by effect curves, by pairs of features and by a small tree, each
   shown with how far it was measured to hold
   ([docs/explanation-methods.md](docs/explanation-methods.md)).

17. **Two harms, four remedies, and the price of each** — for every group: who is at risk and
   missed, and who is flagged without need. Reweighing, constrained training and thresholds per
   group are each measured on fresh courses, next to a model that knows the truth. No remedy is
   applied silently: the trade-off is shown, and the choice is the institution's
   ([docs/responsible-use.md](docs/responsible-use.md)).
18. **Advice that counts the effort, and who has to make it** — the least effort that would help,
   with knock-on effects, held against refitted models; how much more is asked of low-SES
   students; and what the institution can do first.
19. **People decide** — advisors overrule with a reason, students object and get an answer, and
   both go into a log in which later changes show. Students, advisors, equity officers and
   researchers each see their own pages.
20. **Ready to try in a pilot** — access keys with roles, a versioned API, checks of every new class,
   PDF briefs, texts in three languages checked against the explanation, and a
   [Model Card](docs/model-card.md), [Datasheet](docs/datasheet.md) and
   [operations guide](docs/operations.md).

**The models that come with it are trained on simulated students. Do not use them on real ones.**
What must happen first is in the [Model Card](docs/model-card.md#before-using-it-anywhere). The plan, and
what is still open, is in [ROADMAP.md](ROADMAP.md).

---

## Requirements

- **Python 3.11 or newer**
- **[uv](https://docs.astral.sh/uv/)** (recommended): installs the exact versions pinned in
  `uv.lock`
- **macOS only:** XGBoost and LightGBM need the OpenMP runtime:

  ```bash
  brew install libomp
  ```

- **Node 22 or newer**, to build the web app
- **Docker** (optional): runs the pipeline, API, web app and dashboard with neither Python nor Node installed

---

## Quick Start

New here? [Your first class](docs/tutorials/first-class.md) is the short way: a small class and the web app, step by
step. This section covers everything.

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
| Evaluate | `make evaluate` | `outputs/metrics/metrics.json`: test metrics with 95% intervals, decision policies and curves, repeated 5-fold CV, calibration, DeLong and McNemar tests |
| Nested CV | `make nested` | `outputs/metrics/nested_cv.json`: every model tuned inside each outer fold and scored on the part held out, against the hand-set hyperparameters (about 15 minutes on 8 cores) |
| Quality | `make quality` | `outputs/metrics/explanation_quality.json` and a figure: every model's explanations and advice against the simulator's truth, on the test students and on 10 fresh courses, with hand-set and tuned hyperparameters (2 to 3 minutes on 8 cores) |
| Checks | `make checks` | `outputs/metrics/explanation_checks.json` and a figure: are every model's explanations faithful to it, and stable when it is fitted again, on the simulated course and on the public datasets that have been fetched; and how well such checks find wrong explanations on 10 simulated courses (about 15 minutes for all on 8 cores, most of it on OULAD) |
| Confidence | `make confidence` | `outputs/explanations/{model}_shap_confidence.parquet`: a range for every SHAP value of every test student, from 20 refits; `outputs/metrics/explanation_confidence.json`: whether the ranges hold what they promise, tested on 5 simulated courses (about 5 minutes on 8 cores) |
| Methods | `make methods` | `outputs/metrics/explanation_methods.json` and a figure: rules, a small tree, effect curves, SHAP values that account for related features and the example of similar students, each tested (about a minute) |
| Timeline | `make timeline` | `outputs/metrics/timeline.json`: every model refitted at weeks 1–6 and tested against week 6 |
| Missing data | `make missing` | `outputs/metrics/missing.json`: every model trained four ways on records with gaps (no gaps, filled and flagged, filled only, complete records only) and tested on the same students |
| Fairness | `make fairness` | `outputs/metrics/fairness.json`: group metrics per model on the audit students, with 95% intervals and the tolerances used |
| Benchmark | `make benchmark` | `outputs/metrics/benchmarks.json`: every model on the public datasets that have been fetched; the others are listed with the command that fetches them (about 10 minutes for both on 8 cores) |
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
uv run xai-ed nested --trials 50           # is tuning worth it?
uv run xai-ed run --skip-nested --skip-checks   # without the two slowest stages
uv run xai-ed quality                      # are the explanations and the advice right?
uv run xai-ed checks                       # do the explanations hold up, on real students too?
uv run xai-ed confidence                   # how sure is each student's explanation?
uv run xai-ed methods                      # rules, a small tree, effect curves, each tested
uv run xai-ed equity                       # who is missed or flagged without need; what helps?
uv run xai-ed advice                       # the least effort that helps, and whom it burdens
uv run xai-ed privacy                      # what do the models give away?
uv run xai-ed timeline                     # how early can we predict?
uv run xai-ed run --week 3 --regen-data    # predict at the end of week 3
uv run xai-ed missing                      # what do missing records cost?
uv run xai-ed run --missing mnar --regen-data   # train on records with gaps
uv run xai-ed data --n 5000 --seed 7 --regen
uv run xai-ed datasets                     # the public datasets, and which are here
uv run xai-ed fetch oulad                  # download one (47 MB; uci_student is 41 KB)
uv run xai-ed datasets --check oulad       # read it and validate every table
uv run xai-ed benchmark                    # every model on every dataset that is here
uv run xai-ed monitor class.csv --model ebm   # has a new class changed too much?
uv run xai-ed events log.json class.csv …  # a class list from an xAPI or Caliper log
uv run xai-ed study new                    # draw the cases of the experiment with advisors
uv run xai-ed lti                          # what to enter in Canvas or Moodle
uv run xai-ed key add "Ana" --role advisor # an access key for the API and the dashboard
uv run xai-ed oversight --export log.csv   # decisions and objections
uv run xai-ed export shared.csv --k 10     # the dataset without IDs, demographics coarsened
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
its costs, bootstrap intervals, cross-validation, the tuning budget, the explanation benchmark,
the benchmark datasets, LIME sample sizes, fairness tolerances and logging. Highest priority first, a setting comes from:

1. a command-line option (`--target-recall 0.85`, `--policy cost`);
2. an environment variable `XAI_ED_<FIELD>`, with `__` for nested fields
   (`XAI_ED_HYPERPARAMETERS__RF__N_ESTIMATORS=500`);
3. a `.env` file (copy [`.env.example`](.env.example), which lists every setting);
4. the default.

`xai-ed config` prints the values in effect.

### 5. Web app and API

```bash
make web           # builds the web app; once, and after changes to it
```

```bash
make api           # http://localhost:8000/app/ and http://localhost:8000/docs
```

The older Streamlit dashboard, with more research pages, still runs:

```bash
make dashboard     # http://localhost:8501
```

All are open to everyone until `XAI_ED_API_KEYS_FILE` is set, which is fine on your own computer and
nowhere else. [docs/operations.md](docs/operations.md) covers keys, roles, class lists, monitoring and
logs.

### 6. Docker

```bash
make docker-up
```

This builds one image from `uv.lock`, runs the pipeline once into a named volume (later
starts reuse it), then serves the web app and the API on :8000 and the dashboard on :8501. Settings come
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

Every student has a stable `student_id` (`S00000`–`S02999`). The split is made once by the
train stage, stratified on the outcome, and saved to `outputs/splits.json` with the dataset's
SHA-256:

| Part | Students | Used for |
|---|---|---|
| Train | 1,800 | Models, calibration, thresholds, cross-validation, tuning |
| Test | 600 | Metrics, model comparisons, explanations; the students in the dashboard |
| Audit | 600 | The fairness report, and nothing else |

The test set is looked at again and again while models are developed, so results on it drift
towards whatever that development favoured. The audit students are kept out of all of it. A
test scrambles everything recorded about them and checks that no metric, interval, comparison
or tuning result moves. `XAI_ED_AUDIT_SIZE=0` gives them back to training and measures
fairness on the test set instead.

Every stored artifact is keyed by `student_id`, never by row position. If the dataset changes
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

### Tuning and nested cross-validation

The hyperparameters in `Settings` were set by hand. Would a search do better? Trying many and
reporting the best cross-validated score overstates the answer, because the winner is partly
the luckiest (Cawley & Talbot, 2010). The nested stage (`make nested`) keeps the two apart,
on the training students only:

1. Ten outer folds (5-fold, repeated twice) hold out one part for scoring.
2. On the rest, Optuna tries 20 sets of hyperparameters per model, each scored by an inner
   3-fold cross-validation. The hand-set ones are scored on the same inner folds and win ties.
3. The tuned and the hand-set model are calibrated, given a threshold and scored on the part
   held out, which the search never saw.

The report gives the gain the search *promised* (inner score) and the gain it *delivered*
(held out). Folds share most of their training students, so the usual standard error is far
too small; intervals and p-values use Nadeau & Bengio's (2003) correction, Holm-adjusted
across models. The pipeline's own models keep the hand-set hyperparameters: the stage also
runs the search on all training students and lists what it finds, for you to adopt through
`XAI_ED_HYPERPARAMETERS__…` if the delivered gain justifies it. Every fit uses one thread and
the folds run in parallel (`XAI_ED_WORKERS`), so the results do not depend on the machine's
core count. It needs Optuna (`pip install 'xai-ed[tuning]'`, included in `make install`).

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
`XAI_ED_RUN_MISSING=false`) skips it. It also asks whether the gaps treat groups alike, with
the models and the fresh courses of the fairness audit (`XAI_ED_EQUITY_MODELS`), and with gaps that
depend on the missing value not at all, as in the table, and twice as strongly.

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
│   ├── pipeline.py          Stages: data → train → explain → evaluate → nested → quality → checks → confidence → methods → timeline → missing → fairness → equity → advice → privacy → benchmark → report
│   ├── service.py           XaiService: verified models, data and explanations for the apps
│   ├── manifest.py          Model manifests and SHA-256 verification
│   ├── logs.py              Structured logging (text or JSON lines)
│   ├── data_gen.py          Synthetic dataset generator (stable IDs, equity gaps)
│   ├── weekly.py            Weekly records and the features known at the end of week k
│   ├── timeline.py          How early can we predict? Models refitted at every week
│   ├── missingness.py       Records missing not at random, with the mechanism known
│   ├── missing_data.py      What do missing records cost? Each model trained four ways
│   ├── missing_equity.py    Do missing records treat groups alike, however they come about?
│   ├── tuning.py            Is tuning worth it? Nested cross-validation with Optuna
│   ├── datasets/            Dataset adapters: schema validation, OULAD, UCI, your own
│   ├── benchmark.py         The models on public datasets, and one leaderboard for all
│   ├── data_loader.py       CSV loading, student IDs, the stored train/test/audit split
│   ├── train_model.py       7 base pipelines + CalibratedModel (Platt + threshold)
│   ├── glassbox.py          Sparse GAM, points scorecard, exact SHAP for additive models
│   ├── decision.py          One decision rule: threshold, P(mastery), flag
│   ├── conformal.py         Class-conditional prediction sets, the refer-to-a-human band
│   ├── evaluate.py          Metrics (vectorized), Brier decomposition, repeated CV, model comparison
│   ├── inference.py         Bootstrap intervals, DeLong, matched McNemar, corrected t-test, Holm
│   ├── policy.py            Decision policies, cost, capacity metrics, decision curves
│   ├── explain.py           Exact SHAP (Tree/Linear/additive), per-student Parquet store
│   ├── lime_explain.py      LIME explanations and their Parquet store
│   ├── counterfactual.py    Greedy hill-climbing over 6 controllable behaviours
│   ├── agreement.py         How alike two sets of attributions are: Kendall's τ, top k, direction
│   ├── groundtruth.py       The explanation benchmark: explanations and advice against the truth
│   ├── quality.py           The benchmark on every model, and on fresh courses
│   ├── faithfulness.py      Checks that need no truth: deletion, insertion, sensitivity-n, refits
│   ├── explanation_checks.py  Those checks on every model and dataset, and what they are worth
│   ├── confidence.py        How sure is each SHAP value? Ranges from refits, and their test
│   ├── coalitions.py        Exact Shapley values and interactions, also for related features
│   ├── effects.py           Reasons in groups; effect curves (ICE, PDP, ALE)
│   ├── rules.py             A rule per student, a small tree per model, similar students
│   ├── methods.py           Those methods on every model, each tested
│   ├── translator.py        Student view + instructor view text, risk tiers
│   ├── fairness.py          Group-level fairness metrics with intervals + SES auto-binning
│   ├── equity.py            The two harms, their gaps, and the remedies
│   ├── equity_audit.py      Those on every model, on fresh courses and against the truth
│   ├── recourse.py          The least effort that helps: knock-on effects, refits, support first
│   ├── recourse_audit.py    What that advice is truly worth, and the burden per group
│   ├── privacy.py           Membership attack, differentially private model, anonymised export
│   ├── responsible_report.py  Equity, advice and privacy in the report
│   ├── access.py            Keys, roles, request limit
│   ├── oversight.py         Decisions, objections and answers in an append-only log
│   ├── caseload.py          Whom an advisor sees first, and which groups that reaches
│   ├── narrative.py         An explanation in sentences (en, es, fr), and the checks on them
│   ├── writer.py            A language model that words those sentences, if you set one up
│   ├── texts.py             Try such a model, and have people judge its texts
│   ├── intake.py            A class list from a CSV, every mistake named
│   ├── events.py            A class list from an xAPI or Caliper log
│   ├── monitoring.py        Is the model still right about a new class?
│   ├── pdf.py               A page per student and per class
│   ├── casework.py          All of these together, for the API and the dashboard
│   ├── screens.py           What each screen of the web app needs, in one answer
│   ├── lti.py               Opening XAI-ED from a course page in Canvas or Moodle
│   ├── study.py             The experiment with advisors: its cases, participants and answers
│   ├── study_analysis.py    Its analysis, written before there are data
│   └── web.py               Request IDs, limits, audit, metrics, background jobs, serving the web app
├── app.py                   FastAPI REST API
├── web/                     The web app (React, TypeScript), served by the API at /app/
│   └── src/                 advisor/, student/, equity/, research/, study/, and what they share
├── dashboard.py             Streamlit entry point: navigation and sidebar
├── ui/                      Dashboard context, shared components and charts
│   ├── views.py             Which pages each role sees
│   └── pages/               One module per page
├── scripts/
│   ├── run_all.py           Same as `xai-ed run`
│   ├── explain_student.py   Full report for one student, by ID
│   ├── render_notebooks.py  Execute the notebooks into docs/notebooks/
│   ├── paper.py             Put the results into the paper draft (`make paper`)
│   ├── pilot_session.py     Set up and add up sessions with advisors (`make pilot-session CODE=P1`)
│   ├── language_sheet.py    Every student text for a native speaker to check (`make language-sheet`)
│   ├── lti_platform.py      A stand-in for Canvas or Moodle, to try the link (`make lti-platform`)
│   ├── study_power.py       How many people the advisor study needs
│   ├── reference.py         Write docs/reference/ from the code (`make reference`)
│   ├── release.py           One version number in every file, or no release
│   └── try_package.py       The built package in an empty environment (`make package`)
├── trials/                  XAI-ED in a real Moodle or Canvas, opened by five people with a real browser
├── demo/                    The public demonstration: its image, its small class, its invented decisions
├── notebooks/               01 data · 02 models · 03 XAI · 04 case studies (outputs stripped)
├── docs/                    Also a website: `make docs`, settings in mkdocs.yml
│   ├── model-card.md        What the models may be used for, how good they are, whom they fail
│   ├── datasheet.md         The simulated course and the public datasets
│   ├── responsible-use.md   Rules, trade-offs, privacy, and a checklist for the law
│   ├── operations.md        Keys, roles, API, class lists, monitoring, logs
│   ├── tutorials/           Your first class, your own class list, use it from Python
│   ├── reference/           Every address, setting, command and function, written from the code
│   ├── releasing.md         Publishing a version, and the demonstration
│   ├── decisions/           Why it is built this way
│   ├── pilot/, study/, paper/  Sessions with advisors, the study protocol, the paper draft
│   ├── datasets.md          The public datasets, and how to add your own
│   ├── explanation-benchmark.md  Score your own model or explanation method against the truth
│   ├── explanation-checks.md  Check explanations of students whose true reasons nobody knows
│   ├── explanation-methods.md  How sure an explanation is, rules, curves, similar students
│   ├── notebooks/           The same notebooks, rendered with their outputs
│   └── images/              Screenshots, the leaderboard and the explanation figures
├── tests/                   pytest suite; golden texts in tests/golden/
├── data/
│   ├── student_data.csv     3,000 synthetic students with IDs and demographics
│   └── external/            Public datasets, once fetched (gitignored)
├── outputs/                 Written by the pipeline (gitignored)
│   ├── splits.json          Train/test/audit student IDs, seed, dataset SHA-256
│   ├── models/              {model}.joblib + {model}.manifest.json
│   ├── metrics/             metrics.json (test with CIs, policies, CV, tests), nested_cv.json, explanation_quality.json, explanation_checks.json, explanation_confidence.json, explanation_methods.json, timeline.json, missing.json, fairness.json, equity.json, advice.json, privacy.json, benchmarks.json
│   ├── explanations/        SHAP/LIME Parquet stores with the SHAP ranges, advice per student, index.json, summary and shape PNGs
│   ├── oversight/, audit/, monitoring/  Written while in use: decisions, requests, class checks. Back them up
│   ├── figures/             The leaderboard, explanation quality and checks, effect curves, and figures saved by the notebooks
│   └── report.md            Summary of the run
├── .github/workflows/       ci.yml (every push), nightly.yml (full run, reproducibility), docs.yml, release.yml and trials.yml (by hand)
├── Makefile                 Cached pipeline and dev tasks (`make help`)
├── pyproject.toml           Package, dependencies, ruff/mypy/pytest settings
├── uv.lock                  Exact versions of every dependency
├── Dockerfile               One image for the pipeline, API, web app and dashboard
├── docker-compose.yml       pipeline → api and web app (:8000) + dashboard (:8501)
├── .env.example             Every setting, documented
├── .streamlit/config.toml   Dashboard theme
├── CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, CHANGELOG.md, CITATION.cff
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
| Ranges of the SHAP values | Local | All | Per-student Parquet: margin, share of refits that agree |
| Rule (after anchors) | Local | All | At most three conditions that decide the prediction |
| Similar students | Local | All | What those who succeeded did, as medians of groups |
| Shapley interactions | Local | All | What pairs of features add together, exactly |
| Effect curves (ALE, ICE) | Global | All | How the prediction changes with each feature |
| Surrogate tree | Global | All | Eight leaves, with its fidelity on test students |

Each is scored against the simulator's truth:
[Are the explanations right?](#are-the-explanations-right) On real students, where nobody
knows the truth, SHAP is checked in other ways:
[Do the explanations hold up?](#do-the-explanations-hold-up-on-real-students)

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
| 5-fold CV, repeated 3 times (mean ± std) | Threshold chosen inside each training fold; the saved 95% interval allows for folds sharing training students |
| Nested CV | ROC-AUC, Brier score, at-risk recall and precision of each model, hand-set and tuned, on held-out folds; the gain promised and delivered, with a corrected resampled t-test, Holm-adjusted; the result of picking the best model in every fold |
| DeLong's test | Difference in ROC-AUC between two models on the same students, with its interval |
| McNemar's test | Exact test of who is flagged, with both models flagging the same share of students |
| Holm correction | Across all model pairs (21 for seven models), separately for each test |
| Glass box vs black box | The best of each kind, chosen on out-of-fold training ROC-AUC, compared once by DeLong's test |
| Conformal sets | Coverage for each outcome, the share referred to a human, and accuracy when the set is one outcome, with 95% intervals; the share referred at 95, 90, 85, 80 and 70% |
| Calibration curves | Reliability diagrams |
| Missing records | Each model with no gaps, gaps filled and flagged, filled only, and trained on complete records only: ROC-AUC, and for the students with a gap at-risk recall, flag rate and bias against the true P(mastery), with intervals; DeLong against the default, Holm-adjusted |
| Leaderboard | Every model on every dataset and prediction point: ROC-AUC, at-risk PR-AUC, recall, precision and ECE with 95% intervals, and one glass box against black box test per point, Holm-adjusted |
| Fairness gaps | Each gap and each group's rates with a 95% bootstrap interval; a model passes, fails or stays undecided on each audit axis |

### Results

Test set: 600 students, 22.5% at risk. Thresholds were chosen on training data only.
From `make all` (seed 42) on macOS; on Linux the Random Forest and XGBoost figures differ
slightly (see [Provenance and reproducibility](#provenance-and-reproducibility)):

| Model | Threshold | At-risk recall | At-risk precision | At-risk PR-AUC | Flag rate | ROC-AUC | ECE | Mean P(mastery) | CV at-risk recall | CV ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.817 | 0.770 | 0.381 | 0.580 | 0.455 | 0.788 | 0.030 | 0.775 | 0.797 ± 0.044 | 0.825 ± 0.024 |
| Random Forest | 0.872 | 0.748 | 0.371 | 0.564 | 0.453 | 0.783 | 0.029 | 0.784 | 0.801 ± 0.041 | 0.810 ± 0.025 |
| XGBoost | 0.849 | 0.830 | 0.372 | 0.571 | 0.502 | 0.786 | 0.022 | 0.779 | 0.810 ± 0.041 | 0.796 ± 0.026 |
| LightGBM | 0.847 | 0.844 | 0.351 | 0.561 | 0.542 | 0.788 | 0.023 | 0.776 | 0.818 ± 0.041 | 0.787 ± 0.022 |
| Explainable Boosting | 0.823 | 0.711 | 0.393 | 0.580 | 0.407 | 0.794 | 0.048 | 0.777 | 0.805 ± 0.040 | 0.824 ± 0.023 |
| Sparse GAM | 0.833 | 0.748 | 0.391 | 0.576 | 0.430 | 0.786 | 0.047 | 0.777 | 0.803 ± 0.041 | 0.826 ± 0.022 |
| Points Scorecard | 0.846 | 0.785 | 0.325 | 0.451 | 0.543 | 0.743 | 0.052 | 0.776 | 0.805 ± 0.056 | 0.803 ± 0.027 |
| *True P(mastery)* | 0.838 | 0.778 | 0.395 | | 0.443 | 0.798 | 0.026 | | | |

Reading the table: the models catch 71–84% of at-risk test students, and about 1 in 3
flagged students is truly at risk, so 41–54% of students are flagged. That is the cost of
an 80% recall target on a dataset where about 1 in 4 students is at risk;
`--target-recall` moves the trade-off. Mean predicted P(mastery) matches the real rate
(0.775), and calibration error is 0.02 to 0.05. The last row is the simulator's own true
probability for each student, evaluated the same way: the best any model could do.

**How sure are these numbers?** With 600 test students the 95% intervals are wide: ROC-AUC
0.788 [0.742, 0.831] for Logistic Regression and at-risk recall 0.770 [0.699, 0.841]. Six
of the seven models cannot be told apart: DeLong's test finds no ROC-AUC difference between
any two of them (the largest is 0.010, the EBM vs the Random Forest), and with every model
flagging the same 22.6% of students, McNemar's test finds no difference in who is flagged
(every Holm p = 1). The exception is the points scorecard, whose ROC-AUC is 0.043–0.051
below the EBM, the sparse GAM and Logistic Regression (Holm p ≤ 0.010): the price of whole
points and four bins per feature. Bootstrap intervals for ECE sit mostly above the estimate,
because binned ECE is biased upward on resamples that repeat students (XGBoost's and
LightGBM's lie wholly above it); read them as a rough range.

**Why can't they be told apart?** Because they are all close to the ceiling. The true
probabilities themselves reach only ROC-AUC 0.798 [0.752, 0.841] on these students: the
outcome depends on things no feature records, and 3% of labels are noise. Every model is
within 0.014 of that ceiling except the scorecard (0.055 below). The nonlinear effects do
show up in the probabilities: the EBM is on average 0.042 from each student's true
P(mastery), the sparse GAM, Random Forest and Logistic Regression 0.049–0.057, and XGBoost
and LightGBM 0.074–0.079. With 1,800 training students, the boosted trees' extra flexibility
costs more in variance than it gains in fit, while the EBM's one-feature-at-a-time shape
functions match how the simulator works.

**Is tuning worth it?** For the boosted trees, yes; for the rest, not measurably. ROC-AUC on
ten held-out folds, with the gain the search promised and the gain it delivered:

| Model | Hand-set | Tuned | Promised | Delivered | Holm p | At-risk precision |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.825 | 0.824 | +0.002 | −0.001 [−0.005, +0.003] | 1.00 | 0.41 → 0.42 |
| Random Forest | 0.810 | 0.817 | +0.013 | +0.007 [−0.000, +0.014] | 0.30 | 0.39 → 0.42 |
| XGBoost | 0.796 | 0.820 | +0.026 | +0.023 [+0.005, +0.041] | 0.11 | 0.37 → 0.43 |
| LightGBM | 0.786 | 0.819 | +0.033 | +0.033 [+0.019, +0.048] | 0.004 | 0.35 → 0.43 |
| Explainable Boosting | 0.825 | 0.826 | +0.006 | +0.001 [−0.006, +0.008] | 1.00 | 0.42 → 0.43 |
| Sparse GAM | 0.826 | 0.826 | +0.005 | +0.000 [−0.007, +0.008] | 1.00 | 0.41 → 0.42 |
| Points Scorecard | 0.803 | 0.810 | +0.015 | +0.007 [−0.003, +0.018] | 0.64 | 0.38 → 0.41 |

Two things stand out. First, the search claimed an improvement for every model in every fold,
and for every model the promise was larger than what arrived: reporting the search's own
score would have shown gains for the EBM, the GAM and the scorecard that mostly or partly
disappear on held-out students. Picking the best model in every fold (the EBM five times, the
GAM four, logistic regression once) promised 0.827 and delivered 0.823. Second, what helped the
boosted trees was becoming simpler: LightGBM's search chose trees with a single split in 7 of
10 folds, and XGBoost's trees of depth 1 or 2 in 7 of 10. A sum of single-split trees has no
interactions, so the tuned black boxes move towards the form the glass boxes already have,
and still do not overtake them. The true probabilities reach 0.832 on the same folds.

The gain for LightGBM is significant and XGBoost's is not after the Holm correction, though
its unadjusted interval excludes zero. The 600 test students could not show this: there the
hand-set LightGBM cannot be told apart from the best model (0.788 against 0.794). The models
in this repository keep the hand-set hyperparameters; `outputs/report.md` lists what the
search on all training students found.

**Glass box or black box?** Chosen on out-of-fold training ROC-AUC, the best glass box is
the sparse GAM (0.826) and the best black box the Random Forest (0.811). On the test set the
GAM is ahead by 0.003 [−0.018, 0.024], DeLong p = 0.80: on this data a model that can be read
in full gives up no measurable accuracy. The GAM keeps 9 of 10 features and gives device
reliability a flat shape function, which is right (its effect runs only through behaviour).
The scorecard needs 5 features and 9 point values and flags a student at 3 points or more; it
is the only model a teacher could apply with a pencil, and it costs about 0.05 ROC-AUC.

**What does a threshold mean?** The 80% recall target implies that one missed at-risk student
is worth 4 to 7 unneeded outreaches (implied cost ratio 4.5–6.8). Stating a ratio of 5
instead (`--policy cost`) gives thresholds of 0.72–0.84 and flags 24–49% of students. If
advisors can reach only the highest-risk 10% of students (60 of 600), two in three or more
of them are at risk (precision 0.67–0.77; the scorecard 0.55), but they are only 30–34% of
all at-risk students (the scorecard 24%).

**When can the model decide?** At 90% for each outcome, the sets cover 90–95% of at-risk
and 88–92% of on-track test students, as promised within sampling error. The price is that
45–61% of students land in the refer band (P(mastery) between about 0.62 and 0.91): with
these ten features the models cannot tell half the cohort apart at that confidence. The GAM
and the EBM refer the fewest (45%), LightGBM (60%) and the scorecard (61%) the most. Asking
for 80% instead refers 11–30%; below about 75% the band closes for some models and students
between the two cut-offs get empty sets, so referrals rise again. Coverage is not accuracy:
every student the sets miss is one with a single-outcome set, so those sets are right
79–82% of the time, not 90%. Every model's flag threshold lies inside its band, so the sets
never contradict the flag.

**How early can we predict?** Test ROC-AUC with each model refitted at the end of each week
(* significantly below the same model at week 6, Holm-adjusted):

| Model | Week 1 | Week 2 | Week 3 | Week 4 | Week 5 | Week 6 | Week 1 − week 6 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.760* | 0.767 | 0.769 | 0.775 | 0.781 | 0.788 | −0.028 [−0.049, −0.007] |
| Random Forest | 0.747 | 0.753 | 0.762 | 0.775 | 0.779 | 0.783 | −0.036 [−0.066, −0.007] |
| XGBoost | 0.748 | 0.746 | 0.774 | 0.779 | 0.782 | 0.786 | −0.038 [−0.073, −0.002] |
| LightGBM | 0.739 | 0.745 | 0.774 | 0.778 | 0.776 | 0.788 | −0.049 [−0.088, −0.011] |
| Explainable Boosting | 0.764 | 0.769 | 0.780 | 0.782 | 0.789 | 0.794 | −0.029 [−0.054, −0.005] |
| Sparse GAM | 0.765 | 0.774 | 0.777 | 0.779 | 0.785 | 0.786 | −0.021 [−0.042, +0.000] |
| Points Scorecard | 0.741 | 0.747 | 0.750 | 0.751 | 0.753 | 0.743 | −0.002 [−0.032, +0.028] |

After one week every model is within 0.05 of its week-6 self, because what a student brings
to the course (prerequisite mastery, stress, device) is known on day one and carries most of
the signal. The glass boxes lose least and the tree ensembles, which lean on finer detail in
the behaviour, lose most. After the Holm correction only logistic regression at week 1 is
significantly worse. Unadjusted, though, the week 1 interval excludes zero for five of the
seven models: waiting does help, by about 0.02 to 0.05. Each week has its own threshold, set
for the same recall on training data, so the share of students flagged hardly moves (43–53%
at week 1, 41–54% at week 6). What an early start costs shows up in who is caught: at week 1
logistic regression and the tree ensembles find 4 to 9 points fewer of the at-risk students
than at week 6, while the other three glass boxes find 2 or 3 points more (with 135 at-risk
test students, differences this small are within sampling error).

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
| Logistic Regression | 0.788 | 0.783 | 0.771 | 0.760* | +0.014 | +0.067 | +0.108 | 0.93 | 0.79 |
| Random Forest | 0.783 | 0.772 | 0.765 | 0.737* | +0.045 | +0.077 | +0.157 | 0.85 | 0.66 |
| XGBoost | 0.786 | 0.775 | 0.780 | 0.733* | +0.037 | +0.045 | +0.150 | 0.85 | 0.74 |
| LightGBM | 0.788 | 0.780 | 0.775 | 0.736* | +0.043 | +0.050 | +0.134 | 0.92 | 0.85 |
| Explainable Boosting | 0.794* | 0.776 | 0.767 | 0.759 | +0.019 | +0.046 | +0.123 | 0.85 | 0.82 |
| Sparse GAM | 0.786 | 0.776 | 0.762 | 0.754 | +0.024 | +0.069 | +0.130 | 0.85 | 0.67 |
| Points Scorecard | 0.743 | 0.731 | 0.731 | 0.724 | +0.061 | +0.061 | +0.126 | 0.84 | 0.74 |

The common shortcut, training on the students with complete records (1,337 of 1,800), is the
worst choice. Six of the seven models lose 0.02–0.05 ROC-AUC against "fill + flag", four of
them significantly, and it is blind where it matters: it learns from the students who did
their records, then rates the students with a gap 0.11–0.16 too high on average and misses
more of them who are at risk. Filling with the median alone cuts that bias to +0.05–0.08.
Adding the "was missing" flag removes much of the rest: the bias falls to +0.01–0.05, close to
where it is when nothing is missing (the models are slightly optimistic for this higher-risk
group even then), and the flag lets each model use the gap itself, so 85–93% of the at-risk
students with a gap are flagged. Against no gaps at all the flags cost 0.005–0.018 ROC-AUC,
significant only for the EBM (Holm p = 0.039). The exception is the scorecard: its group lasso
kept none of the flags, so it is just "fill only". Its few round-numbered bins have no room
for a gap. The price of the flags is paid in outreach: the other six models flag 64–72% of the
students with a gap, against 57–71% when nothing is missing.

**Do the gaps treat groups alike?** Yes, but they cost students who are on track. The two models
of the fairness audit were trained on five fresh courses with gaps, and judged on 20,000 other
students each time. This is how many students who are on track are flagged without need:

| Students | Logistic Regression: nothing missing | A record missing | The same students, had it been there | XGBoost: nothing missing | A record missing | The same students, had it been there |
|---|---|---|---|---|---|---|
| All | 29% | 60% | 50% | 38% | 63% | 54% |
| Low SES | 38% | 64% | 54% | 45% | 67% | 59% |
| High SES | 24% | 56% | 45% | 33% | 59% | 49% |
| First generation | 37% | 68% | 57% | 44% | 68% | 61% |
| Continuing generation | 26% | 55% | 44% | 36% | 59% | 50% |

Most of the distance between the first two columns is not the gap's doing: with every record
there, these students would still be flagged more often. The gap itself adds 8–11 points, about
the same in every group. The difference between low and high SES does not move beyond chance
(−1.0 points [−5.5, +3.5] for logistic regression, −1.2 [−6.6, +4.3] for XGBoost). But low-SES
students have a gap more often, so more of them pay. In return, logistic regression misses 8%
instead of 10% of the at-risk students with a gap; XGBoost gains nothing. Of the eight
differences checked (two models, two harms, SES and generation), one moved: with a gap,
logistic regression misses continuing-generation students 5 points more often than
first-generation ones, instead of 8. **A missing record is a reason to ask for the record
before anything else**, which is what the texts do.

**What if the gaps come about differently?** Real records never tell how strongly a gap depends
on the value that is missing. So the same was tried with gaps that do not depend on it at all,
and with gaps that depend on it twice as strongly, as many of them each time. "Fill + flag" is
never clearly worse than another way. Training on complete records only does no clear extra
harm when gaps do not depend on the missing value. Otherwise it does: the average of both error
rates rises by 1.4 to 4.2 points against "fill + flag". The flag helps logistic regression (by
0.5 points, or 1.6 when the dependence is twice as strong) and makes no clear difference to
XGBoost. With twice the dependence, about 70% of the on-track students with a gap are flagged
without need.

`outputs/report.md` has the full tables, and the Model Comparison page lets you try other
costs and capacities.

### Real students

The same seven models, with the same hyperparameters, calibration and 80% recall policy, on two
public datasets. ROC-AUC with its 95% interval; the best of each column in bold:

![ROC-AUC of every model on every dataset, with 95% intervals](docs/images/leaderboard.png)

**Open University (OULAD).** Seven distance-learning courses. At risk: failed or withdrew. The
models learn from earlier cohorts (about 17,000 enrolments) and are tested on about 4,300
students of the latest one (October 2014), with nobody on both sides. At each week they see only
what was known by then, and only students still enrolled are predicted.

| Model | End of week 2 | End of week 4 | End of week 8 |
|---|---|---|---|
| Logistic Regression | 0.718 [0.703, 0.733] | 0.743 [0.728, 0.758] | 0.765 [0.750, 0.780] |
| Random Forest | 0.715 [0.699, 0.730] | 0.750 [0.735, 0.764] | **0.791 [0.777, 0.805]** |
| XGBoost | 0.720 [0.705, 0.736] | 0.751 [0.736, 0.765] | 0.779 [0.765, 0.793] |
| LightGBM | 0.718 [0.703, 0.733] | 0.750 [0.735, 0.764] | 0.781 [0.766, 0.794] |
| Explainable Boosting | **0.721 [0.706, 0.736]** | **0.753 [0.739, 0.768]** | 0.779 [0.765, 0.793] |
| Sparse GAM | 0.717 [0.703, 0.733] | 0.749 [0.734, 0.764] | 0.790 [0.775, 0.804] |
| Points Scorecard | 0.691 [0.675, 0.705] | 0.705 [0.690, 0.721] | 0.740 [0.724, 0.756] |

**UCI Student Performance.** 649 pupils of two Portuguese schools. At risk: a final grade below
10 of 20. Five-fold cross-validation repeated five times, with intervals that allow for the
folds sharing students.

| Model | Start of the year | After the first period | After the second period |
|---|---|---|---|
| Logistic Regression | 0.760 [0.701, 0.820] | 0.944 [0.929, 0.960] | 0.969 [0.954, 0.983] |
| Random Forest | 0.741 [0.700, 0.781] | 0.937 [0.918, 0.956] | 0.963 [0.944, 0.982] |
| XGBoost | 0.724 [0.678, 0.770] | 0.928 [0.909, 0.948] | 0.957 [0.939, 0.975] |
| LightGBM | 0.724 [0.677, 0.772] | 0.925 [0.905, 0.945] | 0.954 [0.936, 0.972] |
| Explainable Boosting | 0.745 [0.684, 0.807] | 0.938 [0.918, 0.957] | 0.964 [0.945, 0.982] |
| Sparse GAM | **0.787 [0.747, 0.826]** | **0.948 [0.933, 0.964]** | **0.971 [0.958, 0.985]** |
| Points Scorecard | 0.664 [0.601, 0.727] | 0.912 [0.888, 0.937] | 0.950 [0.928, 0.973] |

**A readable model costs nothing measurable on real students either.** The best of each kind,
picked on training data, one test per prediction point:

| Dataset | Predicted at | Glass box | Black box | Difference in ROC-AUC | Holm p |
|---|---|---|---|---|---|
| Simulated course | End of week 6 | Sparse GAM | Random Forest | +0.003 [−0.018, +0.024] | 0.80 |
| OULAD | End of week 2 | Explainable Boosting | XGBoost | +0.001 [−0.006, +0.007] | 1.00 |
| OULAD | End of week 4 | Explainable Boosting | LightGBM | +0.004 [−0.002, +0.009] | 0.60 |
| OULAD | End of week 8 | Explainable Boosting | XGBoost | +0.000 [−0.005, +0.005] | 1.00 |
| UCI | Start of the year | Sparse GAM | Random Forest | +0.034 [−0.005, +0.073] | 0.16 |
| UCI | After the first period | Sparse GAM | Random Forest | +0.012 [+0.000, +0.025] | 0.13 |
| UCI | After the second period | Sparse GAM | Random Forest | +0.008 [−0.004, +0.020] | 0.19 |

With 4,000 test students the OULAD intervals are narrow: if a black box has an edge there, it is
at most about 0.006 ROC-AUC. The scorecard is the exception again, 0.03 to 0.05 below the best model.

**Waiting pays off more than changing the model.** On the same 4,206 students, ROC-AUC rises by
0.05 to 0.08 from week 2 to week 8 for every model, each interval above zero.

**A new cohort is not the old one.** Thresholds set for 80% recall on earlier cohorts catch
74–84% of at-risk students in the latest, about half of those flagged are truly at risk
(precision 0.48–0.58), and the probabilities are off by 0.04–0.07 (ECE), worse than on the
simulated course. The at-risk rate fell from 44–47% to 38–41%, which explains most of the error
at week 2 but not at week 8. A school that applies last year's model should expect this.

**Who is missed?** On the OULAD audit students, age is the clearest gap. At every week every
model misses more of the at-risk students of 35 and over (21–36%) than of the younger ones
(15–24%). No model clearly passes any age rule, and at week 2 six of the seven clearly fail the
80% rule. Gender passes at week 4 for every model. Declared disability and area deprivation are
mostly undecided: with about 400 students who declared a disability and 800 per deprivation
fifth, the intervals are too wide for a verdict. On UCI, at the start of the year, six of seven
models clearly fail the 80% rule by parents' education.

`outputs/report.md` has every metric for every dataset, and [docs/datasets.md](docs/datasets.md)
shows how to add your own. The data is not part of this repository:

- Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). Open University Learning Analytics dataset.
  *Scientific Data* 4, 170171. https://doi.org/10.1038/sdata.2017.171 (CC BY 4.0)
- Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5TG7T (CC BY 4.0)

### Are the explanations right?

On real students nobody knows. On the simulated course every feature's true effect on every
student is known, and so is what happens to a student who follows the advice. Each model was
fitted on ten freshly simulated courses (1,800 students each, 600 to test on) and scored on
both; means over the courses:

![Agreement with the true reasons, and what the advice delivers, per model](docs/images/explanation_quality.png)

| Model | Ranking of the reasons (τ) | One list for everyone (τ) | Students given a wrong reason | Advice: promised → true rise | Random advice | Delivered |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.61 (0.61) | 0.42 (0.43) | 10% (10%) | 0.24 → 0.21 | 0.13 | 86% (86%) |
| Explainable Boosting | 0.61 (0.58) | 0.44 (0.46) | 8% (6%) | 0.26 → 0.25 | 0.18 | **99%** (90%) |
| Sparse GAM | **0.63** (**0.67**) | 0.45 (0.45) | **3%** (**2%**) | 0.27 → 0.24 | 0.16 | 91% (**96%**) |
| Points Scorecard | 0.39 (0.54) | 0.37 (0.43) | 17% (12%) | 0.15 → 0.03 | 0.01 | 18% (20%) |
| Random Forest | 0.51 (0.55) | 0.44 (0.45) | 12% (11%) | 0.21 → 0.15 | 0.11 | 72% (92%) |
| XGBoost | 0.37 (0.55) | 0.42 (0.43) | 22% (8%) | 0.17 → 0.10 | 0.07 | 55% (76%) |
| LightGBM | 0.38 (0.60) | 0.39 (0.45) | 27% (4%) | 0.15 → 0.07 | 0.06 | 48% (78%) |

In brackets: the same with the hyperparameters the nested stage's search chose. τ is Kendall's
rank correlation with the true ranking (1 = the same, 0 = unrelated). *One list for everyone*
gives every student the model's average ranking. A *wrong reason* is one of the three main
reasons that truly pushes the other way or has no effect. *Delivered* is the true rise in
P(mastery) over the promised one. The intervals are in `outputs/report.md`.

- **An exact explanation of a wrong model is a wrong explanation.** SHAP reports faithfully
  what each model learned. With the hand-set hyperparameters XGBoost and LightGBM learned a lot
  of noise, and their individual explanations rank the reasons no better than one list for
  everyone. About a quarter of the students get at least one reason that is not true.
- **Tuning repairs most of it.** Tuned, the boosted trees are nearly additive, and LightGBM's
  reasons are as good as those of logistic regression and the EBM, if not of the sparse GAM.
  Their ROC-AUC rises by only 0.02 to 0.03; the explanations gain far more.
- **The best glass box still explains itself better than the best black box**, each picked for
  how well it predicts. Hand-set, the EBM against the Random Forest: τ +0.10 [0.07, 0.13], 5
  points fewer students given a wrong reason [2, 8], and 27 points more of the promise kept
  [21, 33]. Tuned, the sparse GAM against LightGBM: τ +0.07 [0.04, 0.10] and 18 points more of
  the promise kept [10, 26]; the difference in wrong reasons (2 points) is no longer
  significant.
- **Advice promises more than it delivers.** The counterfactual search looks for whatever
  raises the model's prediction, so it finds the model's mistakes. LightGBM's advice is worth
  0.07, hardly more than random advice (0.06). And reaching "on track" by the model's count is
  not being on track: of the pipeline's own test students whose advice gets them there, 19%
  (Random Forest) to 54% (logistic regression) truly do. The scorecard's few wide bins hide
  most small steps: it finds advice for only 29% of the students it flags.
- **SHAP or LIME?** For the glass boxes SHAP is closer to the truth (by 0.06 to 0.15 τ), for
  the Random Forest there is no clear difference, and for hand-set XGBoost and LightGBM LIME is
  closer, by 0.25 and 0.17: its smooth local line averages out the noise SHAP reports. The two
  disagree most about those two models (τ 0.35 and 0.39 with each other), so disagreement is a
  warning worth showing. Agreement proves nothing: about the scorecard they agree best (0.82),
  and both are far from the truth (0.40 and 0.34).
- **The definition of SHAP matters little here.** Interventional SHAP values for the tree models
  score within 0.06 τ of the usual path-dependent ones. The model's error outweighs the method's.
- **No model ranks the one true interaction first** (practice × prerequisite mastery). It is
  4th to 9th of 45 pairs in the black boxes, and not among the EBM's three.

This is one simulated course with a nearly additive outcome, which suits additive models. It
shows that explanations can be checked and that they can fail, not how often they fail on real
students.

### Do the explanations hold up, on real students?

On real students the true reasons are unknown, but an explanation can still fail. Every model
was checked on the simulated course and both public datasets: do its reasons drive its
prediction, does a student keep them when the model is fitted again on a random half of the
training students (eight times), and does a model trained without them predict worse?

![Agreement of a student's reasons after a refit, and with the average student's, per model and dataset](docs/images/explanation_checks.png)

| Model | Faithful | One list for everyone | Same ranking after a refit (τ) | Same main reason after a refit | Like the average student (τ) | Extra loss without its top 8 of 16 reasons | UCI: same ranking (τ) | UCI: same main reason |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.99 | 0.51 | 0.78 | **92%** | 0.66 | +0.025 [+0.013, +0.036] | 0.49 | **76%** |
| Explainable Boosting | 0.98 | 0.48 | 0.72 | 85% | 0.67 | +0.054 [+0.041, +0.067] | 0.40 | 50% |
| Sparse GAM | 0.99 | 0.43 | **0.82** | **92%** | 0.76 | +0.054 [+0.042, +0.065] | 0.46 | 69% |
| Points Scorecard | **1.00** | 0.63 | 0.80 | 68% | 0.94 | −0.005 [−0.010, +0.001] | **0.62** | 57% |
| Random Forest | 0.94 | 0.41 | 0.71 | 82% | 0.55 | +0.049 [+0.036, +0.061] | 0.57 | 68% |
| XGBoost | 0.93 | 0.42 | 0.57 | 76% | 0.52 | +0.049 [+0.037, +0.062] | 0.52 | 68% |
| LightGBM | 0.93 | 0.45 | 0.56 | 72% | 0.57 | +0.038 [+0.025, +0.050] | 0.54 | 57% |

All but the last two columns: 200 Open University students at the end of week 8. *Faithful*:
how fast the prediction moves when the reasons are taken away in the order given, from 0 (no
faster than in a random order) to 1 (the best order there is). *Extra loss*: ROC-AUC lost
beyond what losing 8 random reasons costs, with its 95% interval.
[docs/explanation-checks.md](docs/explanation-checks.md) explains each check and runs them on
any model; the simulated course and all intervals are in `outputs/report.md`.

- **The explanations describe their models well.** Taken away in the order SHAP gives, the
  reasons move the prediction almost as fast as in the best order. One list for everyone gets
  about halfway.
- **Whether a student would hear the same from another training set depends on the model.** The
  sparse GAM and logistic regression keep the main reason for 92% of the Open University
  students, XGBoost and LightGBM for about three in four, and they predict no better than the
  sparse GAM.
- **With few students nothing is stable.** On UCI (519 training students, so refits on 260)
  no model keeps the main reason for more than 76% of the students, and a student's ranking
  resembles the average student's more than its own after a refit.
- **The important reasons are needed**, except the scorecard's. On OULAD it predicts better
  without its four top reasons (ROC-AUC 0.769 against 0.740). Its search for features stepped
  from three straight to seven, and it may use at most six, so it was left with three.

**What are such checks worth?** On ten simulated courses, where the truth is known, each check
was compared with how right the explanations are, over 14 models (seven, hand-set and tuned):

| Check | Correlation with being right (Spearman) |
|---|---|
| Same direction after a refit | 0.71 [0.64, 0.77] |
| Same top reasons after a refit | 0.55 [0.43, 0.67] |
| Same ranking after a refit | 0.50 [0.35, 0.65] |
| Reasons taken away (deletion) | 0.48 [0.38, 0.59] |
| Same main reason after a refit | 0.48 [0.36, 0.60] |
| Reasons put back (insertion) | 0.48 [0.37, 0.58] |
| Sums of attributions (sensitivity-n) | 0.47 [0.32, 0.63] |
| Same ranking for an almost identical student | 0.35 [0.22, 0.48] |
| Same top reasons for an almost identical student | 0.33 [0.20, 0.45] |

- **They help, and none is proof.** All go together with being right: agreement after a refit
  at least as much as faithfulness, agreement for an almost identical student least. But the
  scorecard passes the deletion check (0.98) while its reasons are among the furthest from the
  truth (τ 0.40).
- **For one student, instability is a warning worth showing.** In all 14 models the students
  whose reasons change most after a refit are given a wrong one more often than those whose
  reasons hold still: 42% against 15% for LightGBM, 9% against 2% for the sparse GAM.

### How sure is each explanation?

Would another class have given a student the same reasons? Every model is fitted again on 20
random halves of its training students. The spread of a SHAP value over the refits gives its
95% range. A reason is *firm* when the range excludes zero: its direction holds up. The first
two columns are about the 600 test students, the rest about 5 simulated courses, where models
can be trained on any number of new classes and the truth is known.

| Model | Firm reasons | Refits with the same main reason | Range holds the average of new classes | Range holds the truth | Wrong, if firm | Wrong, if not |
|---|---|---|---|---|---|---|
| Sparse GAM | 100% | 80% | 92% | 50% | 2% | 1% |
| Logistic regression | 100% | 82% | 94% | 63% | 3% | – |
| EBM | 89% | 67% | 96% | 79% | 1% | 6% |
| Points scorecard | 62% | 66% | 90% | 49% | 1% | 17% |
| Random Forest | 93% | 70% | 90% | 14% | 4% | 18% |
| XGBoost | 66% | 56% | 93% | 89% | 4% | 16% |
| LightGBM | 33% | 50% | 96% | 96% | 3% | 15% |

- **The ranges keep their promise.** At a nominal 95%, they hold the average explanation of
  models trained on new classes 90–96% of the time.
- **They do not promise the truth.** The Random Forest is the clearest case: its ranges are
  narrow, and hold the true effect 14% of the time, because it understates every effect
  whichever students it learns from. A narrow range means "the data keep saying this", not
  "this is so".
- **Firm reasons are rarely wrong.** One of a student's top three reasons is wrong 1–4% of the
  time when it is firm. When it is not, it is wrong 15–18% of the time for the scorecard and the
  black boxes, and 6% for the EBM. The dashboard fades uncertain bars and the instructor report marks them.
- **The models differ in how much they are sure of.** Two thirds of the reasons LightGBM gives
  could as well point the other way; the sparse GAM's and logistic regression's all hold.

### Other ways to explain

| Model | Students a short rule explains | The rules hold for new students | Eight-leaf tree: same decision | Effect curves, distance from the truth | Following similar students, true gain |
|---|---|---|---|---|---|
| Sparse GAM | 91% | 97% | 84% (baseline 57%) | 0.13 | 14 [12, 15] |
| Logistic regression | 90% | 96% | 80% (baseline 55%) | 0.14 | 13 [12, 14] |
| EBM | 80% | 96% | 80% (baseline 59%) | 0.13 | 14 [13, 15] |
| Points scorecard | 92% | 98% | 88% (baseline 54%) | 0.24 | 12 [11, 13] |
| Random Forest | 38% | 98% | 80% (baseline 55%) | 0.16 | 13 [12, 14] |
| XGBoost | 26% | 98% | 77% (baseline 50%) | 0.21 | 12 [11, 13] |
| LightGBM | 36% | 99% | 76% (baseline 54%) | 0.22 | 11 [10, 12] |

A rule has at most three conditions, and decides at least 95% of the training students who
meet them the same way. The gain is the true rise in P(mastery), in points, when a flagged
student does as the successful ones among similar students did.

- **Models one can read can also be explained in a sentence.** Nine in ten predictions of the
  sparse GAM and logistic regression follow from three facts or fewer, against a quarter to four
  in ten for the black boxes. The rules hold for 96–99% of new students they apply to.
- **A small tree is a sketch.** Eight leaves give the same decision as the model for 76–88% of
  test students. It is shown with that number, never alone.
- **A good example is worth something.** Following it, a flagged student truly gains 11 to 14
  points. That is more than the advice XGBoost and LightGBM compute themselves truly gives
  (9 and 6 points), and less than the glass boxes' (20 to 22, scorecard aside), though the
  effort is not the same.

![How each model's prediction changes with each feature, next to the truth](docs/images/effect_curves.png)

Every model flattens the steep part of prerequisite mastery and misses how much high stress
hurts. The black boxes also bend the curve of device reliability, which has no effect of its
own.

**Two meanings of "unknown".** SHAP values here ask what the *model does* with a feature. One can
also ask what a feature *tells us* about the student, through everything it goes together with.
Each kind scored against its own truth (Kendall's τ, 30 students):

| Model | Right: what the model does | Right: what a feature tells us | Alike | Credit to device reliability |
|---|---|---|---|---|
| Sparse GAM | 0.72 [0.69, 0.75] | 0.73 [0.69, 0.77] | 0.71 | 0.0% / 2.3% |
| Logistic regression | 0.72 [0.69, 0.75] | 0.74 [0.70, 0.79] | 0.71 | 0.3% / 2.7% |
| EBM | 0.67 [0.61, 0.72] | 0.73 [0.69, 0.76] | 0.69 | 0.8% / 2.5% |
| Points scorecard | 0.30 [0.25, 0.36] | 0.41 [0.35, 0.48] | 0.73 | 0.0% / 1.6% |
| Random Forest | 0.51 [0.45, 0.56] | 0.55 [0.49, 0.61] | 0.68 | 2.5% / 3.0% |
| XGBoost | 0.38 [0.30, 0.47] | 0.48 [0.40, 0.56] | 0.65 | 5.0% / 5.0% |
| LightGBM | 0.35 [0.27, 0.43] | 0.47 [0.40, 0.53] | 0.57 | 5.1% / 4.7% |

The second kind is somewhat closer to its truth, most of all for the boosted trees, because
features that go together share the credit and errors even out. But it credits device
reliability, which does nothing by itself, in every model, even a sparse GAM that never looks at
it. So the dashboard uses the first kind: a student or an advisor asks what to change, and
replacing a feature that only *tells* something changes nothing.
[docs/explanation-methods.md](docs/explanation-methods.md) explains every method and runs them
on a small example.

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
`outputs/metrics/fairness.json` records the ones used next to each result.

Every gap, and every group's rates, has a 95% bootstrap interval. A model **passes** when it
clearly keeps all three rules and **fails** when it clearly breaks one. Otherwise it is
**undecided**: an interval holds the limit, so another group of students could change the
verdict. A gap cannot be negative and chance only widens it, so its interval leans upward.

The report is measured on the 600 audit students, which no other stage reads. In the current
run every model clearly fails on first-generation status (disparate impact 0.64–0.69), and
logistic regression and the EBM also on SES. The gaps built into the data (more stress, less
study time and weaker preparation for low-SES and first-generation students) carry through to
the predictions, glass boxes included.

The rest is undecided. On SES the other five models have disparate impact 0.70–0.82 with
intervals on both sides of 0.80. On gender, which affects nothing in the simulator, every
estimate passes but no interval clears all three limits. Across the 63 checks (seven models,
three groups, three rules) 15 are clear fails, 48 are undecided and none is a clear pass: 600
students can show that a model is unfair, but not that it is fair. The larger OULAD audit set
does settle some ([Real students](#real-students)).

### Who is harmed, and what would help?

Fairness rules say that groups are treated differently, not who suffers. `xai-ed equity` counts two
harms: **missed support** (at risk, not flagged) and a **needless flag** (on track, flagged).

- **At-risk high-SES students are missed more often** than low-SES ones: by 30 points for logistic
  regression, 25 for LightGBM and 26 for the EBM, more than chance explains.
- **First-generation students are flagged without need more often**, by 18 to 22 points in every model.
- **Most of that gap would remain with perfect knowledge.** Deciding with the *true* probabilities leaves
  15 and 16 points between SES thirds, because the groups are at risk at different rates.
- **"I cannot tell" is less reliable for some.** The conformal sets hold the true outcome 90% of the time
  over everyone, but for only 84–89% of at-risk high-SES students.

![What each remedy removes from the gap, and what it costs](docs/images/fairness_tradeoff.png)

A threshold per group, moved half way, takes the SES gap of logistic regression from 16 to 9 points at
almost no cost, but must know a student's group to decide. Reweighing takes it to 8 for one point more
harm, and need not know the group. Neither helps first-generation students much. **None is applied by
default**: which harm matters more is for the institution to decide, and to write down.

### Is the advice worth its effort, and who has to make it?

`xai-ed advice` searches for the least effort (in places in the class) that brings a student over the
threshold, counts what one habit does to others, and keeps only plans that 90% of refitted models agree
with. On five simulated courses of 1,000 test students each:

- **Advice for almost everyone.** It finds a plan for 89–97% of flagged students. The step-by-step
  search manages 10% for the scorecard, 53–60% for the tree ensembles and 93–100% for the rest.
- **More for the effort**, in every model but the scorecard: a true rise of 3.8 instead of 3.0 points per
  10 places for logistic regression, 3.9 instead of 3.1 for the EBM.
- **It holds for another class more often for tree models** (72% instead of 53% for the Random Forest), but
  **less often for logistic regression** (77% instead of 90%), whose step-by-step advice asks for more
  than it needs.
- **Low-SES students are asked for 1.5 to 1.9 times as much** as high-SES ones. When the institution
  first lends devices, tutors and eases deadlines, 27–54% of that gap goes away.

### What do the models give away?

An attacker who asks "was this student in the training data?" does hardly better than guessing against
the glass boxes (ROC-AUC 0.52–0.53), and better against XGBoost and LightGBM (0.61) and the Random Forest
(0.67). Differential privacy costs logistic regression little at ε = 5 (0.776 instead of 0.783).

### Web app

Your access key decides which area opens. Without a key file you are an administrator and can switch. It
can be used with a keyboard alone, is labelled for screen readers and follows your light or dark theme;
the student's page is made for a phone, the others for a laptop or a tablet. An automated check for WCAG
2.1 AA (axe) finds nothing on any page. Nobody who uses a screen reader has tested it yet.

| Area | Contents |
|------|----------|
| What is this? | For somebody who has never seen it: what it does, one invented student from estimate to decision, and the words on the other pages. A demonstration opens with it; elsewhere staff find it at the top right |
| Advisor | Today's queue as tabs; for the open student why, what the school can do first and what is left for the student; the decision beside it, never chosen beforehand, with a reason when it goes against the model. The full record, week by week and with another plan to try. Objections to answer. A class list from a CSV, not saved |
| Student | Next steps in plain words, in English, Spanish or French; where the school can help; what it is based on; a box to say what does not fit, and the answer. No score, label, rank or comparison, and nothing about stress; a device only as something the school can lend |
| Equity | Who is harmed and how surely; what each remedy costs; whose effort the plans ask for; checks of new classes; how often advisors say no, and why. Groups only, and none too small |
| Research | Each student through every lens; the models side by side with intervals, calibration, ROC and what a threshold does; harms and remedies; checks of the explanations; where the numbers come from. Tables export as CSV |

Words come first and exact numbers are one click away. When the model cannot decide, the page says so and
suggests nothing. Every staff page says that the students are simulated.

| An advisor's day | What the same student reads |
|---|---|
| ![The advisor's queue as tabs, one student's reasons and plan, and the decision beside them](docs/images/app-caseload.png) | ![The student's page on a phone: next steps, what the school can do, and a box to object](docs/images/app-student.png) |

### Dashboard (16 pages)

The Streamlit dashboard came first. It still works, and has the research pages the web app does not.

What you see depends on your role: from your access key or, without a key file, from *View as* in the
sidebar. Students see My Page; advisors the Caseload and the pages about one student; equity officers the
Equity Monitor and the results by group; researchers all the others. It follows your light or dark theme.

Each page is its own module in `ui/pages/` with its own URL. The model and student chosen
in the sidebar stay selected as you move between pages, and every page reads models,
data and stored explanations through the same verified service as the API.

| Page | Contents |
|------|----------|
| Home | Project abstract, architecture, quick metrics |
| Student Overview | Student picked by ID, "flagged for support" badge, calibrated probability, a "refer to an advisor" warning when the model cannot decide, student-friendly explanation, the student's weeks up to the prediction week, which records were not completed |
| SHAP Explanations | Global SHAP and LIME, full 10-feature local SHAP with each value's range and the uncertain reasons faded, how often refitted models agree on the main reason, the reasons in three groups, LIME for the selected student, how far to trust this model's explanations, whether SHAP and LIME agree about this student |
| Counterfactual | Smallest set of behaviour changes that reaches the threshold, and what this model's advice has truly been worth |
| What-If Simulator | 10 sliders with live prediction; a value that can go unrecorded has a "recorded" box, so you can see what a missing survey or quiz does |
| Model Comparison | At-risk metrics with 95% intervals, DeLong and McNemar tests (Holm-adjusted), the best glass box against the best black box and the points scorecard, each model's refer band and coverage, what tuning promised and delivered, how early each model can predict (ROC-AUC by week with intervals, against the true ceiling), what missing records cost each model, every policy's operating point, a what-if panel for costs and capacity, ROC, calibration and decision curves |
| Leaderboard | Every model on the simulated course and on each public dataset that has been fetched, with intervals; the best glass box against the best black box; how much waiting helps; what "at risk" means in each dataset, with its licence and citation |
| Fairness Analysis | Gender / first-gen / SES group metrics on the audit students with 95% intervals; each rule passes, fails or is undecided |
| Explanation Quality | Are the reasons right and does the advice work, against the simulator's truth, with hand-set or tuned hyperparameters; the best glass box against the best black box; SHAP or LIME; whether each model finds the true interaction |
| Explanation Checks | For the simulated course and each public dataset: would other training students have given the same reasons, do the reasons drive the prediction, does the model need them; and how well each check goes together with being right |
| Other Explanations | For the student: a short rule that decides the prediction, what similar students who succeeded did, which features matter together. For the model: effect curves next to the truth, a small tree with its fidelity, what the model uses against what a feature tells us |
| Research Metrics | CV stability, Brier decomposition, SHAP–LIME agreement (ranking, top 3 and direction, joined on `student_id`), counterfactual flip rates by tier |
| Instructor Report | Technical report with the week the data was recorded, the conformal set, the range of each top factor and which are uncertain, structural factors and a recommended action (an advisor first when the model cannot decide), downloadable JSON with the full SHAP vector |
| Caseload | Whom to see first, by need or by effort, within today's capacity; a brief, the support to offer and plans per student; the decision with a reason; objections to answer; predictions for an uploaded class list |
| My Page | For a student: strengths and next steps in plain words, in English, Spanish or French, without a score; what it is based on; a form to object, and the answer; PDF |
| Equity Monitor | Who is missed or flagged without need, what each remedy would cost, whose effort the advice asks for, checks of new classes, how often advisors overrule the model |

An advisor's day, and what the same student reads (simulated students):

| Caseload | My Page |
|---|---|
| ![The caseload: whom to see first, the next step and the support to offer](docs/images/dashboard-caseload.png) | ![The student's page: a strength, next steps, and a form to object](docs/images/dashboard-student-page.png) |

![The Equity Monitor: who is missed and who is flagged without need, on simulated and on real students](docs/images/dashboard-equity-monitor.png)

The other `dashboard-*.png` files in `docs/images/` were taken before Phase 0 and show results that have
since been corrected.

---

## API Endpoints

Every address below also starts with `/v1`, which is the one to use; those without it will go in version 5.
With a key file set, each call needs a key whose role allows it.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check, model list, any model that failed to load and why, endpoint index |
| GET | `/models/metrics` | All model metrics on the test set, with the 95% intervals saved by the evaluate stage, and how they change with the prediction week |
| GET | `/models/{name}/manifest` | Provenance of a trained model: hashes, commit, settings, library versions |
| POST | `/predict` | Calibrated P(mastery), threshold, flag, risk tier and conformal set (refer to a human?) |
| POST | `/explain/shap` | Exact SHAP explanation, computed live |
| POST | `/explain/counterfactual` | Minimal edits to reach the threshold |
| POST | `/explain/lime` | LIME local explanation (students with every value recorded) |
| GET | `/leaderboard` | Every model on the simulated course and on the public datasets that have been fetched, and what each dataset is |
| GET | `/explanation-quality` | Every model's explanations and advice against the simulator's truth; 404 when the data has no known truth |
| GET | `/explanation-checks` | Every model's explanations checked without a known truth, on every dataset: faithful, stable, needed; and what the checks are worth; 404 when the stage has not run |
| GET | `/explanation-confidence` | How firm every model's explanations are, and whether the ranges hold what they promise; 404 when the stage has not run |
| GET | `/explanation-methods` | Rules, the small tree, effect curves and related features for every model, each tested; 404 when the stage has not run |
| POST | `/explain/rule` | The few facts that decide a student's prediction, with precision and coverage |
| POST | `/explain/similar` | What similar students who succeeded did, as medians of groups |
| POST | `/explain/interactions` | Exact Shapley interaction values: which pairs of features matter together |
| POST | `/fairness` | Group-level fairness analysis on the audit students, with 95% intervals |
| POST | `/models/compare` | DeLong's ROC-AUC test and McNemar's test at a matched flag rate |
| POST | `/v1/batch`, `/v1/batch/csv` | Predictions for a class; rows that cannot be used come back with the reason |
| POST, GET | `/v1/jobs/lime`, `/v1/jobs/{id}` | LIME in the background |
| GET | `/v1/me` | Whose key this is, the models in use, and whether the students are simulated |
| GET | `/v1/caseload`, `/v1/queue` | Whom to see first; the queue keeps those already decided, with the decision |
| GET | `/v1/students/{id}`, `/narrative`, `/advice`, `/report.pdf` | One student: everything, in sentences, in plans, on paper |
| GET | `/v1/students/{id}/page` | What the student sees, without a score |
| POST | `/v1/students/{id}/what-if` | The estimate if some habits changed; saves nothing |
| GET | `/v1/flagged`, `/v1/models/{name}/curves` | For research: the flagged students with their groups; calibration, ROC and every threshold |
| GET | `/v1/decisions/groups`, `/v1/advice/effort` | How often advisors said no, and what the plans ask, by group |
| POST | `/v1/decisions`, `/v1/students/{id}/contest`, `/v1/contests/{id}/answer` | Overrule, object, answer |
| GET | `/v1/equity`, `/advice-quality`, `/privacy`, `/oversight`, `/monitoring`, `/class/report.pdf` | Results by group; nobody is named |
| GET | `/healthz`, `/readyz`, `/metrics` | Alive, ready, Prometheus metrics |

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
`top_features`, `top_contributions`, `groups` (the values added up over what the student does,
knows and lives with) and `student_explanation`. With the `student_id` of a test student and
their recorded features, `confidence` holds each value's margin, whether its direction is firm,
and how often refitted models agree on the main reason; otherwise it is `null`. A legacy `student_index`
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
trained four ways on records with gaps). Since 3.5.0, `POST /fairness` is measured on the
audit students and says so in `evaluated_on`, and `GET /models/metrics` returns `nested_cv`
(hand-set against tuned hyperparameters). Since 3.6.0, `GET /leaderboard` returns the models on
every dataset, and `POST /fairness` returns `confidence_intervals` for the gaps and
`group_intervals` for each group's rates.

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

This is the simple search, kept for comparison. The Caseload, the student page and the first part of the
Counterfactual page use the least-effort search of `xai_ed.recourse`
([results](#is-the-advice-worth-its-effort-and-who-has-to-make-it)).

A counterfactual says what would change the *model's* mind. What it would do for the student is
measured separately: see [Are the explanations right?](#are-the-explanations-right)

---

## Notebooks

| Notebook | Contents |
|----------|----------|
| `01_data_exploration.ipynb` | Feature distributions by class, correlation heatmap, equity gaps, feature–mastery correlations, the true outcome model, scenarios, weekly records by outcome and how much each week reveals, who has missing records and how skipped quizzes flatter the quiz average |
| `02_model_comparison.ipynb` | Calibrated models, at-risk metrics with bootstrap intervals, repeated 5-fold CV, whether tuning is worth it, ROC + at-risk precision–recall + calibration curves, DeLong and matched McNemar tests with Holm correction, decision policies, capacity metrics and decision curves, the truth comparison, glass box against black box, conformal sets and referrals by confidence level, how early each model can predict, what missing records cost, the models on real students, learning curves |
| `03_xai_deep_dive.ipynb` | SHAP global/local (with additivity check), SHAP–LIME agreement by `student_id`, counterfactual flip rates by tier, one student's explanation next to the truth and every model's explanations and advice scored against it, fairness on all 3 axes for the audit students, with intervals |
| `04_case_studies.ipynb` | Four students chosen by rule (strong, near the threshold, elevated risk, high risk): profiles, SHAP, counterfactuals, student and instructor text, radar chart |

Rendered copies with every output are in [`docs/notebooks/`](docs/notebooks/). The
sources in `notebooks/` are committed without outputs (a pre-commit hook strips them), so
diffs show code changes only.

---

## Test Suite

1,143 tests across 52 modules, up to ten minutes with coverage (96%). CI fails below 85%.
XGBoost, LightGBM and EBM cases are left out automatically when those libraries cannot load.

| File | Tests | Coverage |
|------|------:|----------|
| `test_translator.py` | 69 | Student text never mentions stress/device, numbers or blaming words; instructor report routes structural factors; tiers agree with the flag |
| `test_translator_golden.py` | 6 | Student and instructor texts for three risk profiles match the files in `tests/golden/` word for word |
| `test_foundation.py` | 30 | Settings from the environment, hyperparameters reaching the classifier, logging, manifests and tamper detection, the service layer, byte-identical metrics, each pipeline stage, a warning when a kept dataset is not what the settings generate, the CLI |
| `test_api.py` | 48 | Every documented endpoint returns 2xx; prediction fields agree; SHAP adds up to the returned probability; saved intervals bracket live metrics; the truth comparison, the glass boxes, the conformal sets, the timeline, the missing-data comparison and nested cross-validation are served; the leaderboard covers every dataset; explanation quality and the explanation checks are served as written, or a 404 says why there is none; fairness is measured on the audit students, with intervals; each prediction's set agrees with the refer band; model comparison matches `metrics.json`; `null` accepted for record-based features and reported, a gap explained by SHAP and left alone by counterfactuals, LIME's 422 for a gap; 404/422 handling |
| `test_calibration.py` | 18 | Platt fit, threshold meets the at-risk recall target, mean P(mastery) = base rate, no class weights, held-out calibration (ECE), forests predicting in a fixed order |
| `test_explain.py` | 36 | Each model gets its exact explainer; SHAP adds up to the calibrated output for every model, stored SHAP equals live SHAP by ID, rows from another model are recomputed; interventional SHAP of the tree models equals brute force, also for students exactly on a split point |
| `test_agreement.py` | 6 | Kendall's τ equals SciPy's with and without ties; top-k and direction measures by hand; a feature without effect is no reason; bootstrap intervals |
| `test_groundtruth.py` | 14 | The truth scores full marks and noise scores nothing; units do not matter and directions do; advice from the true model keeps its promise and advice on a feature without effect delivers nothing; knock-on effects reach only the students who change; the true model has one interaction and a sum of curves none; the example in `docs/explanation-benchmark.md` runs and prints what it says |
| `test_quality.py` | 15 | Every model scored on every question with intervals that hold their estimate; finalists picked on prediction; identical results with any number of workers; skipped, and earlier results removed, when the truth is not known; the report section; the command line |
| `test_faithfulness.py` | 14 | An exact explanation scores 1, a random one 0 and a reversed one less; the greedy order is the best of all orders; columns that are one reason leave together; identical refits agree fully and unrelated ones not at all; a nudge leaves yes/no columns and gaps alone; the example in `docs/explanation-checks.md` runs and prints what it says |
| `test_explanation_checks.py` | 14 | Every model checked on every dataset with intervals that hold their estimate; refits on random halves without copies; the loss without the top reasons agrees with DeLong's test; identical results with any number of workers; the checks set against the truth on simulated courses; the report section; the command line |
| `test_confidence.py` | 11 | The spread over halves is the standard error of a mean; a model that never changes is certain; shares count every case once and are left out when too few; every test student has ranges, used only for the same model and features; ranges hold what they promise on simulated courses; same numbers with one worker or two |
| `test_coalitions.py` | 8 | Shapley values of a known game; exact values equal the simulator's truth and `ShapExplainer`; interactions add up and find only the true pair; conditional values match the closed form, keep the known values and stay in range |
| `test_effects.py` | 6 | Every feature in one group and groups that add up; curves of a sum are its terms; ALE ignores what the model says where nobody is; grids hold recorded values only |
| `test_rules.py` | 12 | Finds the rule a model uses, with one fact or two, and none for a coin flip; the rule applies to its student; a gap can be the reason; a tree imitates a tree; similar students are alike in what they cannot change, and never too few to hide among; the example in `docs/explanation-methods.md` runs |
| `test_counterfactual.py` | 17 | Controllable features (no stress or device), flip logic, bounds, delta consistency, step limits; a batch gives every student the advice they get alone; a budget of steps is never exceeded |
| `test_counterfactual_properties.py` | 8 | Hypothesis-generated students: edits stay in bounds, move each feature the allowed way and touch only controllable ones; P(mastery) never falls and steps are capped; the reported status agrees with the threshold and the edits reproduce the new probability |
| `test_inference.py` | 15 | Vectorized metrics equal scikit-learn on generated inputs with heavy ties; DeLong equals its O(m·n) definition; bootstrap intervals are reproducible, bracket the estimate and narrow with more students; exact McNemar; Holm on a worked example |
| `test_policy.py` | 15 | The cost threshold is the cheapest possible (brute force on generated cohorts); capacity and recall thresholds hit their targets; implied cost ratio; net benefit by its definition; each policy inside the calibrated model |
| `test_artifacts.py` | 31 | The written run: split, models and manifests, calibration, stored SHAP equal to live SHAP, LIME rows, fairness report on the audit students, nested cross-validation, intervals, policies and pairwise tests, each model against the true probabilities, the glass boxes' descriptions and plots, a head-to-head test whose champions were picked on training data, a scorecard whose points cut-off flags exactly the students the model flags, conformal sets rebuilt from the models and served unchanged by the API, a timeline that scores the trained models at the prediction week and weekly records that add up to each test student's features, a missing-data comparison that reuses the trained models, students with a gap whose SHAP adds up and who have no LIME rows, a leaderboard with every model and an interval on every number, explanation scores recomputed from the stored SHAP values, explanations checked on every dataset, portable metrics files |
| `test_fairness.py` | 15 | Binning, group metric keys, DI ratio range, SES auto-bin, known-gap detection; intervals that match resampling students one by one, leave the estimates alone and narrow with more students; when a model passes, fails or is undecided |
| `test_data_loader.py` | 13 | Stable IDs, split round-trip, stratification, three disjoint parts, an audit set taken from training and never from the test set, split files from before the audit set, students matched by ID when rows are shuffled, changed-data warning, unknown IDs, legacy CSVs |
| `test_glassbox.py` | 25 | Closed-form SHAP equals brute-force Shapley values (all 1,024 coalitions) for the GAM, the scorecard and the EBM with its pairwise terms; terms add up; refits are identical; the GAM drops a noise feature and recovers a U shape and a line; its penalty comes from cross-validation; the scorecard's points are whole numbers from 0 to 5, its cut points round, its features capped; settings and a missing InterpretML; the report's verdicts |
| `test_weekly.py` | 29 | Week 6 reproduces every feature exactly in every scenario; records in bounds, seeded and reproducible; the committed dataset unchanged; scrambling later weeks moves nothing at week *k*; features at week *k* by their definition; attempts only accumulate; each week reveals more; stress makes a fade more likely; the prediction-week settings; the data stage at an earlier week; a small timeline end to end; when no loss is significant; the report section; the week in the instructor report |
| `test_conformal.py` | 17 | The finite-sample quantile; each outcome covered at the level over 300 random calibration sets; a model that cannot rank refers almost everyone and a perfect one no one; sets follow the band, empty sets are referred; more confidence refers more; metrics by hand; settings; the instructor report's referral |
| `test_simulator.py` | 24 | The graph is acyclic and each equation sees only its parents; gender and device reliability have no direct effect; labels follow the true probability; true effects equal brute-force Shapley values and add up; the device loan changes only low-SES students and their descendants and never lowers anyone's chances; the new cohort shifts students, not mechanisms; a changed behaviour moves what it causes and nobody else |
| `test_data_gen.py` | 41 | Shape, ranges, target balance, SES and first-gen gaps and reproducibility in every scenario; the legacy scenario reproduces the first simulator byte for byte |
| `test_evaluate.py` | 12 | Metric keys/ranges incl. at-risk metrics, perfect model, CV structure, matched McNemar, DeLong + McNemar comparison, calibration |
| `test_dashboard.py` | 28 | Headless render of every page for each model and several students, with SHAP shown from the stored rows; the glass-box comparison, scorecard and refer bands on the Model Comparison page; a student the model cannot decide is referred on the overview and in the instructor report; a student's weeks and the models' timeline are shown; a student with a gap renders on every page, shown as "not recorded"; the tuning comparison; the fairness page says it measures the audit students; the leaderboard shows every dataset, or how to get one that is not here; explanation quality with hand-set and tuned models, the explanation checks on every dataset, and a note on how far to trust each explanation and each piece of advice |
| `test_tuning.py` | 38 | The corrected t-test is the ordinary one without overlap and widens with it; repeated CV keeps its first repeat; nested CV and repeated CV give the same numbers with one worker or two; every search space holds valid hyperparameters, and exposing them changed no default; searches are seeded, the hand-set hyperparameters win ties, and no search sees the part it is scored on; promised and delivered gains add up; the stage, its options and its report; scrambling everything recorded about the audit students moves no metric, comparison or tuning result, only the fairness report |
| `test_missing.py` | 39 | Only the four record-based features go missing, the survey's two together; seeded, inputs untouched; each record missing more often when its own value is worse, and gappy students more often at risk; skipped quizzes flatter the average, which is missing only when no quiz was taken; no missing data is the published dataset; complete data gives the same model bit for bit; flags only for features with gaps; every model predicts through gaps; SHAP keeps ten values and adds up; counterfactuals and LIME leave gaps alone; the texts ask for the record and never praise a gap; four strategies with reuse, tests and intervals; a stronger dependence changes who has a gap, not how many; harms by group on the same students, with changes that add up; the stage skips and cleans up |
| `test_datasets.py` | 33 | A valid table passes and every problem of a bad one is reported at once; demographics can never be features; your own adapter plugs in, and the example in `docs/datasets.md` runs; a download is kept only if its size and SHA-256 match, never overwrites and needs HTTPS; UCI grades appear only once they exist; changing everything recorded in OULAD after a week moves nothing the model sees at that week; OULAD features match a direct count; students who have left are not predicted; the command line |
| `test_benchmark.py` | 12 | The latest cohort is held out with nobody on both sides, and one person's rows share a fold; an interval on every metric; finalists picked on training data and compared by DeLong's test; the same students followed from week to week; identical results with any number of workers; a dataset that is not here is listed, not evaluated; the leaderboard in the report and its figure |
| `test_equity.py` | 13 | Harms and gaps by hand; the permutation test finds a planted gap and no other; reweighing removes the tie between group and outcome; the constrained classifier meets its limit; thresholds per group; proxies; sets checked within groups |
| `test_recourse.py` | 13 | The plan found is the cheapest of all; knock-on effects follow the graph; plans keep to what students can change and what students do; support first; robust plans convince the refits; effort and burden by hand |
| `test_oversight.py` | 7 | Overruling needs a reason; any change to a past line shows; objections stay open until answered; many writers at once lose nothing |
| `test_access.py` | 5 | Only hashes are stored; a revoked key stops working; students see only themselves; the request limit |
| `test_narrative.py` | 63 | Texts in three languages pass their own checks; every kind of planted mistake is caught, and so is every kind of omission; a refused text gets one second chance; students read no score, circumstance or label; a writer that fails or invents is replaced by the template |
| `test_casework.py` | 31 | Order and capacity of the caseload; class lists with every mistake named; no formula in an export; monitoring stays quiet about chance and notices a change; PDFs |
| `test_api_v1.py` | 30 | Every address with every role; batches, jobs, decisions and objections; request IDs, limits, audit; the old addresses still answer the same |
| `test_screens.py` | 31 | What each screen may show to whom; a student's page has no score and always says that it is an estimate; the day's list holds still while an advisor works; trying a plan agrees with the plan; small groups withheld; the web app is served with its security policy; simulated students are always called that |
| `test_people.py` | 17 | A session with an advisor has the students its tasks need, its own log and one key; the usability score and the stop rule; notes that the log contradicts are named; the language sheet holds every sentence a student can read; notes about people are never committed |
| `test_events.py` | 9 | An activity log adds up to the features, from xAPI and from Caliper; what a log cannot say stays empty; nothing after the prediction week is used; silent students stay in the list; voided and unusable statements |
| `test_study.py` | 26 | Each wrong case has right ones with the same estimate; the software's view and the truth only come when it is their turn; a preview never counts; conditions stay balanced; the analysis finds effects that are there, and false alarms are as rare as promised |
| `test_lti.py` | 54 | A launch lets in the right person once; forged, changed, old, repeated and borrowed statements are turned away, and so is anybody who is not listed; visits end; with this link set up nothing is open; the scripts of the trials with a real Moodle and Canvas write files that can be read |
| `test_responsible_report.py` | 6 | Equity, advice and privacy in the report; harms on public data; a stage switched off leaves no old result |
| `test_docs.py` | 49 | Every link and heading in the documentation exists; the reference pages say what the code says; the paper's numbers are those of the results; the power simulation finds nothing where there is nothing |
| `test_writer.py` | 34 | The language model's address must be safe and its key never shown; what is sent holds no name or ID; answers in odd shapes are read or refused; a slow, broken or silent server means the template |
| `test_texts.py` | 11 | The raters' sheets give nothing away; agreement equals Krippendorff's published examples; careless raters are named; ratings that cannot be read are listed |
| `test_demo.py` | 15 | A visitor can look at everything and try a plan, and nothing they send is kept; no real students in a demonstration; `make demo` says who has the port; `make` repeats nothing when a stage is switched off |
| `test_tutorials.py` | 3 | The code of every tutorial runs and prints what it says; every command it names exists |
| `test_release.py` | 7 | No release while the files disagree about the version; the package's page works on its own |

The web app has its own tests in `web/src` (`make web-check`): the decision is never chosen beforehand and
needs a reason against the model, a student meets no score or risk, each role stays in its area, what was
written survives a failed send, the study shows nothing before its turn, a course page's ticket is used once, and
axe finds no barrier on the main pages.

The API, dashboard and artifact tests first run the whole pipeline on a 600-student
dataset in a temporary folder, with records missing not at random, so they all meet
students with gaps. The explanation-quality tests share a second small run on complete
records, where the truth is known. `make verify` runs `test_artifacts.py` against your own run
instead, with the quality bars switched on. After an intended wording change,
`pytest tests/test_translator_golden.py --update-golden` rewrites the golden files; review
the diff before committing.

---

## Continuous Integration

| Workflow | When | What it does |
|----------|------|--------------|
| [`ci.yml`](.github/workflows/ci.yml) | Every push and pull request | Ruff and mypy; the tests with the 85% coverage gate on Ubuntu and macOS with Python 3.11 and 3.12; the four notebooks against a small run; the web app's types, tests and build; the Python package in an empty environment; a Docker build |
| [`nightly.yml`](.github/workflows/nightly.yml) | Every night, or by hand | The full pipeline twice from scratch, compared byte for byte; the artifact checks with quality bars; the run report as the job summary and the metrics and manifests as artifacts; the public demonstration, built and visited |
| [`docs.yml`](.github/workflows/docs.yml) | By hand | Publishes the documentation as a website |
| [`release.yml`](.github/workflows/release.yml) | By hand | Checks the version numbers, tries the package, then publishes the release, on PyPI too if you ask ([how](docs/releasing.md)) |
| [`trials.yml`](.github/workflows/trials.yml) | By hand | XAI-ED opened from two real versions of Moodle and from a Canvas built from its source, and texts written by three open language models ([what came out](docs/pilot/text-ratings.md#what-three-models-did)) |

Both install from `uv.lock` and fail if it is out of date with `pyproject.toml`.
`make install` also sets up the pre-commit hooks (ruff, formatting, notebook output
stripping, mypy), so most problems are caught before a commit.

---

## Technology Stack

| Layer | Library |
|-------|---------|
| ML models | scikit-learn, XGBoost ≥ 2.0, LightGBM ≥ 4.0, InterpretML (EBM) ≥ 0.7, Optuna ≥ 4.0 (tuning) |
| XAI | SHAP ≥ 0.51, LIME ≥ 0.2 |
| Web app | React 19, TypeScript, Vite; Bricolage Grotesque and DM Sans, served with the app |
| Dashboard | Streamlit (multipage), Plotly |
| API | FastAPI, Pydantic v2, uvicorn |
| Configuration | pydantic-settings (defaults, `.env`, environment, CLI) |
| Data | pandas ≥ 2.2, numpy ≥ 2.1, pyarrow (Parquet stores), pandera ≥ 0.24 (dataset schemas) |
| Statistics | NumPy and SciPy (Platt scaling, bootstrap, DeLong, exact McNemar, Holm) |
| Testing | pytest, Hypothesis, pytest-cov, nbmake, httpx; Vitest, Testing Library and axe for the web app |
| Tooling | uv (locked installs), ruff, mypy, pre-commit, nbstripout, Make |
| Delivery | Docker, Docker Compose, GitHub Actions |

---

## Future Work

What is missing mostly needs people, and is prepared: sessions with advisors
([guide](docs/pilot/usability-sessions.md), [texts](docs/pilot/materials.md)), native speakers for the
Spanish and French texts ([what to check](docs/pilot/language-review.md)), and the study of whether
explanations help advisors decide ([protocol](docs/study/protocol.md),
[ethics application](docs/study/ethics-application.md), and `make study` runs it). The link from a course page
[works from a real Moodle and a real Canvas](docs/operations.md#open-it-from-canvas-or-moodle), both newly
installed; no university has tried it with its own. A language model can word the texts. Three were tried, and
[people have to judge](docs/pilot/text-ratings.md) the texts of the best one before students read any. The
[first release and the demonstration](docs/releasing.md) are ready to be published. See
[ROADMAP.md](ROADMAP.md).
