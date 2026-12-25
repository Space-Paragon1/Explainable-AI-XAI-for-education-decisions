# Python

<!-- Written by scripts/reference.py from the code: change that, then run make reference -->

The modules you are most likely to import. The [tutorial](../tutorials/from-python.md) shows how they fit together. Before version 1.0, names may still change; the changelog says so when they do.

## xai_ed.groundtruth

A benchmark that knows the right answer.

On real students nobody knows why a student is at risk, so an explanation can be plausible and wrong. The simulator (`xai_ed.simulator`) knows: it returns each feature's true effect for every student, and what would have happened had they followed a piece of advice. This module scores any model, any explanation method and any recommendation against that, and depends on nothing else in the pipeline.

### Course

Simulated students, split into training and test, and everything true about them.

- `truth()`: Each feature's true effect for every test student, in log-odds of mastery.
- `outcome(edited)`: The true P(mastery) of the test students after changes to their features.

### make_course

```python
make_course(
    n_train: int = 1800,
    n_test: int = 600,
    seed: int = 0,
    scenario: str = 'baseline',
) -> Course
```

A fresh simulated course: the same arguments always give the same students.

### score_explanations

```python
score_explanations(
    attributions: Any,
    truth: pd.DataFrame,
    k: int = 3,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]
```

Score (students × features) attributions, columns in the order of `truth`.

### local_scores

```python
local_scores(phi: np.ndarray, true: np.ndarray, k: int) -> dict[str, np.ndarray]
```

The four local measures of `score_explanations`, per student.

### recommendation_outcomes

```python
recommendation_outcomes(
    course: Course,
    edited: pd.DataFrame,
    before: np.ndarray,
    after: np.ndarray,
    steps: np.ndarray,
    cfg: CounterfactualConfig | None = None,
    seed: int = 0,
) -> pd.DataFrame
```

What each piece of advice was worth, per test student, in P(mastery).

### score_recommendations

```python
score_recommendations(
    outcomes: pd.DataFrame,
    threshold: float,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]
```

Summary of `recommendation_outcomes` over the flagged students (those the model puts below `threshold`) with bootstrap intervals.

### interaction_strengths

```python
interaction_strengths(
    output: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    background: pd.DataFrame,
    chunk_rows: int = 200000,
) -> pd.DataFrame
```

How strongly `output` (a model's log-odds) makes each pair of features interact.

### score_interactions

```python
score_interactions(strengths: pd.DataFrame, top: int = 3) -> dict[str, Any]
```

Where the true pair stands among a model's interactions: its rank (None when the model has none, or gives it exactly zero), its share of their total strength, and the model's `top` strongest pairs.

### true_interaction_strength

```python
true_interaction_strength(X: pd.DataFrame, background: pd.DataFrame) -> dict[str, Any]
```

The simulator's own interactions, measured the same way: one pair, all the strength.

## xai_ed.service

One read-side service for the API and the dashboard.

Both front ends used to carry their own copies of "load the models, load the split, build an explainer, look up a stored SHAP row". `XaiService` owns all of that:

### ModelNotFoundError

The requested model has not been trained, or its file failed verification.

### DataNotLoadedError

The dataset or the stored split is missing.

### SplitData

The stored split, indexed by student_id. `audit_df` is for fairness only.

### XaiService

Cached, read-only access to a set of XAI-ED artifacts.

- `models()`: Every trained model whose file passes verification, by name.
- `data()`: The stored split, or None when the dataset has not been generated.
- `matched_flag_rate()`: The share of students each model flags when models are compared at one operating point: `settings.matched_flag_rate`, or else the share of at-risk students in the training data (so the test set does not choose it).
- `metrics()`: `metrics/metrics.json` written by the evaluate stage, or {}.
- `timeline()`: `metrics/timeline.json` written by the timeline stage, or {}.
- `missing_data()`: `metrics/missing.json` written by the missing-data stage, or {}.
- `nested_cv()`: `metrics/nested_cv.json` written by the nested stage, or {}.
- `explanation_quality()`: `metrics/explanation_quality.json` written by the quality stage, or {}.
- `explanation_checks()`: `metrics/explanation_checks.json` written by the checks stage, or {}.
- `explanation_confidence()`: `metrics/explanation_confidence.json` written by the confidence stage, or {}.
- `explanation_methods()`: `metrics/explanation_methods.json` written by the methods stage, or {}.
- `equity()`: `metrics/equity.json` written by the equity stage, or {}.
- `advice()`: `metrics/advice.json` written by the advice stage, or {}.
- `privacy()`: `metrics/privacy.json` written by the privacy stage, or {}.
- `student_advice(model_name, student_id)`: The least-effort advice stored for a flagged test student, or None: not flagged, not a test student, or the stage has not run for this model as it is now.
- `all_advice(model_name)`: The stored advice by student ID; {} when it was made for another model or threshold.
- `benchmarks()`: `metrics/benchmarks.json` written by the benchmark stage, or {}.
- `leaderboard()`: Every dataset's board, the simulated course first (`xai_ed.benchmark`).
- `weekly(student_id)`: A student's weekly records up to the prediction week, or None when there are none (the legacy simulator) or they do not add up to the dataset.
- `weekly_typical()`: Every week's medians over all the students, up to the prediction week.
- `fairness_report()`: `metrics/fairness.json` written by the fairness stage, or {}.
- `shap_explainer(name)`: Exact SHAP explainer for a model (raises ValueError if SHAP cannot explain it).
- `lime_explainer()`: LIME explainer whose sampling statistics come from the training split.
- `student_shap(name, student_id, x_row)`: Full SHAP vector for one student: the stored row for `student_id` when it was produced by this model, else computed live. Returns (values, base_value, source).
- `student_confidence(name, student_id, x_row)`: How sure the student's SHAP values are (`xai_ed.confidence`), for a test student with their recorded features; None for anyone else, whom no refit has explained.
- `student_rule(name, x_row)`: The short rule that decides this student's prediction (`xai_ed.rules`).
- `student_peers(x_row)`: What similar training students who succeeded did (`xai_ed.rules`).
- `student_interactions(name, x_row)`: Shapley interaction values (features × features) against a few background students: a pair's effect is split between its two cells (`xai_ed.coalitions`).
- `student_lime(name, student_id, p_mastery)`: Stored LIME weights for one student, or None if absent or from another model.
- `with_support(x)`: The students once the institution has done its part (`xai_ed.recourse.support`).
- `with_changes(x, changes)`: The students after `changes` to their habits, and what those lead to.
- `conformal(name)`: The model's conformal rule at `settings.conformal_alpha`, from its out-of-fold training predictions; None for a (legacy) model without them.
- `prediction(name, X)`: Calibrated probability, threshold and decision for the first row of `X`, with the conformal prediction set and whether to refer the student to a human. `missing_features` lists the values not recorded (NaN); `missing_note` warns when the model never saw one of them missing in training, so it has no flag for it and treats the student as typical there.

## xai_ed.intake

Read a class list from a CSV file, and say exactly what is wrong with it.

A row is used only when every value in it is one the models know how to read: known columns, numbers within their range, IDs that are present and unique. Values from records that can be missing (`MISSING_RECORDS`) may be left empty. Nothing is repaired silently: every row left out comes back with its line number, column and reason.

### IntakeError

The file as a whole cannot be used; the message says why.

### Intake

The usable students (features indexed by ID) and the problems with the others.

### read_students

```python
read_students(source: str | Path | bytes) -> Intake
```

Check a CSV (a path or the file's bytes) row by row.

### safe_csv

```python
safe_csv(df: pd.DataFrame, **kwargs: Any) -> str
```

CSV text in which no cell can run as a formula when opened in a spreadsheet.

## xai_ed.casework

What the API and the dashboard need to work with students, in one place.

`Casework` puts the read-only artifacts (`XaiService`) together with what people add to them: decisions and contests (`xai_ed.oversight`), monitoring checks (`xai_ed.monitoring`) and access keys (`xai_ed.access`). Everything it writes is append-only and lies under `outputs/oversight`, `outputs/monitoring` and `outputs/audit`.

### UnknownStudentError

No test student has this ID.

### Casework

Students, the people who work with them, and the record of what they decided.

- `caller(key)`: Who holds `key`, their own or the one for a visit from a learning platform.
- `student(student_id)`: A test student's recorded features, as one row.
- `knows(student_id)`: Is this a student of the class?
- `facts(model, student_id, audience)`: What may be said about a student to this audience.
- `narrative(model, student_id, audience, language)`: The student's explanation in sentences, checked against the facts. A writer words the same facts once: a student who opens the page again reads the same text.
- `student_page(model, student_id, audience, language)`: The student's page as a PDF.
- `groups()`: The demographic groups of the test students, with the training students' SES thirds.
- `caseload(model, order, capacity)`: The students of the test class who need attention, most pressing first.
- `class_page(model)`: The test class as a PDF, naming nobody.
- `score(model, intake)`: The prediction for every usable row of a class list.
- `check(model, X_new, label, y_new, groups)`: Compare a new class with the training students, and keep the result.
- `check_file(model, path, label)`: `check` for a CSV, whose outcome and group columns are used when it has them.
- `checks(model)`: Every monitoring check so far, oldest first.
- `audit(fields)`: One line per request: who asked for what, and when. Never the answer.

## xai_ed.narrative

An explanation in plain sentences that says nothing the model did not.

`Facts` holds everything a text may use: which factors raise or lower the estimate, the actions the advice suggests and the support on offer. `template` turns them into sentences in English, Spanish or French. Somebody else can word them instead: a language model (`xai_ed.writer`) or your own function (`XAI_ED_NARRATIVE_WRITER`). It has to say per sentence which factor it is about and in which direction. `problems` compares that, and the words themselves, with the facts, and `gaps` looks for what was left out or added. A writer may correct itself once; then the template is used. The first and the last sentence are always the template's: whether a student is flagged, and that this is an estimate, is not reworded.

### WriterError

The writer gave no usable text; the message says why, and holds nothing about anybody.

### Facts

All a text about one student may say. No ID, no group, nothing else to leak.

### Narrative

The sentences, where they came from, and what was wrong with a rejected text.

### gather

```python
gather(
    values: Mapping[str, Any],
    shap: Sequence[float] | np.ndarray,
    flagged: bool,
    audience: Audience,
    advice: Mapping[str, Any] | None = None,
    margin: Sequence[float] | np.ndarray | None = None,
    probability: float | None = None,
    threshold: float | None = None,
    top_k: int = 3,
) -> Facts
```

The facts for one student. Students hear nothing about circumstances they did not choose, nor any number for how likely they are to succeed. A value that was not recorded is not praised, nor is one the plan asks them to change. `advice` is an entry of the advice stage (`XaiService.student_advice`).

### template

```python
template(facts: Facts, audience: Audience, language: str = 'en') -> list[dict[str, Any]]
```

The facts in fixed sentences, each with the factor and direction it is about.

### named

```python
named(text: str) -> set[str]
```

The factors a text mentions, by the words that give them away.

### says_how_high

```python
says_how_high(text: str, feature: str) -> bool
```

Whether a text calls the factor itself low or high, as in “their stress is lower”, or the earlier topics mastered.

### offers

```python
offers(text: str) -> set[str]
```

The kinds of support a text mentions.

### reading_grade

```python
reading_grade(text: str) -> float
```

Flesch–Kincaid grade level (years of schooling) of an English text.

### problems

```python
problems(
    claims: Sequence[Mapping[str, Any]],
    facts: Facts,
    audience: Audience,
    language: str = 'en',
) -> list[str]
```

Everything in a text that the facts do not carry; empty when it is faithful.

### gaps

```python
gaps(claims: Sequence[Mapping[str, Any]], facts: Facts, audience: Audience) -> list[str]
```

What a writer left out or added; empty when the text says all it has to and no more.

### load_writer

```python
load_writer(path: str | None) -> Writer | None
```

The function named by `module:function`, or None.

### request_for

```python
request_for(facts: Facts, audience: Audience, language: str) -> dict[str, Any]
```

What a writer is given: the facts, the rules, and an example in the agreed form.

### narrate

```python
narrate(
    facts: Facts,
    audience: Audience,
    language: str = 'en',
    writer: Writer | None = None,
    tries: int = 2,
) -> Narrative
```

The writer's text when it is faithful to the facts, else the template. A writer whose text is refused is asked again with `previous` and `problems` added to the request.

### corruptions

```python
corruptions(
    claims: Sequence[Mapping[str, Any]],
    facts: Facts,
    language: str,
    rng: np.random.Generator,
) -> dict[str, list[dict[str, Any]]]
```

One text with one mistake each, of the kinds a writer makes: to measure what the checks catch. A kind that this student's facts have no room for is left out.

## xai_ed.writer

A language model words the texts, behind any server that speaks the common chat format.

Most servers for language models answer `POST {url}/chat/completions`, among them those that run a model on your own computer, so no company is built in. The model gets the facts of one student without ID, group or name, and words them. It decides nothing: `xai_ed.narrative` checks every sentence and uses its own when one is wrong.

### check_address

```python
check_address(url: str) -> str
```

The address without a final slash. Facts and keys travel encrypted, or stay in the house.

### answer_format

```python
answer_format(features: list[str]) -> dict[str, Any]
```

The form of the answer, for servers that can hold a model to one.

### factors

```python
factors(facts: Mapping[str, Any]) -> set[str]
```

Every factor the facts are about.

### messages

```python
messages(request: Mapping[str, Any]) -> list[dict[str, str]]
```

The request of `narrative.request_for` as a conversation, with its last try if any.

### read_answer

```python
read_answer(content: Any) -> list[dict[str, Any]]
```

The sentences in a model's answer, without the wrapping some models put around it.

### ModelWriter

A `Writer` that asks a language model. Safe to share between threads.

### writer_from

```python
writer_from(settings: Settings) -> Writer | None
```

The writer the settings name: a language model, your own function, or None.

## xai_ed.counterfactual

Small changes to a student's behaviour that would change the prediction.

`greedy_search` climbs any score one step at a time, for many students at once. `generate_counterfactuals` points it at a model, stopping when the prediction reaches the on-track threshold; `generate_counterfactual` is the same for one student, as a readable dict. `xai_ed.groundtruth` points it at the simulator's true probability, to know the best advice there was to give.

### SearchResult

What `greedy_search` did for each student (rows in the order of the input).

### step

```python
step(values: np.ndarray, feature: str, cfg: CounterfactualConfig) -> np.ndarray
```

`values` of `feature` one step along, within its bounds. Rounded here, before any score is computed, so that the reported changes reproduce the reported score exactly (a tree ensemble can jump when a value is rounded across one of its splits).

### greedy_search

```python
greedy_search(
    score: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    cfg: CounterfactualConfig | None = None,
    threshold: float | None = None,
    budget: np.ndarray | None = None,
) -> SearchResult
```

Greedy hill-climbing for every row of X: at each step, try one step of every feature in `cfg.step_sizes` and keep the one that raises `score` most.

### generate_counterfactuals

```python
generate_counterfactuals(
    model: Any,
    X: pd.DataFrame,
    cfg: CounterfactualConfig | None = None,
) -> SearchResult
```

For every flagged student in X, the changes that take the model's calibrated P(mastery) to its decision threshold, or as near as single steps can get. Students already on track are returned unchanged.

### generate_counterfactual

```python
generate_counterfactual(
    model_pipeline,
    x_row: pd.Series,
    cfg: CounterfactualConfig | None = None,
) -> dict
```

Generate a small counterfactual explanation for one student.

## xai_ed.conformal

Prediction sets with a coverage guarantee, and when to refer to a human.

A calibrated probability says how likely mastery is. A conformal prediction set adds how sure the model can be about each student. At level 1 − α the set holds every outcome the model cannot rule out:

### conformal_quantile

```python
conformal_quantile(scores: Any, alpha: float) -> float
```

The ⌈(n + 1)(1 − α)⌉-th smallest score: an outcome whose score is at most this is kept in the set. Infinite when there are too few scores to reach the level.

### ConformalRule

Class-conditional conformal sets for one model at level 1 − `alpha`.

- `contains(p)`: (at-risk in the set, on-track in the set) for each probability in `p`.
- `refer(p)`: True where the set is not a single outcome.
- `for_student(p)`: One student's set and referral, as the API and the reports show them.
- `to_dict()`: JSON-ready: an infinite quantile (the outcome is always kept) becomes None.

### fit_conformal

```python
fit_conformal(p_mastery: Any, y: Any, alpha: float) -> ConformalRule
```

Calibrate class-conditional sets on held-out probabilities and labels (1 = on track).

### conformal_rule

```python
conformal_rule(model: Any, alpha: float) -> ConformalRule
```

The rule for a `CalibratedModel`, from its out-of-fold training predictions.

### set_metrics

```python
set_metrics(y: Any, p: Any, rule: ConformalRule) -> dict[str, float]
```

How the sets behave on labelled students: coverage overall and per outcome, the share referred (set not a single outcome), and how often a single-outcome set is right.

### coverage_curve

```python
coverage_curve(
    model: Any,
    y: Any,
    p: Any,
    alphas: Sequence[float],
) -> list[dict[str, Any]]
```

For each α: the band, the share referred and the coverage per outcome on (y, p).

## xai_ed.fairness

Group-level fairness analysis for XAI-ED.

Computes standard algorithmic fairness metrics across demographic subgroups: - Equal Opportunity (True Positive Rate parity) - Demographic Parity (Positive Prediction Rate parity) - Predictive Parity (Precision parity) - Disparate Impact Ratio (80% rule)

### compute_fairness_metrics

```python
compute_fairness_metrics(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    demographic_df: pd.DataFrame,
    group_col: str,
    tolerances: FairnessTolerances | None = None,
    n_boot: int = 0,
    level: float = 0.95,
    seed: int = 0,
) -> dict
```

Compute group-level fairness metrics for one demographic axis.

### group_fairness

```python
group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups_by: pd.Series,
    group_col: str,
    *,
    continuous: bool = False,
    tolerances: FairnessTolerances | None = None,
    n_boot: int = 0,
    level: float = 0.95,
    seed: int = 0,
) -> dict
```

`compute_fairness_metrics` from predictions already made: `y_pred` is 1 for on track and 0 for flagged, and `groups_by` gives each student's group, or a number to cut into thirds when `continuous`.

### undecided

```python
undecided(result: dict) -> list[str]
```

The pass rules a result can neither pass nor fail with confidence: those whose interval holds the tolerance itself, or lies on the other side of it from the estimate (chance widens a gap, so an interval can sit above it). Empty without intervals.

### verdict

```python
verdict(result: dict) -> str
```

All three rules together: "fail" when one is clearly broken, "pass" when all are clearly kept, otherwise "undecided". Without intervals the estimates decide.

## xai_ed.explanation_checks

Do explanations hold up where nobody knows the truth? The checks stage.

Runs the measures of `xai_ed.faithfulness` on every model and every dataset, real students included → metrics/explanation_checks.json and figures/explanation_checks.png.

### CheckedDataset

A dataset with its split (or its folds), and the columns that belong together.

### benchmark_data

```python
benchmark_data(cfg: Settings) -> dict[str, CheckedDataset]
```

Every downloaded benchmark dataset at its last prediction point, split as there.

### half_of

```python
half_of(n: int, seed: int, number: int) -> np.ndarray
```

A random half of the training students, the same for every model.

### check_dataset

```python
check_dataset(
    data: CheckedDataset,
    names: Sequence[ModelName],
    cfg: Settings,
) -> dict[str, Any]
```

Every check for every model on one dataset.

### check_validity

```python
check_validity(
    names: Sequence[ModelName],
    cfg: Settings,
    seeds: Sequence[int],
    n_train: int,
    n_test: int,
    tuned: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None
```

Run the checks on simulated courses and compare them with the truth there.

### run_checks

```python
run_checks(
    cfg: Settings,
    datasets: Mapping[str, CheckedDataset],
    course_size: tuple[int, int],
    tuned: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]
```

Every check on `datasets`, and what the checks are worth, measured on simulated courses of `course_size` (training, test) students.

### plot_checks

```python
plot_checks(result: dict[str, Any], path: Path) -> Path
```

One panel per dataset, one line per model. A filled marker: how alike a student's ranking of the reasons is after a refit. A hollow one: how alike every student's ranking is to the average one. Stable and hollow far to the left is what one hopes for: reasons that hold still and are about the student.

## xai_ed.datasets

The data XAI-ED can be run on, behind one interface.

### DatasetAdapter

A dataset that can be plugged in: its spec, and `read`, which takes the folder holding the source files and returns one table per prediction point, keyed by the point's key.

### DatasetError

A dataset that does not match its declared format.

### Demographic

One audit axis. `values` are its groups; None for a number, cut into thirds.

### Feature

One model input: numeric, with the range it must stay in.

### PredictionPoint

A moment at which a prediction is made, and the features known by then.

### SourceFile

A file `xai-ed fetch` downloads, checked against its SHA-256.

### StudentTable

A validated table at one prediction point, indexed by `student_id`.

### check_table

```python
check_table(
    spec: DatasetSpec,
    point: PredictionPoint,
    frame: pd.DataFrame,
) -> StudentTable
```

Validate one table and return it indexed by `student_id`, with columns in the spec's order. Integers are accepted where a number is expected; anything else must already have the declared type.

### table_schema

```python
table_schema(spec: DatasetSpec, point: PredictionPoint) -> Any
```

The pandera schema of `spec`'s table at `point`: exactly these columns.

### column

```python
column(
    dtype: Any,
    *,
    values: Any = None,
    low: Any = None,
    high: Any = None,
    null = False,
) -> Any
```

One column of a source file: its type, and the values or range it may hold.

### fetch

```python
fetch(spec: DatasetSpec, folder: Path, opener: Callable[..., Any] = …) -> list[Path]
```

Download the files of `spec` into `folder`. A file already there with the right SHA-256 is kept; one that differs is reported and never overwritten. A download is written next to its destination and moved into place only once it checks out.

### missing_files

```python
missing_files(spec: DatasetSpec, folder: Path) -> list[SourceFile]
```

The declared files that are not in `folder`.

### read_source

```python
read_source(
    folder: Path,
    member: str,
    columns: Mapping[str, Any],
    archives: tuple[str, ...] = (),
    **read_csv: Any,
) -> pd.DataFrame
```

Read `member` and check it: `columns` maps each column needed to its pandera `Column` (built with `column`). Other columns in the file are left out.

### adapters

```python
adapters(cfg: Settings) -> dict[str, DatasetAdapter]
```

The built-in datasets and those named in `cfg.dataset_adapters`, by key.

### dataset_folder

```python
dataset_folder(cfg: Settings, adapter: DatasetAdapter) -> Path
```

Where the files of a dataset live: the data folder, or its place in `external/`.

### load_tables

```python
load_tables(adapter: DatasetAdapter, folder: Path) -> dict[str, StudentTable]
```

Read a dataset and check every table against its spec; keyed by prediction point.

## xai_ed.monitoring

Is the model still right about the students it now sees?

`check_batch` compares a new class with the students the model was trained on:

### psi

```python
psi(reference: np.ndarray, new: np.ndarray, bins: int = 10) -> tuple[float, float]
```

Population stability index over the reference's quantile bins (missing values are left to their own check), and the size chance alone exceeds with probability `ALPHA` split over the features: for two samples of one population, PSI is about (1/n + 1/m)·χ².

### check_batch

```python
check_batch(
    model: Any,
    X_train: pd.DataFrame,
    X_new: pd.DataFrame,
    explain: Any = None,
    y_new: pd.Series | None = None,
    groups: pd.DataFrame | None = None,
    expected: dict[str, float] | None = None,
) -> dict[str, Any]
```

Compare `X_new` with `X_train`. `explain` maps a frame to SHAP values; `expected` holds the test results the model was accepted with (`roc_auc`, `at_risk_recall`).

### verdict

```python
verdict(result: dict[str, Any]) -> str
```

The retraining policy. `retrain`: with outcomes, when the model is clearly wrong; without them, when three or more features have changed beyond the alarm limit. `watch`: anything else worth a look.

### record

```python
record(
    result: dict[str, Any],
    path: str | Path,
    label: str,
    model: str,
) -> dict[str, Any]
```

Add a check to the history file (one JSON object per line).

### history

```python
history(path: str | Path) -> list[dict[str, Any]]
```

Every check so far, oldest first.

## xai_ed.oversight

People have the last word, and it is written down.

An advisor can agree with a flag or overrule it, with a reason; a student can say that a prediction does not reflect their situation, and someone has to answer. Every such act is one line in an append-only file. Each line carries the hash of the line before it, so changing or removing one later breaks the chain and `verify` says where.

### OversightError

An entry that cannot be accepted; the message says why.

### OversightLog

The log at `path`, created with its first entry.

- `decide(student_id, model, flagged, support, by, reason, note, facts)`: An advisor's decision: does the student get `support`? Going against the model (`support` differs from `flagged`) needs one of `REASONS`; "other" needs a note.
- `contest(student_id, note, about, by)`: A student's "this does not reflect my situation"; it stays open until answered.
- `answer(contest_id, outcome, by, note)`: The answer to a contest. It needs a note, because the student will read it.
- `entries()`: Every entry, oldest first.
- `verify()`: None when the chain is whole, else the number (from 1) of the first broken line.
- `contests(student_id)`: Contests, oldest first, each with its `answer` or None while it is open.
- `latest_decisions()`: The last decision about each student, by student ID.
- `summary()`: How often advisors overrule each model and why, and how many contests are open.
- `table()`: The entries as a table, newest first, for a screen or an export.

## xai_ed.access

Who may see what: access keys with a role, a request limit and an audit trail.

A key is shown once, when it is made; the key file holds only its SHA-256 hash. Keys are 32 random bytes, so a plain hash is enough (there is nothing to guess, unlike a password). Without a key file everything is open, which is meant for a demo on one's own computer.

### AccessError

A key or key file that cannot be used.

### Caller

Whoever holds a key: a name for the log, a role and, for a student, whose data.

- `may_see(student_id)`: Students see only themselves; everyone else may look a student up.

### KeyRing

The keys in a JSON file: `{hash: {"name", "role", "student_id"}}`.

- `add(name, role, student_id)`: Make a key for `name` and return it: the only time it can be read.
- `revoke(name)`: Delete the key called `name`.
- `names()`: Name, role and student of every key; never the keys themselves.
- `caller(key)`: Who holds `key`: None for a wrong or missing key when one is needed.

### Sessions

Keys for people a learning platform vouches for: one per visit, for a working day, and in memory only. A visit starts with a ticket, which works once, within a minute: it is part of an address, and addresses stay in a browser's history.

- `key(ticket)`: The key for this visit; None when the ticket was used, is too old or was never one.

### RateLimiter

At most `per_minute` requests per caller in any 60 seconds (0: no limit).

- `wait(who, now)`: 0 when `who` may go on (and the request is counted), else the seconds to wait.
