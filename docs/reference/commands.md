# Commands

<!-- Written by scripts/reference.py from the code: change that, then run make reference -->

`xai-ed run` does everything in order; `make all` does the same and skips what is up to date. These options work with every command:

| Option | |
|---|---|
| `--data-dir` | Directory holding student_data.csv |
| `--outputs-dir` | Where models, metrics and explanations go |
| `--models` | Comma-separated names, or 'all' |
| `--log-level` | DEBUG, INFO, WARNING, ... |
| `--log-format` | One of `text`, `json`. |

## xai-ed data

Generate the synthetic dataset.

| Option | |
|---|---|
| `--n` | Number of students |
| `--seed` | Data generation seed |
| `--scenario` | Simulator scenario. One of `baseline`, `new_cohort`, `device_loan`, `legacy`. |
| `--week` | Features as recorded by this week (1-6) |
| `--missing` | Records complete (none) or missing not at random (mnar). One of `none`, `mnar`. |
| `--regen` | Overwrite an existing dataset |
| `--sync` | Rewrite the dataset only if the settings changed it |

## xai-ed train

Split, train, calibrate.

| Option | |
|---|---|
| `--target-recall` |  |
| `--policy` | How each threshold is chosen: recall target, cost, or advisor capacity. One of `recall`, `cost`, `capacity`. |

## xai-ed explain

SHAP and LIME stores.

| Option | |
|---|---|
| `--skip-lime` |  |
| `--lime-n` |  |

## xai-ed evaluate

Metrics with CIs, policies, CV, model comparisons.

| Option | |
|---|---|
| `--skip-cv` |  |
| `--bootstrap` | Resamples |

## xai-ed quality

Are the explanations and the advice right?

| Option | |
|---|---|
| `--cohorts` | Fresh simulated courses to repeat on |
| `--bootstrap` | Resamples |
| `--workers` | Processes (-1: every core) |

## xai-ed checks

Are the explanations faithful and stable, on real students too?

| Option | |
|---|---|
| `--datasets` | Comma-separated names |
| `--cohorts` | Simulated courses to validate on |
| `--workers` | Processes (-1: every core) |

## xai-ed confidence

How sure is each student's explanation?

| Option | |
|---|---|
| `--refits` | Random halves to fit again on |
| `--workers` | Processes (-1: every core) |

## xai-ed methods

Rules, a small tree, effect curves and related features, each tested.

| Option | |
|---|---|
| `--workers` | Processes (-1: every core) |

## xai-ed equity

Who is missed, who is flagged without need, and what would help?

| Option | |
|---|---|
| `--workers` | Processes (-1: every core) |

## xai-ed advice

Is the advice worth its effort, and who has to make it?

| Option | |
|---|---|
| `--workers` | Processes (-1: every core) |

## xai-ed privacy

What do models give away, and what does a guarantee cost?

| Option | |
|---|---|
| `--workers` | Processes (-1: every core) |

## xai-ed export

The dataset without IDs, with demographics too coarse to single anyone out.

| Option | |
|---|---|
| `out` | Where to write the CSV |
| `--k` | How many must look alike |

## xai-ed events

Turn an xAPI or Caliper log into a class list (CSV).

| Option | |
|---|---|
| `file` | The log: JSON or JSON lines |
| `out` | Where to write the class list |
| `--start` | Day 1, e.g. 2026-09-07 |
| `--weeks` | Use what happened in these weeks. Default `6`. |
| `--sessions` | Classes held by then |
| `--practice` | Exercises set by then |
| `--placement` | Activity ID of the placement test |
| `--roster` | Every student's ID, one per line |

## xai-ed monitor

Has a new class changed too much for a model?

| Option | |
|---|---|
| `file` | CSV with student_id and the features |
| `--model` | One of `logreg`, `rf`, `xgb`, `lgbm`, `ebm`, `gam`, `scorecard`. |
| `--label` | Name of the class (default: the file's name) |

## xai-ed key

Access keys for the API and dashboard.

| Option | |
|---|---|
| `action` | One of `add`, `list`, `revoke`. |
| `name` | Whose key it is |
| `--role` | One of `student`, `advisor`, `equity`, `researcher`, `admin`. Default `advisor`. |
| `--student-id` | For role student: the student who may use it |

## xai-ed study

The experiment on whether explanations help advisors.

| Option | |
|---|---|
| `action` | One of `new`, `status`, `results`. |
| `--folder` | Default: study in the outputs folder |
| `--conditions` | new: which to compare, 'none' among them. Default: all five; 'none,bars,ranges' answers H2 and H3 with fewer people |
| `--preview` | results: of the previews, to try the analysis |

## xai-ed texts

Try the texts of a writer, and have people rate them.

| Option | |
|---|---|
| `action` | One of `try`, `sheets`, `judge`. |
| `--students` | try: how many, at random. Default `20`. |
| `--model` | try: default, the one in use. One of `logreg`, `rf`, `xgb`, `lgbm`, `ebm`, `gam`, `scorecard`. |
| `--audiences` | try: who reads them. Default `student,advisor`. |
| `--languages` | try: any of en,es,fr. Default `en`. |
| `--raters` | sheets: how many people. Default `3`. |
| `--folder` | Default: texts in the outputs folder |

## xai-ed lti

Canvas and Moodle: what to enter there, and whether the file XAI_ED_LTI_FILE works.

## xai-ed oversight

Overruled decisions, contests, and whether the log is whole.

| Option | |
|---|---|
| `--export` | Write every entry to this CSV |

## xai-ed nested

Is tuning worth it? Nested cross-validation with Optuna.

| Option | |
|---|---|
| `--trials` | Trials per search |
| `--workers` | Processes (-1: every core) |

## xai-ed timeline

How early can we predict? Models refitted each week.

| Option | |
|---|---|
| `--bootstrap` | Resamples |

## xai-ed missing

What do missing records cost? Four ways per model.

| Option | |
|---|---|
| `--bootstrap` | Resamples |

## xai-ed fairness

Group fairness per model.

## xai-ed benchmark

The models on public datasets already fetched.

| Option | |
|---|---|
| `--datasets` | Comma-separated names |
| `--bootstrap` | Resamples |
| `--workers` | Processes (-1: every core) |

## xai-ed fetch

Download a public dataset into data/external.

| Option | |
|---|---|
| `dataset` | Its name, as listed by xai-ed datasets |

## xai-ed datasets

List the datasets, or check one against its format.

| Option | |
|---|---|
| `--check` | Read NAME and validate every table |

## xai-ed report

Write outputs/report.md.

## xai-ed run

Every stage in order.

| Option | |
|---|---|
| `--regen-data` |  |
| `--n` |  |
| `--scenario` | Simulator scenario. One of `baseline`, `new_cohort`, `device_loan`, `legacy`. |
| `--week` | Features as recorded by this week (1-6) |
| `--missing` | Records complete (none) or missing not at random (mnar). One of `none`, `mnar`. |
| `--target-recall` |  |
| `--policy` | How each threshold is chosen: recall target, cost, or advisor capacity. One of `recall`, `cost`, `capacity`. |
| `--bootstrap` | Resamples |
| `--skip-lime` |  |
| `--lime-n` |  |
| `--skip-cv` |  |
| `--skip-quality` |  |
| `--skip-checks` |  |
| `--skip-confidence` |  |
| `--skip-methods` |  |
| `--skip-equity` |  |
| `--skip-advice` |  |
| `--skip-privacy` |  |
| `--skip-nested` |  |
| `--skip-timeline` |  |
| `--skip-missing` |  |
| `--skip-benchmarks` |  |

## xai-ed config

Print the effective settings.

| Option | |
|---|---|
| `--only` | Comma-separated fields to print |
| `--exclude` | Comma-separated fields to leave out |
