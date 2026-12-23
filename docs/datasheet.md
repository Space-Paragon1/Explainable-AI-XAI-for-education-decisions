# Datasheet: the XAI-ED simulated course

This datasheet follows [Gebru et al. (2021)](https://doi.org/10.1145/3458723). It covers
`data/student_data.csv`. The two public datasets used as benchmarks are described at the end.

## Motivation

**Why was it made?** To score explanations and advice, you must know the right answer. No real
dataset records why a student struggled or what would have happened had they acted differently.
A simulator does, because its rules are written down.

**Who made it?** The XAI-ED project. No funding.

## Composition

**What is a row?** One simulated student in one simulated course, six weeks in. **No row is a
real person**, and none was derived from one.

**How many?** 3,000: 1,800 to train on, 600 to test, and 600 kept for the final fairness audit.
The outcome is mastery (77%) or not (23%).

| Column | Meaning | Mean | Range |
|---|---|---|---|
| `student_id` | Stable ID | | |
| `study_time_min` | Minutes studied per week | 222 | 0–605 |
| `practice_completion_rate` | Share of practice done | 0.54 | 0–1 |
| `avg_quiz_score` | Mean quiz score | 70 | 23–100 |
| `quiz_attempts` | Quizzes attempted | 4.2 | 0–13 |
| `hint_usage_rate` | Hints per exercise | 0.40 | 0–1 |
| `attendance_rate` | Share of classes attended | 0.72 | 0.09–1 |
| `days_since_last_activity` | Days since last seen online | 5.5 | 0.2–20 |
| `stress_index` | Self-reported stress | 0.50 | 0–1 |
| `prereq_mastery` | Prerequisite test | 0.52 | 0–0.99 |
| `device_reliability` | How well their device works | 0.69 | 0.07–1 |
| `mastery` | **Outcome** | 0.77 | 0 or 1 |
| `gender`, `ses_index`, `first_gen` | Demographics, for fairness checks only | | |
| `true_p_mastery` | The probability the outcome was drawn from | 0.76 | 0.03–0.97 |

**`true_p_mastery` must never be a model input.** It is the answer.

**Is anything missing?** Not in the default data. `XAI_ED_MISSING_DATA` makes records go missing
the way they do in life: students who struggle skip more surveys and quizzes.

**Known errors and noise?** The outcome is drawn at random from the true probability, so even a
perfect model errs. This is on purpose.

**Is it sensitive or offensive?** No. But see the warning about bias below.

## How it was generated

A structural causal model: every variable is computed from its causes plus noise. For example,
SES affects device reliability and study time, first-generation status affects preparation, and
study time affects quiz scores. The causal graph and equations are in `src/xai_ed/simulator.py`;
the README has the diagram. Scenarios change them: a poorer cohort, or a device-loan programme.

**Where do the numbers come from?** They are plausible choices, not estimates from data. Nothing
measured here about a *size* should be quoted as a fact about real students.

## The bias that was built in

Low-SES and first-generation students get more stress, less study time and weaker preparation.
This is an assumption about unequal circumstances, not a claim about ability. It is there so
that unfairness can be studied. **Gender affects nothing**, which makes it a control: a gap
between genders is noise.

The simulator has three genders, one SES scale and no race, disability or language. Real
unfairness is richer than this.

## Uses

**Good for:** comparing explanation methods, testing recourse, teaching, and testing software.

**Not for:** training a model that will meet real students, or claims about how students learn.

**A caution:** a method that wins here has won in one kind of world. That is why every check that
can be made without ground truth is repeated on real data.

## Distribution and upkeep

It ships with the repository under the project's licence. `make data` rebuilds it byte for byte
from a seed. Changes to the simulator change its version, which is stored with the results.

## The public datasets

They are not redistributed. `xai-ed fetch` downloads them from their source and checks the hash.

| | OULAD | UCI Student Performance |
|---|---|---|
| What | 32,593 enrolments at the Open University, UK, with click logs | 649 pupils of two Portuguese schools |
| Source | [Kuzilek et al. (2017)](https://doi.org/10.1038/sdata.2017.171) | [Cortez and Silva (2008)](https://doi.org/10.24432/C5TG7T) |
| Licence | CC BY 4.0 | CC BY 4.0 |
| Personal data | Anonymised by its publisher | Anonymised by its publisher |
| At risk means | Fails or withdraws | Final grade below 10 of 20 |
| Groups checked | Gender, age, disability, area deprivation | Gender, age, address, parents' education |
| Beware | Adults studying at a distance | Small; grades of one period predict the next |
