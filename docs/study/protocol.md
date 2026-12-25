# Study protocol: do explanations help advisors decide?

**Status: draft.** Not registered, not approved, no participants. Before starting: ethics approval
([draft of the application](ethics-application.md)), registration on [OSF](https://osf.io), and no change to
the hypotheses afterwards. The software that runs the study and the analysis are [built](#run-it).

## Question

Early-warning systems show explanations because they are said to help people decide well. People also
follow wrong advice more readily when it comes with an explanation. Which of the two happens here?

## Hypotheses

- **H1** Explanations raise *appropriate reliance*: following the model when it is right, and
  overruling it when it is wrong.
- **H2** Feature bars (SHAP) raise reliance on **wrong** flags compared with no explanation.
- **H3** Showing how sure each reason is lowers reliance on wrong flags compared with bars alone.

H1 is tested for each explanation against none; H2 and H3 are single comparisons.

**H2 and H3 are also reported for missed students and needless flags apart.** We looked at what uncertain
reasons say about 600,000 simulated students, each clear mistake beside a right case with the same estimate.
After a needless flag, one of the three main reasons was uncertain in 90% of cases, and after a right flag in
21%. For missed students it was the other way round: 29%, and 50% where the model was right. So ranges may
expose one kind of mistake and hide the other, and an average of both could show nothing.

## Design

Between subjects, five conditions, assigned at random in blocks by experience:

| Condition | Shows |
|---|---|
| None (`none`) | Probability and flag |
| SHAP (`bars`) | and the ten bars |
| SHAP with ranges (`ranges`) | and which bars are uncertain |
| Plans (`plans`) | and up to three least-effort plans |
| Narrative (`sentences`) | and the brief in sentences |

**Participants:** academic advisors and tutors. Students take part in a second study with the student
page.

**Cases:** 24 simulated students, the same for everyone, in random order. The model is right about 16 and
wrong about 8 (4 missed, 4 needless flags), fixed in advance. Simulated students have a known truth and no
privacy to lose. Participants are told that the students are simulated and that the model errs, not
how often. How the cases are chosen:

- **From a class of their own.** The class in this repository is public, and a participant could look the
  answers up. The study draws a new one with a secret seed and keeps it until the study is over.
- **Clear cases only.** The right decision is support if the student's *true* chance is below the threshold.
  Estimate and truth lie clear of it (5 and 10 points), and the outcome agrees with the truth. A mistake
  is then something about the student that can be noticed, not bad luck.
- **Matched.** Mistakes happen near the threshold, so the estimate alone would give them away. Each wrong
  case has two right ones with the same estimate, to one point.

**Task per case:** decide without the model (support or not, confidence 0–100), see the model and the
condition's explanation, decide again. Three more pages check attention by asking for a certain answer.

**What everybody shares:** the same words, the same light colours whatever the device is set to, and the
rule for support: *yes, if you think the chance of mastering the course is below the threshold.*

## Measures

| Measure | How |
|---|---|
| **Appropriate reliance (primary)** | Share of cases in which the final decision is right, among those where the first decision and the model disagree |
| Over-reliance | Switching to the model when it is wrong |
| Under-reliance | Not switching when it is right |
| Accuracy | Final decision against the truth |
| Trust calibration | Confidence against being right (Brier score) |
| Time | Seconds per case, log scale |
| Quality of explanation | [System Causability Scale](https://doi.org/10.1007/s13218-020-00636-z) |
| Fairness | All of these by the SES of the student shown |

## Analysis

Mixed-effects logistic regression, with condition as fixed effect and random intercepts for participant
and case, by maximum likelihood (Laplace). Holm correction over the comparisons of H1. Two-sided, α = 0.05.
Report effect sizes with intervals, whatever the result. The code is `src/xai_ed/study_analysis.py`; it
shows no results while the study is open.

**Exclusions, fixed in advance:** fewer than two of three attention checks passed; median time per case
under five seconds; not finished.

**Sample size.** `scripts/study_power.py` simulates the comparisons. For **H1**, 100 people per condition,
500 in all, give 82% power to find a difference of 10 points with this simple test:

<!-- power -->
| People per condition | +5 points | +8 points | +10 points | +15 points |
|---|---|---|---|---|
| 40 | 7% | 20% | 35% | 78% |
| 60 | 12% | 35% | 56% | 94% |
| 80 | 15% | 46% | 69% | 98% |
| 100 | 23% | 57% | 82% | 100% |
| 120 | 26% | 68% | 89% | 100% |
| 160 | 36% | 83% | 96% | 100% |
| 200 | 45% | 92% | 99% | 100% |
| 300 | 64% | 99% | 100% | 100% |
<!-- power -->

**H2 and H3 need more people**, because they rest on the eight wrong cases only. With the protocol's own
model, **150 per condition find 10 points with about 80% power**; 100 are enough for 15 points only:

<!-- power-wrong -->
| People per condition | H2, 10 points | H3, 10 points | H2, 15 points | H3, 15 points | False alarms |
|---|---|---|---|---|---|
| 60 | 47% | 45% | 77% | 80% | 5.5% |
| 100 | 66% | 63% | 96% | 94% | 5.3% |
| 150 | 82% | 81% | 100% | 98% | 4.6% |
| 200 | 93% | 94% | 100% | 100% | 3.9% |
| 300 | 97% | 99% | 100% | 100% | 4.9% |
<!-- power-wrong -->

If so many advisors cannot be found, drop conditions rather than people: *none*, *SHAP* and *SHAP with
ranges* test H2 and H3 with 450. The assumptions (55% right without an explanation, disagreement in 40%
of cases, how much people and cases vary) must be checked against the pilot.

## Run it

```bash
make study-new
```

draws the cases into `outputs/study` (`CONDITIONS=none,bars,ranges` for three conditions).

```bash
make study
```

serves the study at <http://localhost:8001/app/#/study>. In `texts.json` there, enter who runs it, the pay, the
questionnaire and the **reference of the ethics approval. Until that is filled in, every page says that this
is a preview, and the answers never count.** Keep `study.json` to yourself: it holds the truth.

```bash
make study-status
```

says how many people took part, by condition, and nothing about results. When `"open"` in `texts.json` is
`false`:

```bash
make study-results
```

writes the analysis. Answers are kept in `answers.jsonl` under a random code, without name or address.

## Ethics

- Consent, the right to stop at any time, and fair pay.
- No real student data. Participants' answers are stored without names.
- Debriefing: which cases the model got wrong, and what the study was for.
- Data and analysis code are published, without anything that could identify a participant.

## Plan

| Step | Needs |
|---|---|
| Ethics approval | Your institution |
| Pilot with five people: can they notice the mistakes at all? Fix the materials | Advisors |
| Register on OSF | An OSF account |
| Main study | Participants and a budget |
| Analysis with the code written before the data came in | Ready |
