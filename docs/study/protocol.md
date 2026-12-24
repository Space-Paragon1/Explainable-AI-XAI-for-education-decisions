# Study protocol: do explanations help advisors decide?

**Status: draft.** Not registered, not approved, no participants. Before starting: ethics approval
([draft of the application](ethics-application.md)), registration on [OSF](https://osf.io), and no change to
the hypotheses afterwards.

## Question

Early-warning systems show explanations because they are said to help people decide well. People also
follow wrong advice more readily when it comes with an explanation. Which of the two happens here?

## Hypotheses

- **H1** Explanations raise *appropriate reliance*: following the model when it is right, and
  overruling it when it is wrong.
- **H2** Feature bars (SHAP) raise reliance on **wrong** flags compared with no explanation.
- **H3** Showing how sure each reason is lowers reliance on wrong flags compared with bars alone.

H1 is tested for each explanation against none; H2 and H3 are single comparisons.

## Design

Between subjects, five conditions, assigned at random in blocks by experience:

| Condition | Shows |
|---|---|
| None | Probability and flag |
| SHAP | and the ten bars |
| SHAP with ranges | and which bars are uncertain |
| Plans | and up to three least-effort plans |
| Narrative | and the brief in sentences |

**Participants:** academic advisors and tutors. Students take part in a second study with the student
page.

**Cases:** 24 simulated students per person, in random order. The model is right about 16 and wrong
about 8 (4 missed, 4 needless flags), fixed in advance. Simulated students have a known truth and no
privacy to lose. Participants are told that the students are simulated and that the model errs, not
how often.

**Task per case:** decide without the model (support or not, confidence 0–100), see the model and the
condition's explanation, decide again.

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
and case. Holm correction over the four comparisons of H1. Two-sided, α = 0.05. Report effect sizes with
intervals, whatever the result.

**Exclusions, fixed in advance:** fewer than two of three attention checks passed; median time per case
under five seconds; not finished.

**Sample size.** `scripts/study_power.py` simulates the comparison with *none* (power in the table
below). **100 people per condition, 500 in all, give 82% power to find a difference of 10 points.** If so
many advisors cannot be found, drop conditions rather than people: *none*, *SHAP* and *SHAP with
ranges* test H2 and H3 with 300. The assumptions (55% right without an explanation, disagreement in 40%
of cases, how much people and cases vary) must be checked against the pilot.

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

## Ethics

- Consent, the right to stop at any time, and fair pay.
- No real student data. Participants' answers are stored without names.
- Debriefing: which cases the model got wrong, and what the study was for.
- Data and analysis code are published, without anything that could identify a participant.

## Plan

| Step | Needs |
|---|---|
| Ethics approval | Your institution |
| Pilot with five people; fix the materials | Advisors |
| Register on OSF | An OSF account |
| Main study | Participants and a budget |
| Analysis with the code written before the data came in | |
