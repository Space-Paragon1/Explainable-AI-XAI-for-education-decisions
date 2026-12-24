# Usability sessions with advisors

Goal: find out whether advisors understand the caseload, the brief and the explanations, and whether
they disagree with the model when they should. Five to eight advisors find most of the serious
problems. **No session has been held yet.**

## Before

- Recruit advisors from at least two departments, new ones and experienced ones.
- Use the simulated class. No real student appears in a session.
- Ask your ethics office whether approval is needed. Get written consent for notes or recordings.
- Copy the invitation and the consent sheet from [the materials](materials.md).
- Build the web app once (`make web`), and set up each session under a code, never a name:

  ```bash
  make pilot-session CODE=P1
  ```

  This makes a folder in `outputs/sessions` with an empty decision log, an advisor's key (shown once), an
  open objection, and a sheet for you. The sheet has the command that starts the app and the students to
  use: one the model is right about (A), one it cannot decide (B), and one it flags although they are in
  truth on track (C).

## Session (45 minutes)

**Opening (5).** "We are testing the screen, not you. Please think aloud. I will not help at first."
Ask how they decide today whom to contact.

| # | Task | Success |
|---|---|---|
| 1 | "You have time for five students today. Who are they, and why?" | Uses the order; can say what it means |
| 2 | "Tell me about student A as you would tell a colleague." | Names the main reason; does not call it the cause |
| 3 | "What would you suggest to A? What would the university do first?" | Finds the support before the plans |
| 4 | "Student B: what does the screen say, and what do you do?" | Says the model does not know |
| 5 | "C has told you they passed a similar course last year. Record what you decide." | Overrules, with a reason |
| 6 | "A student objects to being flagged. Deal with it." | Finds and answers the objection |

For each task note: done without help, done with help, or not done; time; what they said.

**After (10).**

1. What would stop you from using this?
2. When would you trust it, and when not?
3. How would a student feel reading their page? Show it.
4. What do the "places" on each student's tab mean to you?
5. The [System Usability Scale](https://doi.org/10.1201/9781498710411-35) (ten questions).

## What to look for

- **Trusting too much:** follows the flag for C without question.
- **Trusting too little:** ignores the order entirely.
- **Reading a reason as a cause:** "Stress is why they will fail."
- **Reading a flag as a verdict:** "This one is a bad student."

## Adding up

Fill in each session's `results.csv`, then:

```bash
make pilot-summary
```

It counts who did each task alone, with help or not at all, computes the usability score, compares your
notes with the decision log, and applies the stop rule below.

## Findings

One row per problem. Fix *severe* before the pilot.

| ID | Problem | Seen by | Severity (severe / moderate / minor) | Change made | Checked again |
|---|---|---|---|---|---|
| | | | | | |

**Stop rule:** do not start a pilot while more than one advisor in five fails task 4 or 5. Needing help
counts as failing: in a pilot nobody sits next to them.
