# Changes

Versions follow [semantic versioning](https://semver.org). The API has its own version, shown at `/`.

## Unreleased

**Added**
- Explanations: how sure each reason is, short rules, similar students, interactions, effect curves.
- Equity audit with two harms and four remedies; least-effort advice, its burden per group, and what the
  institution can do first; privacy measurements and an anonymised export.
- Views for students, advisors, equity officers and researchers; access keys with roles.
- Decisions with reasons, objections with answers, both in a tamper-evident log.
- Narratives in English, Spanish and French, checked against the explanation.
- API version 4 under `/v1`: batches, background jobs, caseload, PDF, monitoring, metrics.
- Checks of new classes, and class lists from an xAPI log.
- A web app at `/app/` with an area for each role, and API version 4.1 with what its screens need: the
  queue with decisions, everything about one student, trying a plan, a student's page, groups and curves.
- An objection can be answered with an invitation to talk.
- Tools for work with people: `make pilot-session`, `make pilot-summary` and `make language-sheet`, with an
  invitation, a consent sheet and a draft of the ethics application.
- The software for the study with advisors: `make study-new`, `make study`, and the analysis that the
  protocol fixes, with the number of people each hypothesis needs.
- Opening XAI-ED from Canvas or Moodle (LTI 1.3), tried with a real Moodle 4.5 and 5.3 and
  with a Canvas built from its source. API version 4.2.
- Class lists from a Caliper log.
- A language model can word the texts: one on your own computer or any server with the common chat format. Its
  text is checked for wrong and for missing facts, may be corrected once, and gives way to the template. Three
  open models were tried; one, for students only, is worth having people judge.
- A workflow, started by hand, that repeats these trials: two versions of Moodle, a Canvas built from its source
  and three open language models.
- Whether missing records treat groups alike, and whether that depends on how the gaps come about.
- `xai-ed texts`: try such a model on a class, make sheets for people who judge the texts, and add up what they say.
- A demonstration mode in which visitors can look and nothing is saved (`make demo`), with the files to publish it.
- A page that says what this is, in plain words, with one invented student. A demonstration opens with it.
- A short recording of the web app at the top of the README.
- Three tutorials, and a reference of the API, the settings, the commands and the Python package that is written
  from the code (`make reference`).
- A Python package that is tried in an empty environment (`make package`), and a workflow, started by hand, that
  publishes a version.
- The documentation as [a website](https://space-paragon1.github.io/Explainable-AI-XAI-for-education-decisions/),
  published by a workflow that is started by hand.
- Model Card, Datasheet, responsible-use and operations guides, decision records, study protocol.

**Changed**
- The dashboard follows the reader's light or dark theme.
- A step in a student's text says its unit once: "from 0 to 226 minutes a week".

**Fixed**
- The equity page said that there are no results when some option was better than doing nothing in every way.
- In the dark theme of the built web app, the buttons and fields on yellow panels were pale on yellow.
- Four tables of the web app could not be scrolled with the keyboard in a narrow window, and pages with a
  single message had no main landmark for screen readers.
- Bars and the Yes and No buttons were too small on phones.
- Two first requests at the same moment: one was told that there is no dataset.
- The list of endpoints at `/` was empty with recent versions of FastAPI.
- Spanish and French texts used the singular "your" before a plural ("votre résultats").
- The paper gave one wrong year and left out four closely related papers.

**Deprecated**
- API addresses without `/v1`. They will go in API version 5.

## 0.2.0

- Reproducible pipeline, simulator with a known truth, real datasets, calibrated models with intervals,
  glass boxes, conformal referral, explanations scored against the truth.
