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
- Model Card, Datasheet, responsible-use and operations guides, decision records, study protocol.

**Changed**
- The dashboard follows the reader's light or dark theme.

**Deprecated**
- API addresses without `/v1`. They will go in API version 5.

## 0.2.0

- Reproducible pipeline, simulator with a known truth, real datasets, calibrated models with intervals,
  glass boxes, conformal referral, explanations scored against the truth.
