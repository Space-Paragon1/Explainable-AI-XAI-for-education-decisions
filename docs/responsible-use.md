# Responsible use

What this software may be used for, what was measured about its harms, and which choices are left
to the institution. The [Model Card](model-card.md) lists forbidden uses.

## Four rules the software keeps

1. **A person decides.** A flag only puts a student on an advisor's list. Going against the model
   takes one click and a reason. Going along with it is recorded too.
2. **A student can object.** The student page has a form for it. An objection moves the student to
   the top of the list, and the answer appears on their page.
3. **Nobody sees a score they cannot use.** Students get reasons and next steps in plain words,
   without a probability or a label.
4. **The institution acts first.** Where a loan device, tutoring or a flexible deadline would help,
   advice says so before it asks anything of the student.

Decisions, objections and answers are kept in a log that is only ever added to. Each line carries
the hash of the one before, so a later change shows. Someone who can write to the file could
rebuild the whole chain, so export the log regularly to a place they cannot reach:
`xai-ed oversight --export log.csv`.

## Narrowing the gap: what was tried

The gap is the larger of two differences between SES thirds: in missed support, and in needless
flags. Harm is the average of both error rates. Points, averaged over five simulated courses.

| Remedy | Logistic regression: gap | harm | XGBoost: gap | harm | Must know the group |
|---|---|---|---|---|---|
| None | 16 | 27.2 | 15 | 30.1 | no |
| Reweighing, strength 4 | 8 | 28.3 | 11 | 30.3 | no |
| Constrained training, no slack | 4 | 34.7 | 14 | 28.7 | no |
| A threshold per group, half way | 9 | 27.3 | 9 | 30.3 | **yes** |

- **A threshold per group, half way, removes about 40% of the gap at almost no cost.** But it treats
  two students with the same records differently because of their background. In some places
  that is unlawful.
- **Reweighing** never looks at the group when deciding, and halves the gap of logistic regression
  for about one point of harm.
- **Constrained training** pays for a small gap with much more harm, and does little for a model that
  memorises its training data.
- All of them aim at SES. The first-generation gap mostly stays.

**No remedy is applied by default.** Which harm matters more is a decision for the institution, with
its students, and not for a piece of software. Write the decision down.

## When a record is missing

Students skip surveys, checks and quizzes, and low-SES and first-generation students do so more often in our
simulation. Of the students who are on track, 60% (logistic regression) and 63% (XGBoost) are flagged without
need when a record is missing. Had it been there, it would be 50% and 54%. The gap adds about as much in
every group.

- **Ask for the missing record first.** The texts for students and advisors do so.
- **Do not train on students with complete records only.** It is the worst way in every trial where a gap says
  something about the missing value.
- Look at why records are missing. A survey that only opens on a laptop leaves out students without one.

## Whom the advice asks for more

Advice costs effort. Counting everyone in a group, low-SES students are asked for about twice as
much as high-SES students: 43 against 23 places in the class for logistic regression. When the
institution first gives the support it can give, the gap shrinks from 20 to 13. For the other
models it shrinks by 4 to 9 points, from 16–21. **What an institution
offers changes the gap more than which model it picks.**

The advice shown is chosen so that at least 90% of refitted models agree with it. This finds a plan
for 89–97% of the flagged students instead of 10–100%, and for the tree models the plans hold better
when the model is trained on another class. **For logistic regression and the GAM they hold less
well than step-by-step advice** (77% against 90%, and 87% against 90%), because that asks for more.
Asking for less leaves less to spare.

## Privacy

- **Who can be recognised in the training data?** See the Model Card. Random Forest gives away most.
- **What does formal protection cost?** Logistic regression with differential privacy loses little at
  ε = 5 (ROC-AUC 0.776 instead of 0.783) and more at ε = 0.5 (0.730). These are best cases: the
  penalty was picked on the same results.
- **Sharing data.** `xai-ed export` drops the ID, shuffles the rows and coarsens the demographics
  until every combination is shared by at least ten students. That stops someone recognising a
  student *by their demographics*. It does not stop someone who knows a student's grades.
- **Collect less.** The stress survey is the most intrusive input. Try without it first.
- **Delete.** Decide before the pilot when predictions, logs and models are deleted.

## The law: a checklist

This is a starting point for a conversation with your legal team, not legal advice. Checked on
23 December 2026.

### European Union: AI Act

AI that evaluates learning outcomes, or steers someone's learning, is **high-risk** under Annex III,
point 3. Early warning that changes what support a student gets may well fall under it. A system that
profiles people cannot use the exception in Article 6(3), and this one does profile them. The
duties for Annex III systems apply from **2 December 2027**; the Digital Omnibus, Regulation (EU)
2026/1744, moved them from August 2026. Other duties apply earlier.

| Duty | What is here | What is yours |
|---|---|---|
| Risk management (Art. 9) | Measured harms and remedies | Your own risk assessment, kept up to date |
| Data governance (Art. 10) | Datasheet, validation, fairness audit | The same for your own data |
| Technical documentation (Art. 11) | Model Card, manifests, report | The documents in the form of Annex IV |
| Logging (Art. 12) | Request log, decision log | How long to keep them, and where |
| Transparency (Art. 13) | Reasons, ranges, known limits | Training for advisors |
| Human oversight (Art. 14) | Override, objections, refer-to-a-human | Someone with time and authority to use them |
| Accuracy and robustness (Art. 15) | Intervals, monitoring | Limits at which you stop using it |
| Fundamental rights assessment (Art. 27) | Equity results as input | The assessment, if you are a public body |

Inferring the **emotions** of students from biometric data is forbidden (Art. 5). The stress index
here is a survey answer. Do not replace it with a camera.

### European Union and United Kingdom: GDPR

- [ ] A legal basis. Consent is weak where a student cannot freely refuse.
- [ ] A data protection impact assessment (Art. 35).
- [ ] No decision with a significant effect made by the system alone (Art. 22).
- [ ] Students are told that the system exists, what it uses and how to object (Art. 13, 14, 21).
- [ ] Students can see and correct their records (Art. 15, 16).
- [ ] Disability, health or ethnicity used only where Art. 9 allows it, even for a fairness check.

### United States: FERPA

- [ ] Predictions and notes about a student are treated as education records.
- [ ] Only staff with a legitimate educational interest get a key.
- [ ] Vendors are under your direct control and may not reuse the data.
- [ ] Students can inspect their records and ask for a correction.
- [ ] State law, and civil-rights law on treating groups differently, has been checked. This matters
  for a threshold per group.

## Sources

[AI Act, Annex III](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3) ·
[Commission guidance on education](https://ai-act-service-desk.ec.europa.eu/en/education-and-vocational-training) ·
[The Digital Omnibus enters into force](https://www.whitecase.com/insight-alert/eu-ai-omnibus-enters-force-amending-ai-act) ·
[New dates explained](https://cms.law/en/gbr/publication/digital-omnibus-on-ai-adjusted-timelines-and-transitional-provisions-explained)
