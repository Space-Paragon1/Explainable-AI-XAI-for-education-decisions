# 2. The flag threshold is set by recall, on training students

**Situation.** A threshold of 0.5 has no meaning here: missing a student and flagging one needlessly do
not cost the same.

**Decision.** Flag 80% of at-risk students, as measured on out-of-fold training predictions. A cost ratio
or a fixed capacity can be used instead (`XAI_ED_DECISION_POLICY`).

**What follows.** About six flags in ten are false alarms. A flag may therefore only lead to an offer.
