# 4. Write fairness, recourse and privacy methods here

**Situation.** Fairlearn, DiCE and diffprivlib offer such methods.

**Decision.** Implement the few that are needed: reweighing, exponentiated gradient, group thresholds,
least-effort recourse, and output perturbation.

**Why.** The models are calibrated ensembles with their own thresholds, and advice must follow causal
knock-on effects and hold for refitted models. The libraries do not fit that without wrapping most of
it. It also keeps the list of dependencies short.

**What follows.** We must prove that they are right. The tests compare them with exhaustive search, closed
forms and known properties. Whoever needs a method that is not here should take the library.
