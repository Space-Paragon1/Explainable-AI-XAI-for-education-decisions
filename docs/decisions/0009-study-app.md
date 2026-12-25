# 9. The study runs on its own material

**Situation.** The protocol asks advisors to judge 24 simulated students. The obvious source was the class in this
repository. But that class is public, with everybody's outcome, and its few wrong predictions lie near the
threshold: whoever learned that a middling estimate is often wrong would do well without reading any
explanation.

**Decision.** `xai-ed study new` simulates a class for the study alone, with a secret seed, and freezes the 24
cases with everything any condition may show. Each wrong case is matched with two right ones that have the
same estimate. The server sends the software's view and the truth only when it is their turn.

**Why.** What a page was never given cannot leak from it. Frozen cases mean that everyone judges the same
material, whatever changes in the code during the study. Only the record and the explanation can tell a mistake
from a right prediction, which is the question.

**What follows.** The estimates shown are nearer to the threshold than in a real class, so the results are about
hard cases. `study.json` must stay private until the study is over, and be published then. Until a reference of an
ethics approval is entered, answers are marked as a preview and never counted. The analysis was written before any
data and is tested on made-up answers with a known effect.
