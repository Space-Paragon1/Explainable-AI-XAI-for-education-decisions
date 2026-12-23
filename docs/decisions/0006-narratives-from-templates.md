# 6. Narratives come from templates unless someone chooses otherwise

**Situation.** A language model writes more naturally than a template. It can also be wrong, and it sends
a student's data to someone else.

**Decision.** Templates by default. A language model can be plugged in through one function, from any
provider. Its text is checked against the explanation, and the template takes over when a check fails.

**What follows.** The text sounds plain. The checks catch wrong factors and directions, not a wrong tone.
