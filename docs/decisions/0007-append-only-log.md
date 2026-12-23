# 7. Oversight is an append-only file

**Situation.** Decisions about students must be traceable, and it must show if one was changed later.

**Decision.** One line per event in a file. Each line carries the hash of the one before.

**Why.** It needs no database, can be read with any editor, and shows tampering.

**What follows.** It works for one machine. Someone with write access can rebuild the chain, so it must
be exported regularly to a place they cannot reach. A larger installation needs a database.
