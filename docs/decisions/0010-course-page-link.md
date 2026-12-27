# 10. Course pages vouch for people, without a new library

**Situation.** Keys are a hurdle for students. Canvas and Moodle can open other software and say who the person is
(LTI 1.3), in a statement signed with RS256. Libraries for this exist; each would be one more thing to trust and
update in the part that lets people in.

**Decision.** `xai_ed.lti` checks the statement with the standard library. It builds the one block that a right
signature can stand for and compares, as RFC 8017 describes (section 8.2.2). It never signs and holds no secret.

**Why.** Known attacks come from reading what a signature contains, or from letting the statement choose how it is
checked. This code does neither: the method is fixed, and only the platform's own published keys count.

**What follows.**
- The tests send what an attacker would: other keys, other methods, changed, old and repeated statements.
- Students are known by the number their institution gave them. A teacher's role opens nothing by itself, because
  anybody can be the teacher of some course: staff are listed by name.
- Visits live in the memory of one process and end after eight hours or a restart.
- Sending a grade back would need a key of our own. Then use a library.
- If the number comes from a parameter of the link, staff are known by their account instead: whoever can edit a
  link could otherwise become anybody on the list.
- That way is not safe in Canvas, where a teacher can give a link parameters that win over the tool's. The guide
  says not to use it there.
- Two real versions of Moodle name people as the stand-in (`scripts/lti_platform.py`) does. A real Canvas has not been
  tried and may do it differently. Its source says that a name always comes along with the number.
