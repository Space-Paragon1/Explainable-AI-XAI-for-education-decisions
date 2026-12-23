# Papers

| | Status | Needs |
|---|---|---|
| **1. Are the reasons and the advice right?** [paper.md](paper.md) | Draft with final numbers | Your edit, checked references, a venue (EDM, LAK) |
| **2. Who carries the burden of change?** | Results exist (section 4.3 and `outputs/metrics/advice.json`) | A paper of its own (FAccT, AIES), with a second simulated world |
| **3. How explanations change advisors' decisions** | [Protocol](../study/protocol.md) | Ethics approval, participants |

`make paper` writes `paper.md` from `paper.md.in` and the results in `outputs/`. Edit only the `.in` file. A
number in double braces comes from the results, so text and data cannot drift apart.

## Before submitting

- [ ] Read every reference in the original and check what it is cited for. The list was written from
  memory of the literature, not from the papers.
- [ ] Look for newer work, above all on benchmarks for explanations.
- [ ] Repeat the main tables in a second world with strong interactions (section 5 admits this gap).
- [ ] Follow the venue's rules on disclosing AI assistance with writing and code.
- [ ] Remove the author's name if the review is blind.
- [ ] Archive the version used, with a DOI.
