# Security

## Reporting a weakness

**Please do not open a public issue.** Use *Report a vulnerability* under the repository's
[Security tab](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/security).
Say what you found, how to reproduce it, and what an attacker could do. This is a volunteer project; you
should hear back within two weeks.

Never include real student data in a report.

## Supported versions

Only the latest version gets fixes.

## What is protected, and what is not

| | |
|---|---|
| Access keys | 32 random bytes; only a hash is stored, in a file only its owner can read |
| Roles | Checked on every request; students see only themselves |
| Model files | Loading one can run code. Each is checked against the SHA-256 in its manifest first. **Never load a model from someone you do not trust** |
| Uploads | CSV and JSON only, limited in size, checked value by value, not stored |
| CSV exports | Cells that a spreadsheet would run as formulas are neutralised |
| Decision log | Later changes show. Someone who can write to the file can still rebuild it |
| **Not provided** | HTTPS, single sign-on, encryption at rest, protection against overload. Put a reverse proxy in front |

Without `XAI_ED_API_KEYS_FILE`, **everything is open**. That is meant for a demo on your own computer.
