# Checking the Spanish and French texts

**No native speaker has checked the Spanish and French student texts.** That has to happen before a student
reads them.

## Who

Two people per language, if you can: one who teaches or advises students, and one student. They need no
technical knowledge. It takes about 45 minutes. Pay them or credit them.

## What to send them

```bash
make language-sheet
```

This writes `outputs/language/es.csv` and `fr.csv`, which open in any spreadsheet program. Each row has the
English text, the translation, and three empty columns:

| Column | Fill in |
|---|---|
| `ok` | `yes`, or `no` if anything should change |
| `better` | How you would say it to a student |
| `comment` | Why, if it is not obvious |

Send them this page of questions with it:

1. Is any sentence wrong, stiff, or something nobody would say?
2. Would a first-year student understand every word?
3. **Could any sentence hurt?** It must encourage. It must not blame, label or compare.
4. *Tú* and *vous* are used. Is that how your university speaks to students?
5. Which country's words are these? Say if yours has another word (*portátil* or *computadora*).
6. Does the text avoid assuming a gender, for the student and for the advisor?

## Afterwards

- Change sentences about the student in `src/xai_ed/narrative.py` (`T`, `NAMES`, `SUPPORT`). If a factor
  gets a new name, add it to `CUES` too: the checks use it to recognise what a text is about.
- Change the page's words in `web/src/student/words.ts`.
- Run `pytest tests/test_narrative.py tests/test_people.py` and `make web-check`.
- Write down here who checked which language, and when.

| Language | Checked by | Date | Changes |
|---|---|---|---|
| Spanish | | | |
| French | | | |
