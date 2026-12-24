# Running XAI-ED

For whoever sets the software up and keeps it running. Read
[responsible use](responsible-use.md) first: it says what must be settled before real students
are involved.

## Start it

```bash
make docker-up
```

The pipeline runs once. Then open the web app at <http://localhost:8000/app/>. The API describes itself
at <http://localhost:8000/docs>, and the older dashboard is at <http://localhost:8501>.

Without Docker, build the web app once (this needs [Node](https://nodejs.org) 22 or newer), then start the
API, which serves it:

```bash
make web
```

```bash
make api
```

The web app loads nothing from other sites: its fonts are part of it, and a security policy forbids the
rest. A key is kept only until the browser tab is closed.

**Out of the box everything is open.** That is fine for a demo on your own computer and for nothing
else. Before anyone else can reach it:

1. Create keys (below).
2. Put a reverse proxy with HTTPS in front. The software does not encrypt traffic itself.
3. Keep the `outputs` volume on encrypted storage: it holds the models, explanations and logs.

## Keys and roles

Point `XAI_ED_API_KEYS_FILE` at a file, and give each person a key:

```bash
xai-ed key add "Ana Silva" --role advisor
```

The key is shown once. The file keeps only its hash. Revoking a key works at once, everywhere. With a key
file set, nobody gets in without a key.

| Role | Opens on | May |
|---|---|---|
| `student` (needs `--student-id`) | Their own page | Read it, object, read the answer |
| `advisor` | Today's queue | See students, decide, answer objections, see a student's page as they do |
| `equity` | Who is harmed | See groups and counts, never a student |
| `researcher` | Students and models | See students and results; no decisions, no objections |
| `admin` | Today's queue, and a switch to the other areas | Everything |

In Docker, keep the key file in the volume: `XAI_ED_API_KEYS_FILE=/app/outputs/keys.json`.

Students see the results of one model, which you choose: `XAI_ED_LIVE_MODEL` (default `ebm`).

## The API

Every address starts with `/v1`. The older ones without it still work and will go in version 5.
Send the key as `Authorization: Bearer xai_…` or `X-API-Key: xai_…`. The full list with types is
at `/docs`.

| Address | What it does |
|---|---|
| `POST /v1/predict`, `/v1/explain/…` | One student at a time |
| `POST /v1/batch`, `/v1/batch/csv` | A whole class, with every unusable row named |
| `POST /v1/jobs/lime`, `GET /v1/jobs/{id}` | Slow explanations in the background |
| `GET /v1/caseload`, `/v1/queue` | Whom to see first; the queue keeps those already decided |
| `GET /v1/students/{id}`, `/narrative`, `/advice`, `/report.pdf` | One student: everything, in words, plans or on paper |
| `POST /v1/students/{id}/what-if` | The estimate if some habits changed. Saves nothing |
| `GET /v1/students/{id}/page` | What the student sees. No score in it |
| `POST /v1/decisions`, `/v1/students/{id}/contest`, `/v1/contests/{id}/answer` | Human oversight |
| `GET /v1/equity`, `/advice-quality`, `/privacy`, `/oversight`, `/monitoring` | Group results |
| `GET /healthz`, `/readyz`, `/metrics` | For your platform: alive, ready, Prometheus counts |

Each answer carries an `X-Request-ID`. A key may make 120 requests a minute
(`XAI_ED_RATE_LIMIT_PER_MINUTE`). The limit is counted per process.

## Getting students in

**From a CSV:** the columns are `student_id` and the ten features. A row with a mistake is left out and
reported with its line number. Nothing is repaired silently.

**From a learning platform's xAPI log:**

```bash
xai-ed events statements.json class.csv --start 2026-09-07 --weeks 6 --sessions 12 --practice 30 --roster ids.txt
```

Always pass the roster. A student who did nothing is not in the log, and may need help most. Students
are matched by account name; statements that name them by e-mail address are refused.

**LTI 1.3** (a button inside Canvas or Moodle) is not built. It must be registered with, and tested
against, a real platform.

## Check every new class

```bash
xai-ed monitor class.csv --model ebm --label "Autumn 2026"
```

It compares the class with the students the model was trained on: who they are, why they are flagged
and, if the file has a `mastery` column, whether the model was right. Changes that chance explains
are not reported. The history is in the equity review, under *New classes*.

| Verdict | Meaning | What to do |
|---|---|---|
| `ok` | No change that matters | Carry on |
| `watch` | The class or the reasons differ | Find out why. Check again with outcomes |
| `retrain` | The model is wrong about these students | **Stop using it.** Retrain first |

**Retrain** also when a record is measured in a new way, when the course changes, and at least once a
year. To retrain, run `make all` on the new data and compare the reports before switching. Each model
carries its data hash and code version; keep the old `outputs` folder until the new one has proved
itself.

**Beware of success.** If support works, flagged students do better, and the next model learns that
such students were never at risk. Record who got support (the decision log does) and take it into
account when you retrain.

## Logs

| File in `outputs/` | Holds | Keep |
|---|---|---|
| `oversight/log.jsonl` | Decisions, objections, answers | As long as a decision can be appealed |
| `audit/` | Who opened which student's data, and when | As your policy says |
| `monitoring/` | Every check of a class | While the model is in use |

`make clean` does not touch them. **Back them up**: they cannot be computed again. `xai-ed oversight`
checks that no decision was changed afterwards.

## Narratives

The sentences on the student page and in the briefs come from templates, in English, Spanish and
French. A language model can write them instead: set `XAI_ED_NARRATIVE_WRITER=module:function`. Every
sentence it writes is checked: each factor must be in the explanation, with the right direction, and
no score may appear on a student's page. If one check fails, the template is used. This sends a
student's explanation to whoever runs that model, so it is off by default and needs a data
agreement. **No language model has been tested with it, and native speakers have not yet reviewed
the Spanish and French.**

## What it cannot do yet

- It runs on one machine. Limits, jobs and logs are per process or per disk.
- Keys are its only login. For single sign-on, put a proxy in front.
- No advisor has used it with students. [The session guide](pilot/usability-sessions.md) is for that.
