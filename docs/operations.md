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

**From a learning platform's log**, xAPI or Caliper 1.2:

```bash
xai-ed events log.json class.csv --start 2026-09-07 --weeks 6 --sessions 12 --practice 30 --roster ids.txt
```

Always pass the roster. A student who did nothing is not in the log, and may need help most. Students
are matched by account name (xAPI) or by the number the institution gave them (Caliper). Events that name
them by e-mail address are refused. **Caliper has no events for attendance and hints.** Those two columns
stay empty, and the command says so: fill them in yourself.

## Open it from Canvas or Moodle

With LTI 1.3, people open XAI-ED from their course page and need no key: the platform says who they are.
Students get their own page. Being a teacher in some course opens nothing. Staff who may see other people's
students are listed in a file, with a role.

**It works from a real Moodle, versions 4.5 and 5.3 (tried on 25 Dec 2026), and from a real Canvas, built from its
source as of 20 May 2026 (tried on 27 Dec 2026).** In each of the three, five invented people opened XAI-ED from the
course page with Chrome:

| Who | What happened |
|---|---|
| A student of the class | Got their own page; another student's page and the caseload stayed shut |
| An advisor on the list | Got the caseload |
| A teacher who is not on the list | Turned away |
| A student of another class | Turned away |
| A student without an ID number | Turned away |

A launch could not be used twice. Moodle passed on no name and no e-mail address. Canvas passed on the name but no
e-mail address, and the name did not turn up in XAI-ED's log or files.

All three were new installations with one course. The Canvas that Instructure runs for universities has not been
tried. Yours has its own settings, so try it with invented students first. The workflow
[`trials.yml`](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/.github/workflows/trials.yml),
started by hand, repeats this trial.

1. Write the file. The three `canvas` addresses below are the ones for
   [Canvas run by Instructure](https://developerdocs.instructure.com/services/canvas/external-tools/lti/file.lti_launch_overview).
   Everything else, and all of it for your own Canvas, comes from the platform's administrator. For a Moodle at
   `https://moodle.example.edu`, that address is the `issuer`, the `login_url` is `/mod/lti/auth.php` there and
   the `keys_url` is `/mod/lti/certs.php`; the tool's details in Moodle show the client ID and the deployment ID:

```json
{
  "url": "https://xai-ed.example.edu",
  "platforms": [
    {
      "name": "canvas",
      "issuer": "https://canvas.instructure.com",
      "client_id": "10000000000001",
      "deployments": ["1:abc"],
      "login_url": "https://sso.canvaslms.com/api/lti/authorize_redirect",
      "keys_url": "https://sso.canvaslms.com/api/lti/security/jwks",
      "staff": {"T17": "advisor", "T03": "equity"}
    }
  ]
}
```

2. Point `XAI_ED_LTI_FILE` at it. This prints the four addresses to enter in Canvas or Moodle, and checks that
   the platform's keys can be read:

```bash
xai-ed lti
```

3. Set the link to **open in a new window**. The pages refuse to be shown inside another site's page, because
   somebody could lay a trap over them.

**Who is who.** A person is the number that the platform passes on from the student information system
(`lis.person_sourcedid`). It must be the `student_id` of the class list; staff are listed by the same number. In
Canvas, the tool's privacy level must let it through. Choose `name_only`: `anonymous` holds the number back, and
`public` also sends the e-mail address. **Canvas then always sends the person's name along with the number.** XAI-ED
does not use, store or log it, but it does arrive, so your data protection officer should know. In Moodle, it is the
**ID number** in a person's profile, and the tool needs neither names nor e-mail addresses.

If your platform cannot send it, set `"number_from": "custom"` and add the parameter `student_id` to the tool, but
only where teachers cannot change that parameter: they could enter another student's number. **Do not do this in
Canvas.** There, somebody who may manage a course's assignments and tools can give a link
[parameters of its own](https://developerdocs.instructure.com/services/canvas/resources/lti_resource_links), and
these win over the tool's. Staff are then listed by the platform's own name for their account, never by that
parameter. If somebody is turned away, the log says which name to enter.

**With this file set, nobody gets in without a key or a launch.** A visit lasts eight hours. Visits are kept in the
memory of one process, so run one, and everyone starts again from the course page after a restart. A launch
that is turned away is in the log as `launch_refused`, with the reason.

**Try it here** without Canvas or Moodle: `make lti-platform` starts the stand-in. In another terminal:

```bash
XAI_ED_LTI_FILE=outputs/lti.json make api
```

Then open <http://127.0.0.1:9000>. The stand-in lets anybody in as anybody, so never use it on a server.

## Run the study

The [study protocol](study/protocol.md#run-it) says how. While `XAI_ED_STUDY_DIR` is set, the study at
`/app/#/study` needs no key, and everything else needs one. Run it apart from the system that advisors use.
`make study` writes no list of visitors; see that the proxy in front of it does not either.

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
| `study/` | The cases of the study and people's answers, without names | As the ethics board says |

`make clean` does not touch them. **Back them up**: they cannot be computed again. `xai-ed oversight`
checks that no decision was changed afterwards.

## Narratives

The sentences on the student page and in the briefs come from templates, in English, Spanish and
French. A language model can write them instead. It is off by default.

**The safest choice is a model on your own computer**, for example with [Ollama](https://ollama.com): then no
student's explanation leaves it. Any server that speaks the common `/chat/completions` format works:

```bash
export XAI_ED_WRITER_URL=http://localhost:11434/v1 XAI_ED_WRITER_MODEL=the-model-you-installed
```

A model run by somebody else needs a data agreement, an address with `https`, and a key in a file
(`XAI_ED_WRITER_KEY_FILE`). It gets the factors, the steps and the support on offer, and for an advisor's text
the estimate. It never gets a name or a student ID.

What keeps a mistake from reaching a student:

- The first sentence, and for students the last, always come from the template.
- Every other sentence is checked: each factor must be in the explanation, with the right direction. Nothing
  may be added, such as a tutor the university does not have, and nothing important left out. A student's text
  may hold no score.
- A refused text goes back once, with the reasons. If the second one fails too, or the server does not answer
  in time, the template is used.

Before you switch it on for students, [have people judge its texts](pilot/text-ratings.md). For anything
else, write a function of your own and set `XAI_ED_NARRATIVE_WRITER=module:function`; the checks are the same.

Three open models were tried on 25 Dec 2026, in English and on simulated students
([results](pilot/text-ratings.md#what-three-models-did)). In short:

- **For advisors, keep the template.** The models copied it, or did worse.
- **For students, one of the three is worth rating:** `qwen2.5:7b` worded 19 of 20 texts itself.
- **The checks are not enough on their own.** They had accepted some wrong statements. Those are now refused,
  but there may be others.
- **Allow for the time.** Without a graphics card a text typically took 14 to 107 seconds, depending on the model.
  XAI-ED waits 30 before it uses the template. `XAI_ED_WRITER_TIMEOUT` changes that.

**No person has rated the texts yet, and native speakers have not reviewed the Spanish and French.**

## A public demonstration

`XAI_ED_DEMO=true` opens everything to everybody, refuses whatever would be saved, and writes no list of requests. It
starts only with simulated students. `make demo` shows it on your own computer, and
[Publishing](releasing.md#the-public-demonstration) says how to put it online.

## What it cannot do yet

- It runs on one machine. Limits, jobs and logs are per process or per disk.
- People get in with a key or from Canvas or Moodle. For any other single sign-on, put a proxy in front.
- It sends nothing back to Canvas or Moodle, such as a grade.
- No advisor has used it with students. [The session guide](pilot/usability-sessions.md) is for that.
