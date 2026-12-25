# Your first class

From nothing to a class of simulated students in the web app. You type five commands and wait for one of them.

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), [Node](https://nodejs.org) 22 or newer and,
on macOS, `brew install libomp`.

## 1. Install

```bash
git clone https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions.git xai-ed
```

```bash
cd xai-ed && make install
```

## 2. Make a small class

```bash
make demo-class
```

This simulates 1,000 students, trains seven models, explains 200 students they have never seen and invents a few
decisions. It takes five to ten minutes, once. Everything goes to `outputs/demo`.

*The full class of 3,000 students, with every test in the README, is `make all`. That can take an hour.*

## 3. Open it

```bash
make web
```

```bash
XAI_ED_DATA_DIR=outputs/demo/data XAI_ED_OUTPUTS_DIR=outputs/demo/outputs make api
```

Open <http://localhost:8000/app/>. You are an administrator here, so the switch **Area** at the top right shows
you what each role sees.
**What is this?** beside it explains the pages and their words with one invented student.

## 4. Be an advisor for five minutes

1. **Caseload** lists the students the model would support, most pressing first. Open the first one.
2. **Why the model says this** gives the reasons. A reason that refitted models disagree on is marked.
3. Under **What to change**, read what the university can do first, and only then what the student could change.
4. **What if?** Move a habit and see the estimate change. Nothing is saved.
5. **Does S… get support?** Decide. If you go against the model, it asks you why, because those reasons show
   where the model is wrong.
6. One student has objected. Their case is at the top until somebody answers it, under **Objections to answer**.

Then look at a student's own page. It has no score, no label and no comparison with others.

## 5. Ask who is harmed

Change **Area** to Equity. *Who is harmed* shows, for each group, how many at-risk students were missed and how
many were flagged without need. In a class this small, many gaps could be chance, and the page says so.

## What next

- [Estimates for your own class list](your-class-list.md)
- [Use it from Python](from-python.md)
- [Before real students are involved](../responsible-use.md)
