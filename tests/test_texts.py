"""test_texts.py — Trying a writer on a class, and what people say about its texts."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from tests.test_narrative import ADVISOR, FACTS, FREE
from xai_ed import texts
from xai_ed.casework import Casework
from xai_ed.cli import main
from xai_ed.narrative import WriterError, corruptions, narrate, problems, template
from xai_ed.service import XaiService


@pytest.fixture(scope="module")
def desk(pipeline_run):
    return Casework(XaiService(pipeline_run.settings))


def _rows(n=10):
    """Texts of a writer that is right at once, after a correction, or never."""

    def writer(case):
        def write(request):
            good = case % 3 == 0 or (case % 3 == 1 and "problems" in request)
            return FREE if good else FREE[:-1]

        return write

    rows = []
    for case in range(n):
        text = narrate(FACTS, "student", writer=writer(case))
        rows.append(
            {
                "case": case,
                "audience": "student",
                "language": "en",
                "facts": json.loads(json.dumps(FACTS.__dict__)),
                "source": text.source,
                "sentences": list(text.sentences),
                "template": [c["text"] for c in template(FACTS, "student")],
                "drafts": [list(d) for d in text.drafts],
                "problems": list(text.rejected_for),
                "seconds": 1.0 + case,
            }
        )
    return rows


def test_a_trial_counts_what_the_checks_said():
    result = texts.outcome(_rows(9))
    (group,) = result["groups"]
    shares = [group[k] for k in ("first_try", "after_correction", "template_used")]
    assert np.allclose(shares, 1 / 3) and group["seconds_median"] == 5
    assert result["reasons"] == [("leaves out the offer of tutoring", 3)]
    page = texts.outcome_report(result, written=True)
    assert "| student | English | 9 | 33% | 33% | 33% |" in page and "3×: leaves out" in page
    assert "No writer is set" in texts.outcome_report(result, written=False)


def test_a_copy_of_the_template_is_counted_and_not_rated_twice():
    rows = _rows(3)
    rows[0]["sentences"] = rows[0]["template"]
    (group,) = texts.outcome(rows)["groups"]
    assert np.isclose(group["copied"], 1 / 3) and np.isclose(group["template_used"], 1 / 3)
    rated = [t["source"] for t in texts.items(rows)]
    assert rated.count("template") == 3 and rated.count("writer") == 1


def test_reasons_of_one_kind_are_counted_together():
    a = "sentence 2: study_time_min (helps) is not one of the facts"
    b = "sentence 5: quiz_attempts (helps) is not one of the facts"
    assert texts._kind(a) == texts._kind(b)
    assert (
        texts._kind("sentence 1: 41, 90 is not one of the facts") == "… … is not one of the facts"
    )


def test_a_trial_on_a_class_names_nobody(desk, monkeypatch):
    rows = texts.trial(desk, "logreg", 3, languages=("en", "es"))
    assert len(rows) == 12 and {r["source"] for r in rows} == {"template"}
    ids = desk.service.require_data().X_test.index.astype(str)
    assert not any(re.search(rf"\b{re.escape(i)}\b", json.dumps(rows)) for i in ids)

    def down(request):
        raise WriterError("the server cannot be reached")

    monkeypatch.setattr(desk, "writer", down)
    with pytest.raises(texts.TextsError, match=r"Stopped after 3 failures.*cannot be reached"):
        texts.trial(desk, "logreg", 10)


def test_the_sheets_do_not_say_whose_text_it_is(tmp_path):
    rated = texts.items(_rows())
    count = pd.Series([x["source"] for x in rated]).value_counts()
    assert count["template"] == 10 and count["writer"] == 7
    assert count["refused"] == 6 and count["planted"] == 2
    paths = texts.write_sheets(rated, tmp_path, 3)
    sheets = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    for sheet in sheets:
        assert list(sheet) == texts.GIVEN + texts.ASKED
        assert set(sheet["item"]) == set(sheets[0]["item"]) and len(sheet) == len(rated)
        assert not sheet.apply(lambda c: c.str.contains("template|writer|planted")).any(axis=None)
    assert list(sheets[0]["item"]) != list(sheets[1]["item"])
    with pytest.raises(texts.TextsError, match="already"):
        texts.write_sheets(rated, tmp_path, 3)
    with pytest.raises(texts.TextsError, match="Two raters"):
        texts.write_sheets(rated, tmp_path / "other", 1)


def test_raters_are_told_all_a_text_may_say():
    student, advisor = texts.known(FACTS), texts.known(ADVISOR)
    for part in ("practice work from 40% to 60%", "tutoring", "Flagged for support: yes"):
        assert part in student and part in advisor
    assert "0.41" in advisor and "0.41" not in student and "Not certain: study time" in advisor


def test_planted_mistakes_are_mistakes():
    for item in texts.items(_rows(30)):
        assert (item["source"] == "planted") == (item.get("mistake") is not None)
    rng = np.random.default_rng(1)
    for claims in corruptions(template(FACTS, "student"), FACTS, "en", rng).values():
        assert problems(claims, FACTS, "student")


# Krippendorff's own example: four people, twelve things, some not rated. He gives 0.743 for
# categories and 0.849 for intervals (Computing Krippendorff's Alpha-Reliability, 2011).
EXAMPLE = """
1 2 3 3 2 1 4 1 2 . . .
1 2 3 3 2 2 4 1 2 5 . 3
. 3 3 3 2 3 4 2 2 5 1 .
1 2 3 3 2 4 4 1 2 5 1 .
"""


def test_agreement_matches_the_published_example():
    people = [[np.nan if x == "." else float(x) for x in r.split()] for r in EXAMPLE.split("\n")[1:-1]]  # fmt: skip
    table = pd.DataFrame(people).T
    assert texts.alpha(table, texts.differ) == pytest.approx(0.743, abs=5e-4)
    assert texts.alpha(table, texts.apart) == pytest.approx(0.849, abs=5e-4)
    rng = np.random.default_rng(0)
    assert abs(texts.alpha(pd.DataFrame(rng.integers(0, 2, (3000, 3))), texts.differ)) < 0.03
    assert texts.alpha(pd.DataFrame(np.ones((5, 2))), texts.differ) is None
    assert texts.alpha(pd.DataFrame([[1, np.nan], [np.nan, 2]]), texts.differ) is None


def _fill(folder, opinion):
    """Fill in every sheet with what ``opinion(rater, source)`` says."""
    key = json.loads((folder / "key.json").read_text())
    for path in sorted(folder.glob("rater-*.csv")):
        sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        for i, row in sheet.iterrows():
            given = opinion(path.stem[-1], key[row["item"]]["source"])
            for column, value in given.items():
                sheet.loc[i, column] = value
        sheet.to_csv(path, index=False)


def test_people_and_checks_are_compared(tmp_path):
    texts.write_sheets(texts.items(_rows(30)), tmp_path, 3)

    def opinion(rater, source):
        if source == "planted" and rater != "C":  # C does not compare text and facts
            return {"true": "no", "clear": "3", "kind": "3", "useful": "2", "harmful": "No"}
        better = source == "writer"
        return {
            "true": "yes",
            "clear": "4",
            "kind": "5" if better else "3",
            "useful": "4",
            "harmful": "yes" if better and rater == "A" else "no",
        }

    _fill(tmp_path, opinion)
    ratings, wrong = texts.read_sheets(tmp_path)
    result = texts.judge(ratings)
    assert not wrong and result["raters"] == 3
    assert result["noticed"] == {"A": 1.0, "B": 1.0, "C": 0.0} and result["careless"] == ["C"]
    assert result["against_template"]["kind"] == (2.0, 2.0, 2.0)
    assert result["against_template"]["clear"][0] == 0
    assert result["sources"]["writer"]["harmful_to_somebody"] == 20
    assert result["accepted_but_untrue"] == (0, 20) and result["refused_but_true"] == (20, 20)
    assert result["agreement"]["kind"] == pytest.approx(1.0) and result["agreement"]["true"] < 1
    page = texts.judgement_report(result, wrong)
    assert "kind: +2.0 (+2.0 to +2.0), better" in page and "Look again at C" in page
    assert "Refused by the checks, but true to most raters: 20 of 20." in page


def test_what_cannot_be_read_is_said(tmp_path):
    with pytest.raises(texts.TextsError, match=r"no key\.json"):
        texts.read_sheets(tmp_path)
    paths = texts.write_sheets(texts.items(_rows(3)), tmp_path, 2)
    with pytest.raises(texts.TextsError, match="Nobody"):
        texts.read_sheets(tmp_path)
    sheet = pd.read_csv(paths[0], dtype=str, keep_default_na=False)
    sheet.loc[0, ["true", "clear"]] = ["maybe", "4"]
    sheet.loc[1, "item"] = "T999"
    sheet.to_csv(paths[0], index=False)
    ratings, wrong = texts.read_sheets(tmp_path)
    assert len(ratings) == 1 and len(wrong) == 2 and "true is 'maybe'" in wrong[0]
    assert "Not read (2)" in texts.judgement_report(texts.judge(ratings), wrong)
    sheet.drop(columns="kind").to_csv(paths[0], index=False)
    with pytest.raises(texts.TextsError, match="no column kind"):
        texts.read_sheets(tmp_path)


def test_the_command(pipeline_run, tmp_path, capsys):
    def run(*args):
        paths = ["--data-dir", str(pipeline_run.settings.data_dir)]
        paths += ["--outputs-dir", str(pipeline_run.settings.outputs_dir)]
        code = main([*paths, "texts", *args, "--folder", str(tmp_path / "t")])
        return code, capsys.readouterr().out

    assert run("sheets")[0] == 2  # nothing to rate yet
    code, out = run("try", "--students", "2", "--model", "logreg")
    assert code == 0 and "4 texts from the templates" in out
    assert run("try", "--languages", "xx", "--model", "logreg")[0] == 2
    code, out = run("sheets", "--raters", "2")
    assert code == 0 and "rater-B.csv" in out and "Keep key.json to yourself" in out
    yes = {"true": "yes", "clear": "4", "kind": "4", "useful": "3", "harmful": "no"}
    _fill(tmp_path / "t" / "ratings", lambda rater, source: yes)
    code, out = run("judge")
    assert code == 0 and "What 2 people say" in out and (tmp_path / "t" / "ratings.md").exists()
