"""
test_datasets.py — The dataset interface and its adapters.

Everything runs on small made-up files in the real formats (``fake_datasets``), so nothing
is downloaded. The checks that matter most are about time: nothing recorded after a
prediction point may change what a model sees at it.
"""

import dataclasses
import hashlib
import io
import sys
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandera")

from tests.fake_datasets import oulad_tables, uci_frame, write_oulad, write_uci
from xai_ed import cli
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.datasets import (
    BUILT_IN,
    DatasetAdapter,
    DatasetError,
    DatasetSpec,
    Demographic,
    Feature,
    PredictionPoint,
    SourceFile,
    adapters,
    check_table,
    fetch,
    load_tables,
    missing_files,
    oulad,
    synthetic,
    uci_student,
)
from xai_ed.settings import Settings

# ── The interface ─────────────────────────────────────────────────────────────


def _spec(**changes):
    base = {
        "key": "college",
        "title": "A college",
        "summary": "",
        "at_risk": "failed",
        "features": (
            Feature("score", "Score", "", 0, 100),
            Feature("gap", "Gap", "", nullable=True),
        ),
        "demographics": (
            Demographic("gender", "Gender", ("a", "b")),
            Demographic("income", "Income"),
        ),
        "points": (PredictionPoint("now", "Now", ("score", "gap")),),
        "evaluation": "cross_validation",
    }
    return DatasetSpec(**{**base, **changes})


def _frame(n=6):
    return pd.DataFrame(
        {
            "student_id": [f"s{i}" for i in range(n)],
            "score": np.linspace(0, 100, n),
            "gap": [np.nan, *range(n - 1)],
            "gender": ["a", "b"] * (n // 2),
            "income": np.arange(n),
            "mastery": [0, 1] * (n // 2),
        }
    )


def test_a_valid_table_is_accepted_and_ordered():
    spec = _spec()
    shuffled = _frame()[["mastery", "income", "gap", "student_id", "gender", "score"]]
    table = check_table(spec, spec.points[0], shuffled)
    assert list(table.X.columns) == ["score", "gap"]
    assert table.X.dtypes.eq(float).all()
    assert list(table.demographics.columns) == ["gender", "income"]
    assert list(table.frame.index) == list(_frame()["student_id"])
    assert (table.frame["person_id"] == table.frame["student_id"]).all(), "one row per person"


def test_every_problem_is_reported_at_once():
    spec = _spec()
    bad = _frame().drop(columns="income").assign(gender="c", extra=1)
    bad.loc[0, "score"] = 140
    bad.loc[1, "student_id"] = "s0"
    with pytest.raises(DatasetError) as err:
        check_table(spec, spec.points[0], bad)
    message = str(err.value)
    for expected in ("income", "'gender'", "extra", "'score'", "'student_id'", "A college, Now"):
        assert expected in message, expected


@pytest.mark.parametrize(
    "change",
    [
        {"score": np.nan},  # a gap where none is allowed
        {"score": "high"},  # text where a number is expected
        {"gap": np.inf},
        {"mastery": 2},
        {"mastery": 1},  # nobody at risk: nothing to learn
    ],
)
def test_bad_values_are_refused(change):
    spec = _spec()
    with pytest.raises(DatasetError):
        check_table(spec, spec.points[0], _frame().assign(**change))


@pytest.mark.parametrize(
    "change, match",
    [
        ({"demographics": (Demographic("score", "Score"),)}, "never for training"),
        ({"points": (PredictionPoint("now", "Now", ("nope",)),)}, "undeclared"),
        ({"points": ()}, "at least one"),
        ({"features": (Feature("mastery", "", ""),)}, "reserved"),
        ({"features": (Feature("score", "", ""), Feature("score", "", ""))}, "duplicate"),
    ],
)
def test_a_spec_that_makes_no_sense_is_refused(change, match):
    with pytest.raises(DatasetError, match=match):
        _spec(**change)


def test_built_in_specs_keep_demographics_out_of_the_features():
    for adapter in BUILT_IN:
        used = {f for p in adapter.spec.points for f in p.features}
        assert not used & {d.name for d in adapter.spec.demographics}
        assert used == {f.name for f in adapter.spec.features}, "every feature is used somewhere"


def test_your_own_dataset_plugs_in(monkeypatch):
    module = types.ModuleType("my_college")
    module.ADAPTER = DatasetAdapter(_spec(), lambda folder: {"now": _frame()})
    module.SAME_NAME = DatasetAdapter(_spec(key="oulad"), lambda folder: {})
    module.WRONG_POINTS = DatasetAdapter(_spec(), lambda folder: {"later": _frame()})
    module.NOT_ONE = 3
    monkeypatch.setitem(sys.modules, "my_college", module)

    known = adapters(Settings(dataset_adapters=["my_college:ADAPTER"]))
    assert list(known) == ["synthetic", "oulad", "uci_student", "college"]
    assert len(load_tables(known["college"], None)["now"].frame) == 6
    for path, match in [
        ("my_college:SAME_NAME", "already"),
        ("my_college:NOT_ONE", "not a DatasetAdapter"),
        ("my_college:MISSING", "Cannot load"),
        ("no_such_module:ADAPTER", "Cannot load"),
    ]:
        with pytest.raises(DatasetError, match=match):
            adapters(Settings(dataset_adapters=[path]))
    with pytest.raises(DatasetError, match="prediction points"):
        load_tables(module.WRONG_POINTS, None)


# ── Fetching ──────────────────────────────────────────────────────────────────


def _source(content=b"some data", **changes):
    good = {
        "name": "data.zip",
        "url": "https://example.org/data.zip",
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    return _spec(files=(SourceFile(**{**good, **changes}),))


def _opener(content, calls):
    def open_(url, timeout):
        calls.append(url)
        return io.BytesIO(content)

    return open_


def test_fetch_keeps_a_file_that_checks_out_and_downloads_it_once(tmp_path):
    calls: list[str] = []
    spec, folder = _source(), tmp_path / "college"
    assert [f.name for f in missing_files(spec, folder)] == ["data.zip"]
    for _ in range(2):
        (path,) = fetch(spec, folder, _opener(b"some data", calls))
    assert path.read_bytes() == b"some data"
    assert calls == ["https://example.org/data.zip"]
    assert missing_files(spec, folder) == []


@pytest.mark.parametrize("content", [b"evil data", b"some data and much more", b"some"])
def test_fetch_never_keeps_the_wrong_file(tmp_path, content):
    with pytest.raises(DatasetError, match="not the expected file"):
        fetch(_source(), tmp_path, _opener(content, []))
    assert list(tmp_path.iterdir()) == []


def test_fetch_never_overwrites_and_needs_https(tmp_path):
    (tmp_path / "data.zip").write_bytes(b"mine")
    with pytest.raises(DatasetError, match="Move it away"):
        fetch(_source(), tmp_path, _opener(b"some data", []))
    assert (tmp_path / "data.zip").read_bytes() == b"mine"
    with pytest.raises(DatasetError, match="https"):
        fetch(_source(url="http://example.org/data.zip"), tmp_path / "new", _opener(b"", []))
    with pytest.raises(DatasetError, match="no files"):
        fetch(_spec(), tmp_path)


def test_built_in_sources_are_pinned():
    for adapter in (oulad.ADAPTER, uci_student.ADAPTER):
        assert adapter.spec.licence == "CC BY 4.0" and adapter.spec.citation
        for f in adapter.spec.files:
            assert f.url.startswith("https://archive.ics.uci.edu/")
            assert len(f.sha256) == 64 and f.size > 0


# ── UCI Student Performance ───────────────────────────────────────────────────


def test_uci_grades_appear_only_once_they_exist(tmp_path):
    raw = write_uci(tmp_path)
    tables = load_tables(uci_student.ADAPTER, tmp_path)
    grades = {k: [c for c in t.X if "grade" in c] for k, t in tables.items()}
    assert grades == {
        "start": [],
        "period_1": ["period_1_grade"],
        "period_2": ["period_1_grade", "period_2_grade"],
    }
    for t in tables.values():
        assert "absences" not in t.frame, "the whole year's total is not known in advance"
        assert (t.y.to_numpy() == (raw["G3"] >= 10)).all()
    assert tables["start"].X["past_failures"].max() == 3


def test_uci_reads_the_archive_as_downloaded(tmp_path):
    write_uci(tmp_path / "loose")
    inner, outer = io.BytesIO(), tmp_path / "zipped" / "student_performance.zip"
    with zipfile.ZipFile(inner, "w") as z:
        z.write(tmp_path / "loose" / "student-por.csv", "student-por.csv")
    outer.parent.mkdir()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("student.zip", inner.getvalue())
    loose = load_tables(uci_student.ADAPTER, tmp_path / "loose")
    zipped = load_tables(uci_student.ADAPTER, tmp_path / "zipped")
    for key in loose:
        pd.testing.assert_frame_equal(loose[key].frame, zipped[key].frame)
    assert [p.name for p in outer.parent.iterdir()] == [outer.name], "nothing is unpacked"


def test_a_source_file_in_another_format_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tables(uci_student.ADAPTER, tmp_path)
    df = uci_frame()
    df.loc[3, "G1"] = 25
    df.drop(columns="sex").to_csv(tmp_path / "student-por.csv", sep=";", index=False)
    with pytest.raises(DatasetError, match=r"student-por\.csv.*sex.*G1.*25"):
        load_tables(uci_student.ADAPTER, tmp_path)
    (tmp_path / "student-por.csv").unlink()
    (tmp_path / "student_performance.zip").write_bytes(b"not a zip")
    with pytest.raises(DatasetError, match="does not hold"):
        load_tables(uci_student.ADAPTER, tmp_path)


# ── OULAD ─────────────────────────────────────────────────────────────────────


def _read(folder, tables):
    write_oulad(folder, tables)
    return {k: t.frame for k, t in load_tables(oulad.ADAPTER, folder).items()}


@pytest.fixture(scope="module")
def oulad_run(tmp_path_factory):
    tables = oulad_tables()
    return tables, _read(tmp_path_factory.mktemp("oulad"), tables)


@pytest.mark.parametrize("week", oulad.WEEKS)
def test_oulad_never_sees_the_future(oulad_run, tmp_path, week):
    """Delete or change every record dated from the cutoff on: that week's table is the same."""
    tables, frames = oulad_run
    cutoff = 7 * week
    past = {k: v.copy() for k, v in tables.items()}
    past["studentVle.csv"] = past["studentVle.csv"].query("date < @cutoff")
    late = past["studentAssessment.csv"]["date_submitted"] >= cutoff
    past["studentAssessment.csv"].loc[late, "score"] = 0
    past["studentAssessment.csv"].loc[late, "date_submitted"] += 100
    # A tutor's mark handed in less than 14 days ago is not back yet
    tutor = past["studentAssessment.csv"]["id_assessment"] % 100 > 0
    recent = past["studentAssessment.csv"]["date_submitted"] >= cutoff - 14
    past["studentAssessment.csv"].loc[tutor & recent, "score"] = 0
    # Whoever leaves later leaves on another day
    left = pd.to_numeric(past["studentRegistration.csv"]["date_unregistration"], errors="coerce")
    past["studentRegistration.csv"].loc[left >= cutoff, "date_unregistration"] = 300
    pd.testing.assert_frame_equal(_read(tmp_path, past)[f"week_{week}"], frames[f"week_{week}"])


def test_oulad_features_match_a_direct_count(oulad_run):
    tables, frames = oulad_run
    clicks, handed = tables["studentVle.csv"], tables["studentAssessment.csv"]
    frame = frames["week_4"]
    for sid in frame.index[::15]:
        module, run, student = sid.split("-")
        mine = clicks[
            (clicks.code_module == module)
            & (clicks.code_presentation == run)
            & (clicks.id_student == int(student))
            & (clicks.date < 28)
        ]
        first_task = 100 * [("AAA", "2013J"), ("AAA", "2014J"), ("BBB", "2013J"), ("BBB", "2014J")].index((module, run))  # fmt: skip
        done = handed[
            (handed.id_student == int(student))
            & handed.id_assessment.between(first_task, first_task + 3)
            & (handed.date_submitted < 28)
        ]
        row = frame.loc[sid]
        assert row["active_days"] == pytest.approx(mine[mine.date >= 0].date.nunique() / 28)
        assert row["early_days"] == mine[mine.date < 0].date.nunique()
        assert row["tasks_handed_in"] == len(done)
        assert row["due_handed_in"] == pytest.approx(len(done) / 2), "two are due by day 28"
        back = done[(done.id_assessment == first_task) | (done.date_submitted + 14 < 28)]
        assert row["mean_mark"] == pytest.approx(back.score.mean(), nan_ok=True)
        if len(mine):
            assert row["days_since_active"] == 27 - mine.date.max()


def test_oulad_predicts_only_students_still_enrolled(oulad_run):
    tables, frames = oulad_run
    reg = tables["studentRegistration.csv"]
    ids = reg.code_module + "-" + reg.code_presentation + "-" + reg.id_student.astype(str)
    left = pd.to_numeric(reg.date_unregistration, errors="coerce").set_axis(ids)
    for week in oulad.WEEKS:
        gone = set(left.index[left < 7 * week])
        assert gone and not gone & set(frames[f"week_{week}"].index)
        assert set(frames[f"week_{week}"].index) == set(ids) - gone


def test_oulad_ranks_clicks_within_the_course_run(oulad_run):
    _, frames = oulad_run
    frame = frames["week_8"]
    course = np.where(frame["course_AAA"] == 1, "AAA", "BBB")
    means = frame.groupby([course, frame["cohort"]])["clicks"].mean()
    assert np.allclose(means, 0.5), "a rank is relative to the student's own course run"
    assert frame["clicks"].between(0, 1, inclusive="neither").all()


def test_oulad_handles_the_quirks_of_the_files(tmp_path):
    tables = oulad_tables()
    info, reg = tables["studentInfo.csv"], tables["studentRegistration.csv"]
    unknown = info.index[info.final_result == "Withdrawn"][0]
    reg.loc[unknown, "date_unregistration"] = "?"  # withdrew, nobody knows when
    late = info.index[info.final_result == "Pass"][0]
    reg.loc[late, "date_registration"] = 20  # joined after week 2
    frames = _read(tmp_path, tables)
    name = lambda i: "-".join(str(v) for v in info.loc[i, oulad.ENROLMENT])  # noqa: E731
    assert not any(name(unknown) in f.index for f in frames.values())
    assert name(late) not in frames["week_2"].index
    assert frames["week_4"].loc[name(late), "registered_days_before"] == -20
    band = info.imd_band.set_axis([name(i) for i in info.index])
    groups = frames["week_2"]["deprivation"]
    assert (groups[band[groups.index] == "10-20"] == "most deprived fifth").all()
    assert groups[band[groups.index] == "?"].isna().all()


# ── The simulated course, and the command line ────────────────────────────────


def test_the_simulated_course_uses_the_same_interface(pipeline_run):
    table = load_tables(synthetic.ADAPTER, pipeline_run.settings.data_dir)["window"]
    assert list(table.X.columns) == FEATURE_COLUMNS
    assert table.X.isna().any().any(), "records missing not at random are allowed"
    assert set(table.demographics["gender"]) <= {"female", "male", "non-binary"}


def test_cli_lists_checks_and_fetches(tmp_path, capsys, monkeypatch):
    common = ["--data-dir", str(tmp_path), "--log-level", "CRITICAL"]
    write_uci(tmp_path / "external" / "uci_student")
    assert cli.main(["datasets", *common]) == 0
    assert "oulad         not here" in capsys.readouterr().out
    assert cli.main(["datasets", "--check", "uci_student", *common]) == 0
    assert "uci_student, start: 160 rows, 9 features" in capsys.readouterr().out
    assert cli.main(["datasets", "--check", "oulad", *common]) == 2, "not downloaded"
    assert cli.main(["fetch", "nothing", *common]) == 2
    assert cli.main(["fetch", "synthetic", *common]) == 2, "nothing to download"

    spec = _source()
    college = types.ModuleType("college")
    college.ADAPTER = DatasetAdapter(dataclasses.replace(spec, licence="CC0"), lambda f: {})
    monkeypatch.setitem(sys.modules, "college", college)
    monkeypatch.setenv("XAI_ED_DATASET_ADAPTERS", '["college:ADAPTER"]')
    target = tmp_path / "external" / "college" / "data.zip"
    target.parent.mkdir()
    target.write_bytes(b"some data")  # already here: no download
    assert cli.main(["fetch", "college", *common]) == 0
    out = capsys.readouterr().out
    assert "https://example.org/data.zip" in out and "Licence: CC0" in out


def test_the_example_in_the_docs_works(tmp_path, monkeypatch):
    """docs/datasets.md: its adapter reads its file, and the benchmark runs on it."""
    from pathlib import Path

    from xai_ed.benchmark import run_benchmarks

    text = (Path(__file__).resolve().parents[1] / "docs" / "datasets.md").read_text()
    (tmp_path / "my_college.py").write_text(text.split("```python\n")[1].split("```")[0])
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setitem(sys.modules, "my_college", None)
    del sys.modules["my_college"]

    rng = np.random.default_rng(0)
    n = 240
    attended = rng.integers(0, 13, n)
    folder = tmp_path / "data" / "external" / "my_college"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": [f"{i:03d}" for i in range(n)],
            "year": ["2024", "2025"] * (n // 2),
            "sessions_attended_by_week_4": attended,
            "homework_mean_by_week_4": np.where(rng.random(n) < 0.2, np.nan, 40 + 4 * attended),
            "gender": rng.choice(["female", "male", "other"], n),
            "passed": attended + rng.normal(0, 3, n) > 5,
        }
    ).to_csv(folder / "students.csv", index=False)
    cfg = Settings(
        data_dir=tmp_path / "data",
        dataset_adapters=["my_college:ADAPTER"],
        benchmark_datasets=["my_college"],
        benchmark_models=["logreg", "scorecard"],
        bootstrap_samples=100,
        workers=1,
    )
    result = run_benchmarks(cfg)["datasets"]["my_college"]
    assert result["status"] == "evaluated" and result["latest_cohort"] == "2025"
    assert result["points"][0]["models"]["logreg"]["metrics"]["roc_auc"] > 0.8
