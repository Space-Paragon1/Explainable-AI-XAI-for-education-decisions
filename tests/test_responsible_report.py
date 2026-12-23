"""test_responsible_report.py — Equity, advice and privacy in the report, and leaving them out."""

import json

import pytest

from xai_ed.pipeline import stage_advice, stage_equity, stage_privacy
from xai_ed.recourse import advice_path
from xai_ed.responsible_report import real_harms, report_advice, report_equity, report_privacy
from xai_ed.settings import Settings


def _tables(lines):
    """Every row of a table has as many cells as its head."""
    rows, count = [], None
    for line in "\n".join(lines).split("\n"):
        if line.startswith("|"):
            cells = line.count("|") - line.count("\\|")
            assert count in (None, cells), line
            count = cells
            rows.append(line)
        else:
            count = None
    return rows


def _load(run, name):
    return json.loads((run.settings.metrics_dir / f"{name}.json").read_text())


def test_the_report_carries_the_results(quality_run):
    equity = report_equity(_load(quality_run, "equity"), {})
    advice = report_advice(_load(quality_run, "advice"))
    text = "\n".join([*equity, *advice])
    assert len(_tables(equity)) > 10 and len(_tables(advice)) > 5
    for name in quality_run.models:
        assert f"| {name} |" in text
    assert "nan" not in text.lower() and "None" not in text


def test_privacy_on_records_with_gaps(pipeline_run):
    result = json.loads((pipeline_run.settings.metrics_dir / "privacy.json").read_text())
    lines = report_privacy(result)
    assert _tables(lines) and "nan" not in "\n".join(lines).lower()


def _models(**auc):
    """Three groups: ``a`` misses more, ``b`` flags less without need, ``c`` is tiny."""
    groups = {
        "a": {"n": 100, "tpr": 0.7, "fpr": 0.3},
        "b": {"n": 80, "tpr": 0.9, "fpr": 0.2},
        "c": {"n": 9, "tpr": 0.0, "fpr": 1.0},
    }
    return {
        name: {"metrics": {"roc_auc": value}, "fairness": {"g": {"group_metrics": groups}}}
        for name, value in auc.items()
    }


def test_harms_on_public_data():
    points = [
        {"label": "Early", "models": _models(rf=0.9)},
        {"label": "Late", "models": _models(rf=0.7, ebm=0.8)},
    ]
    data = {"title": "Somewhere", "demographics": {"g": "Group"}, "points": points}
    (row,) = real_harms({"datasets": {"x": data, "not_fetched": {"points": []}}})
    assert (row["point"], row["model"], row["label"]) == ("Late", "ebm", "Group")
    assert row["missed_support"] == pytest.approx(0.1) and row["most_missed"] == "a"
    assert row["stigma"] == pytest.approx(0.2) and row["most_needless"] == "a"
    assert row["n"] == 180  # the group of nine is not judged
    assert real_harms({}) == []


@pytest.mark.parametrize(
    ("stage", "switch", "name"),
    [
        (stage_equity, "run_equity", "equity"),
        (stage_advice, "run_advice", "advice"),
        (stage_privacy, "run_privacy", "privacy"),
    ],
)
def test_switched_off_leaves_no_earlier_result(tmp_path, stage, switch, name):
    """An old result would describe other models."""
    settings = Settings(data_dir=tmp_path, outputs_dir=tmp_path / "outputs", **{switch: False})
    old = [
        settings.metrics_dir / f"{name}.json",
        settings.outputs_dir / "figures" / "fairness_tradeoff.png",
        advice_path(settings.explanations_dir, "logreg"),
    ]
    for path in old:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    assert stage(settings) is None
    assert not old[0].exists()
    assert old[1].exists() == (name != "equity") and old[2].exists() == (name != "advice")
