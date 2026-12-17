"""Weekly records, prediction time and the timeline: exact at week 6, nothing from the future."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, TRUE_P_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.settings import Settings
from xai_ed.timeline import _no_significant_loss_from, run_timeline, weekly_matches
from xai_ed.translator import summarize_for_instructor
from xai_ed.weekly import (
    MEAN_FEATURES,
    STATIC_FEATURES,
    WEEKLY_COLUMNS,
    WINDOW_WEEKS,
    features_at_week,
    weekly_records,
)

SCENARIOS = ["baseline", "new_cohort", "device_loan"]


@pytest.fixture(scope="module")
def cohort():
    df = generate_student_dataset(n=2000, seed=42)
    return df, weekly_records(df, 42)


# ── The records ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize(("n", "seed"), [(300, 1), (1000, 42)])
def test_week_6_reproduces_every_feature_exactly(scenario, n, seed):
    df = generate_student_dataset(n=n, seed=seed, scenario=scenario)
    at_6 = features_at_week(df, weekly_records(df, seed), WINDOW_WEEKS)
    pd.testing.assert_frame_equal(at_6, df)


def test_records_stay_in_bounds(cohort):
    _, weekly = cohort
    assert list(weekly.columns) == WEEKLY_COLUMNS
    assert len(weekly) == 2000 * WINDOW_WEEKS
    assert sorted(weekly["week"].unique()) == list(range(1, WINDOW_WEEKS + 1))
    for col, _, _, (lo, hi), _ in MEAN_FEATURES.values():
        assert weekly[col].between(lo, hi).all(), col
    assert (weekly["quiz_attempts"] >= 0).all()
    assert weekly["quiz_attempts"].dtype.kind == "i"
    assert weekly["days_since_last_activity"].between(0, 30).all()
    assert not np.signbit(weekly.select_dtypes("number").to_numpy()).any()  # no "-0.0"


def test_records_are_reproducible_and_seeded(cohort):
    df, weekly = cohort
    pd.testing.assert_frame_equal(weekly_records(df, 42), weekly)
    assert not weekly_records(df, 43).equals(weekly)


def test_the_committed_dataset_is_unchanged():
    """Weekly draws use their own stream: the simulator's students are untouched."""
    csv = generate_student_dataset(n=3000, seed=42).to_csv(index=False)
    with open("data/student_data.csv", "rb") as f:
        assert hashlib.sha256(csv.encode()).hexdigest() == hashlib.sha256(f.read()).hexdigest()


# ── What is known at week k ───────────────────────────────────────────────────


@pytest.mark.parametrize("week", [1, 3, 5])
def test_no_feature_looks_ahead(cohort, week):
    """Changing any later week leaves the features at ``week`` exactly as they were."""
    df, weekly = cohort
    later = weekly["week"] > week
    scrambled = weekly.copy()
    for col in WEEKLY_COLUMNS[2:]:
        scrambled.loc[later, col] = scrambled.loc[later, col].sample(frac=1, random_state=0).values
    pd.testing.assert_frame_equal(
        features_at_week(df, scrambled, week), features_at_week(df, weekly, week)
    )


def test_features_at_week_by_definition(cohort):
    df, weekly = cohort
    sid = df[ID_COLUMN].iloc[7]
    rows = weekly[weekly[ID_COLUMN] == sid].set_index("week")
    at_3 = features_at_week(df, weekly, 3).set_index(ID_COLUMN).loc[sid]
    assert at_3["study_time_min"] == round(rows.loc[1:3, "study_time_min"].mean(), 1)
    assert at_3["avg_quiz_score"] == round(rows.loc[1:3, "quiz_score"].mean(), 1)
    assert at_3["quiz_attempts"] == rows.loc[1:3, "quiz_attempts"].sum()
    assert at_3["days_since_last_activity"] == rows.loc[3, "days_since_last_activity"]
    original = df.set_index(ID_COLUMN).loc[sid]
    for f in [*STATIC_FEATURES, TARGET_COLUMN, TRUE_P_COLUMN, "ses_index"]:
        assert at_3[f] == original[f]  # known at enrolment, or not a feature


def test_attempts_accumulate(cohort):
    df, weekly = cohort
    counts = np.column_stack(
        [features_at_week(df, weekly, k)["quiz_attempts"] for k in range(1, 7)]
    )
    assert (np.diff(counts, axis=1) >= 0).all()


@pytest.mark.parametrize("week", [0, 7])
def test_week_must_be_in_the_window(cohort, week):
    df, weekly = cohort
    with pytest.raises(ValueError, match="week"):
        features_at_week(df, weekly, week)


def test_each_week_reveals_more_of_the_window(cohort):
    df, weekly = cohort
    corr = {
        k: features_at_week(df, weekly, k)["study_time_min"].corr(df["study_time_min"])
        for k in range(1, 7)
    }
    assert 0.6 < corr[1] < 0.95
    assert all(corr[k] < corr[k + 1] for k in range(1, 6))
    assert corr[6] == pytest.approx(1.0)


def test_stress_makes_a_fade_more_likely(cohort):
    df, weekly = cohort
    w = weekly.pivot(index=ID_COLUMN, columns="week", values="study_time_min")
    change = (w[6] - w[1]).reindex(df[ID_COLUMN]).to_numpy()
    stress = df["stress_index"].to_numpy()
    high, low = stress > np.quantile(stress, 0.75), stress < np.quantile(stress, 0.25)
    assert change[high].mean() < change[low].mean() - 20


# ── Settings, the data stage and the timeline ─────────────────────────────────


def test_prediction_week_settings(monkeypatch):
    assert Settings().prediction_week == WINDOW_WEEKS
    monkeypatch.setenv("XAI_ED_PREDICTION_WEEK", "3")
    assert Settings().prediction_week == 3
    for bad in (0, 7):
        with pytest.raises(ValueError):
            Settings(prediction_week=bad)
    with pytest.raises(ValueError, match="legacy"):
        Settings(scenario="legacy")  # week 3 from the environment
    monkeypatch.delenv("XAI_ED_PREDICTION_WEEK")
    assert Settings(scenario="legacy").weekly_path.name == "student_weekly.csv"


def test_data_stage_writes_the_week_and_its_records(tmp_path):
    from xai_ed.data_loader import load_frame
    from xai_ed.pipeline import stage_data
    from xai_ed.timeline import load_weekly

    cfg = Settings(data_dir=tmp_path, n_students=150, data_seed=5, prediction_week=2)
    stage_data(cfg)
    df, weekly = load_frame(cfg.dataset_path), load_weekly(cfg.weekly_path)
    full = generate_student_dataset(n=150, seed=5)
    expected = features_at_week(full, weekly_records(full, 5), 2)
    np.testing.assert_allclose(df[FEATURE_COLUMNS], expected[FEATURE_COLUMNS])
    np.testing.assert_array_equal(df[TRUE_P_COLUMN], full[TRUE_P_COLUMN])  # the truth is kept
    assert weekly_matches(df, weekly, 2) and not weekly_matches(df, weekly, 6)

    # sync leaves both files alone; a missing weekly file is restored
    stamps = [p.stat().st_mtime_ns for p in (cfg.dataset_path, cfg.weekly_path)]
    stage_data(cfg, sync=True)
    assert stamps == [p.stat().st_mtime_ns for p in (cfg.dataset_path, cfg.weekly_path)]
    cfg.weekly_path.unlink()
    stage_data(cfg)
    assert cfg.weekly_path.exists()


def test_legacy_data_has_no_weekly_records(tmp_path):
    from xai_ed.pipeline import stage_data

    cfg = Settings(data_dir=tmp_path, n_students=60, scenario="legacy")
    stage_data(cfg)
    assert cfg.dataset_path.exists() and not cfg.weekly_path.exists()


def test_timeline_on_a_small_cohort(tmp_path):
    from xai_ed.train_model import build_calibrated_model

    df = generate_student_dataset(n=400, seed=11).set_index(ID_COLUMN, drop=False)
    weekly = weekly_records(df, 11)
    ids = list(df[ID_COLUMN])
    train_ids, test_ids = ids[:300], ids[300:]
    cfg = Settings(
        outputs_dir=tmp_path, models=["logreg"], bootstrap_samples=100, calibration_folds=3
    )
    at_6 = df.loc[train_ids]
    trained = {
        "logreg": build_calibrated_model("logreg", settings=cfg).fit(
            at_6[FEATURE_COLUMNS], at_6[TARGET_COLUMN]
        )
    }
    out = run_timeline(cfg, df, weekly, train_ids, test_ids, trained)
    rows = out["models"]["logreg"]["weeks"]
    assert [r["week"] for r in rows] == list(range(1, 7))
    # week 6 is the trained model itself
    p6 = trained["logreg"].predict_proba(df.loc[test_ids, FEATURE_COLUMNS])[:, 1]
    from xai_ed.evaluate import roc_auc

    assert rows[-1]["roc_auc"] == pytest.approx(roc_auc(df.loc[test_ids, TARGET_COLUMN], p6))
    for r in rows:
        lo, hi = r["roc_auc_ci"]
        assert lo <= r["roc_auc"] <= hi
    for r in rows[:-1]:
        v = r["vs_window"]
        assert v["difference"] == pytest.approx(r["roc_auc"] - rows[-1]["roc_auc"], abs=1e-9)
        assert v["p_value"] <= v["p_holm"] <= 1
    assert "vs_window" not in rows[-1]
    assert 1 <= out["models"]["logreg"]["no_significant_loss_from"] <= 6
    assert 0.5 < out["truth"]["roc_auc"] <= 1


def _rows(p_holm, diffs=None):
    diffs = diffs or [-0.05] * len(p_holm)
    rows = [
        {"week": w, "vs_window": {"p_holm": p, "difference": d}}
        for w, (p, d) in enumerate(zip(p_holm, diffs, strict=True), start=1)
    ]
    return [*rows, {"week": len(rows) + 1}]


@pytest.mark.parametrize(
    ("p_holm", "diffs", "expected"),
    [
        ([0.5, 0.5, 0.5, 0.5, 0.5], None, 1),
        ([0.01, 0.5, 0.5, 0.5, 0.5], None, 2),
        ([0.5, 0.01, 0.5, 0.5, 0.5], None, 3),  # a significant loss at week 2 rules out week 1
        ([0.01, 0.01, 0.01, 0.01, 0.01], None, 6),
        ([0.01, 0.5, 0.5, 0.5, 0.5], [0.05, -0.01, -0.01, -0.01, -0.01], 1),  # a gain is no loss
    ],
)
def test_no_significant_loss_from(p_holm, diffs, expected):
    assert _no_significant_loss_from(_rows(p_holm, diffs)) == expected


def test_report_section_marks_significant_losses():
    from xai_ed.pipeline import _report_timeline

    row = {"roc_auc_ci": [0.7, 0.8], "threshold": 0.8}
    weeks = []
    for w, (auc, p) in enumerate([(0.70, 0.01), (0.74, 0.2), (0.78, None)], start=1):
        r = {**row, "week": w, "roc_auc": auc}
        if p is not None:
            r["vs_window"] = {
                "difference": auc - 0.78,
                "difference_lower": auc - 0.8,
                "difference_upper": auc - 0.76,
                "p_value": p,
                "p_holm": p,
            }
        weeks.append(r)
    timeline = {
        "weeks": [1, 2, 3],
        "window_weeks": 3,
        "models": {"logreg": {"weeks": weeks, "no_significant_loss_from": 2}},
        "truth": {"roc_auc": 0.8},
    }
    text = "\n".join(_report_timeline(timeline))
    assert "## How early can we predict?" in text
    assert "| logreg | 0.700* | 0.740 | 0.780 | -0.080 [-0.100, -0.060] | week 2 |" in text
    assert "reaches 0.800" in text
    assert _report_timeline({}) == []


def test_instructor_report_says_when_the_data_was_recorded():
    text = summarize_for_instructor(
        ["avg_quiz_score"], {"avg_quiz_score": 70.0}, [0.2], 0.9, "logreg", prediction_week=3
    )
    assert "Data as of   : end of week 3 of 12" in text
    assert "Data as of" not in summarize_for_instructor(
        ["avg_quiz_score"], {"avg_quiz_score": 70.0}, [0.2], 0.9, "logreg"
    )
