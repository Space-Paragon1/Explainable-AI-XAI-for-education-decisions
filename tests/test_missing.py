"""Records missing not at random: the mechanism, the models' handling, and the evaluation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from xai_ed.cli import build_parser, settings_from_args
from xai_ed.config import FEATURE_COLUMNS, MISSING_RECORDS, TARGET_COLUMN
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.data_gen import generate_student_dataset
from xai_ed.evaluate import roc_auc
from xai_ed.explain import ShapExplainer
from xai_ed.lime_explain import explain_with_lime, lime_weights_for_row, make_lime_explainer
from xai_ed.missing_data import STRATEGIES, run_missing_data, simulate_both
from xai_ed.missing_equity import CHANGES, DIFFERENCES, STRENGTHS, run_missing_equity
from xai_ed.missingness import (
    MAY_BE_MISSING,
    PLACEMENT_FEATURES,
    QUIZ_COLUMN,
    SURVEY_FEATURES,
    apply_missingness,
    missing_probabilities,
    missing_records,
    simulate_records,
)
from xai_ed.settings import Settings
from xai_ed.train_model import (
    FillMissing,
    build_calibrated_model,
    build_model,
    column_owners,
    missing_flags,
    model_feature_names,
)
from xai_ed.translator import summarize_for_instructor, summarize_shap_to_text
from xai_ed.weekly import WINDOW_WEEKS, features_at_week, weekly_records


@pytest.fixture(scope="module")
def cohort():
    df = generate_student_dataset(n=3000, seed=42)
    weekly = weekly_records(df, 42)
    observed, weekly_observed = apply_missingness(df, weekly, 42)
    return df, weekly, observed, weekly_observed


@pytest.fixture(scope="module")
def gappy():
    """A small MNAR dataset: features, labels, and which rows have a gap."""
    df, _ = simulate_records(900, 5, missing_data="mnar")
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)
    return X, y, X.isna().any(axis=1).to_numpy()


# ── The mechanism ─────────────────────────────────────────────────────────────


def test_only_the_four_record_features_go_missing(cohort):
    df, weekly, observed, weekly_observed = cohort
    others = [c for c in df.columns if c not in MAY_BE_MISSING]
    pd.testing.assert_frame_equal(observed[others], df[others])
    assert set(observed.columns[observed.isna().any()]) <= set(MAY_BE_MISSING)
    assert weekly_observed.drop(columns=QUIZ_COLUMN).equals(weekly.drop(columns=QUIZ_COLUMN))
    assert set(MAY_BE_MISSING) == set(MISSING_RECORDS)


def test_inputs_are_not_modified(cohort):
    df = generate_student_dataset(n=200, seed=3)
    weekly = weekly_records(df, 3)
    before = (df.copy(), weekly.copy())
    apply_missingness(df, weekly, 3)
    pd.testing.assert_frame_equal(df, before[0])
    pd.testing.assert_frame_equal(weekly, before[1])


def test_survey_items_go_missing_together(cohort):
    _, _, observed, _ = cohort
    a, b = (observed[f].isna() for f in SURVEY_FEATURES)
    assert a.equals(b)
    assert 0.08 < a.mean() < 0.25
    assert 0.08 < observed[PLACEMENT_FEATURES[0]].isna().mean() < 0.22


def test_missingness_is_seeded(cohort):
    df, weekly, observed, weekly_observed = cohort
    again = apply_missingness(df, weekly, 42)
    pd.testing.assert_frame_equal(again[0], observed)
    pd.testing.assert_frame_equal(again[1], weekly_observed)
    other = apply_missingness(df, weekly, 43)[0]
    assert not other["stress_index"].isna().equals(observed["stress_index"].isna())


def test_records_are_missing_not_at_random(cohort):
    """Each record goes missing more often when its own value would be worse."""
    df, weekly, observed, weekly_observed = cohort
    stress_q = pd.qcut(df["stress_index"], 4, labels=False)
    by_stress = observed["stress_index"].isna().groupby(stress_q).mean()
    assert by_stress.iloc[-1] > 3 * by_stress.iloc[0]
    prereq_q = pd.qcut(df["prereq_mastery"], 4, labels=False)
    by_prereq = observed["prereq_mastery"].isna().groupby(prereq_q).mean()
    assert by_prereq.iloc[0] > 3 * by_prereq.iloc[-1]
    skipped = weekly_observed[QUIZ_COLUMN].isna()
    assert weekly.loc[skipped, QUIZ_COLUMN].mean() < weekly.loc[~skipped, QUIZ_COLUMN].mean() - 5
    # and the students with a gap are more often at risk
    gap = observed[MAY_BE_MISSING].isna().any(axis=1)
    at_risk = df[TARGET_COLUMN] == 0
    assert at_risk[gap].mean() > 1.4 * at_risk[~gap].mean()


def test_probabilities_follow_the_mechanism(cohort):
    df, weekly, _, _ = cohort
    p = missing_probabilities(df, weekly)
    assert p["survey"].shape == (len(df),) and p["quiz"].shape == (len(weekly),)
    assert np.corrcoef(p["survey"], df["stress_index"])[0, 1] > 0.5
    assert np.corrcoef(p["placement"], df["prereq_mastery"])[0, 1] < -0.5
    assert np.corrcoef(p["quiz"], weekly[QUIZ_COLUMN])[0, 1] < -0.5


@pytest.mark.parametrize("strength", [0.0, 2.0])
def test_strength_changes_who_goes_missing_not_how_many(cohort, strength):
    df, weekly, observed, _ = cohort
    usual, other = (missing_probabilities(df, weekly, s) for s in (1.0, strength))
    values = {
        "survey": df["stress_index"],
        "placement": -df["prereq_mastery"],
        "quiz": -weekly[QUIZ_COLUMN],
    }
    for record, own in values.items():
        assert other[record].mean() == pytest.approx(usual[record].mean(), abs=1e-6)
        lost = [np.average(own, weights=p[record]) for p in (usual, other)]
        assert (lost[1] > lost[0]) == (strength > 1), record  # worse values go missing
    # still more often for the groups the mechanism names
    assert np.corrcoef(other["survey"], df["ses_index"])[0, 1] < -0.1
    assert np.corrcoef(other["placement"], df["first_gen"])[0, 1] > 0.1
    same = apply_missingness(df, weekly, 42, 1.0)[0]
    pd.testing.assert_frame_equal(same, observed)


def test_skipped_quizzes_flatter_the_average(cohort):
    df, _, observed, weekly_observed = cohort
    skipped_any = weekly_observed[QUIZ_COLUMN].isna().groupby(weekly_observed["student_id"]).any()
    who = df["student_id"].map(skipped_any).to_numpy(bool) & observed["avg_quiz_score"].notna()
    gap = observed.loc[who, "avg_quiz_score"] - df.loc[who, "avg_quiz_score"]
    assert gap.mean() > 1.0


def test_quiz_average_is_missing_only_when_no_quiz_was_taken(cohort):
    _df, _, observed, weekly_observed = cohort
    for week in (1, 3, WINDOW_WEEKS):
        at_week = features_at_week(observed, weekly_observed, week)
        seen = weekly_observed[weekly_observed["week"] <= week]
        none_taken = seen[QUIZ_COLUMN].isna().groupby(seen["student_id"]).all()
        expected = at_week["student_id"].map(none_taken).to_numpy(bool)
        np.testing.assert_array_equal(at_week["avg_quiz_score"].isna().to_numpy(), expected)


def test_no_missing_data_is_the_published_dataset():
    df, _weekly = simulate_records(400, 11, "new_cohort", 3)
    base = generate_student_dataset(n=400, seed=11, scenario="new_cohort")
    pd.testing.assert_frame_equal(df, features_at_week(base, weekly_records(base, 11), 3))
    assert not df[FEATURE_COLUMNS].isna().any(axis=None)


def test_legacy_and_unknown_settings_are_refused():
    assert simulate_records(100, 1, "legacy")[1] is None
    with pytest.raises(ValueError, match="legacy"):
        simulate_records(100, 1, "legacy", missing_data="mnar")
    with pytest.raises(ValueError, match="Unknown"):
        simulate_records(100, 1, missing_data="sometimes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="legacy"):
        Settings(scenario="legacy", missing_data="mnar")


def test_missing_records_names_the_records():
    X = pd.DataFrame(
        {f: [1.0, np.nan, 1.0] for f in FEATURE_COLUMNS}
        | {"stress_index": [np.nan, np.nan, 1.0], "device_reliability": [np.nan, 1.0, 1.0]}
    )
    X["prereq_mastery"] = [1.0, 1.0, 1.0]
    names = missing_records(X)
    assert names.iloc[0] == "enrolment survey"
    assert "weekly quizzes" in names.iloc[1] and "enrolment survey" in names.iloc[1]
    assert names.iloc[2] == ""


def test_cli_and_settings_carry_the_option():
    args = build_parser().parse_args(["data", "--missing", "mnar"])
    assert settings_from_args(args).missing_data == "mnar"
    args = build_parser().parse_args(["run", "--skip-missing"])
    assert settings_from_args(args).run_missing is False
    with pytest.raises(SystemExit):
        build_parser().parse_args(["data", "--missing", "often"])


# ── Filling gaps in the models ────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["logreg", "gam", "scorecard"])
def test_complete_data_gives_the_same_model_bit_for_bit(name):
    df = generate_student_dataset(n=700, seed=9)
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN]
    new, old = build_model(name), build_model(name)
    plain = StandardScaler() if name == "logreg" else "passthrough"
    old.steps[0] = ("preprocess", ColumnTransformer([("num", plain, slice(0, None))]))
    new.fit(X.iloc[:500], y.iloc[:500])
    old.fit(X.iloc[:500], y.iloc[:500])
    np.testing.assert_array_equal(new.predict_proba(X.iloc[500:]), old.predict_proba(X.iloc[500:]))
    assert missing_flags(new) == []
    assert model_feature_names(new, FEATURE_COLUMNS) == FEATURE_COLUMNS


def test_fill_missing_adds_a_flag_per_gappy_feature():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 5.0], "b": [1.0, 2.0, 3.0, 4.0], "c": [np.nan] * 4})
    step = FillMissing().fit(X)
    out = step.transform(X)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["a", "b", "c", "a (missing)", "c (missing)"]
    np.testing.assert_array_equal(out["a"], [1.0, 3.0, 3.0, 5.0])  # the median
    np.testing.assert_array_equal(out["c"], [0.0] * 4)  # a feature never seen keeps its column
    np.testing.assert_array_equal(out["a (missing)"], [0, 1, 0, 0])
    # arrays stay arrays; complete input to a model without flags passes through untouched
    assert isinstance(step.transform(X.to_numpy()), np.ndarray)
    complete = X[["b"]]
    assert FillMissing(indicators=False).fit(complete).transform(complete) is complete
    with pytest.raises(ValueError, match="Unknown"):
        build_model("logreg", missing="drop")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["logreg", "rf", "gam", "scorecard"])
def test_models_predict_with_gaps(gappy, name):
    X, y, _gap = gappy
    model = build_model(name).fit(X.iloc[:700], y.iloc[:700])
    p = model.predict_proba(X.iloc[700:])[:, 1]
    assert np.isfinite(p).all()
    flagged = [FEATURE_COLUMNS[j] for j in missing_flags(model)]
    assert set(flagged) <= set(MAY_BE_MISSING) and "stress_index" in flagged
    owners = column_owners(model, len(FEATURE_COLUMNS))
    assert [FEATURE_COLUMNS[j] for j in owners[len(FEATURE_COLUMNS) :]] == flagged
    imputed = build_model(name, missing="impute").fit(X.iloc[:700], y.iloc[:700])
    assert missing_flags(imputed) == []


@pytest.mark.parametrize("name", ["logreg", "gam", "scorecard"])
def test_shap_has_one_value_per_feature_and_still_adds_up(gappy, name):
    X, y, gap = gappy
    model = build_calibrated_model(name, settings=Settings(calibration_folds=3)).fit(
        X.iloc[:700], y.iloc[:700]
    )
    rows = pd.concat([X.iloc[700:][gap[700:]].head(15), X.iloc[700:][~gap[700:]].head(5)])
    result = ShapExplainer(model).explain(rows)
    assert result.values.shape == (len(rows), len(FEATURE_COLUMNS))
    np.testing.assert_allclose(
        result.base_value + result.values.sum(axis=1), model.decision_function(rows), atol=1e-6
    )


def test_counterfactual_leaves_gaps_alone(gappy):
    X, y, gap = gappy
    model = build_calibrated_model("logreg", settings=Settings(calibration_folds=3)).fit(X, y)
    for _, row in X[gap].head(10).iterrows():
        cf = generate_counterfactual(model, row.copy())
        gaps = {f for f in FEATURE_COLUMNS if pd.isna(row[f])}
        assert not gaps & set(cf["edits"])
        assert all(np.isfinite(v) for v in cf["edits"].values())


def test_lime_needs_every_value(gappy, tmp_path):
    X, y, gap = gappy
    model = build_calibrated_model("logreg", settings=Settings(calibration_folds=3)).fit(X, y)
    explainer = make_lime_explainer(X, FEATURE_COLUMNS)  # medians fill the training gaps
    with pytest.raises(ValueError, match="every value recorded"):
        lime_weights_for_row(explainer, model, X[gap].iloc[0].to_numpy(), FEATURE_COLUMNS)
    info = explain_with_lime(model, X, X.iloc[:40], FEATURE_COLUMNS, tmp_path, "logreg", 40, 100)
    store = pd.read_parquet(info["lime_values_parquet"])
    assert len(store) == int((~gap[:40]).sum())
    assert set(store["student_id"]) == {str(i) for i in X.iloc[:40].index[~gap[:40]]}


# ── What people read ──────────────────────────────────────────────────────────


def test_student_text_asks_for_the_record_not_praise_for_it():
    shap = dict.fromkeys(FEATURE_COLUMNS, 0.0) | {"avg_quiz_score": -0.8, "prereq_mastery": 0.6}
    values = dict.fromkeys(FEATURE_COLUMNS, 0.5) | {
        "avg_quiz_score": np.nan,
        "prereq_mastery": None,
    }
    text = summarize_shap_to_text(FEATURE_COLUMNS, values, list(shap.values()), 0.4, threshold=0.5)
    assert "take this week's quiz" in text
    assert "revisit the quiz questions" not in text
    assert "prerequisite" not in text  # a gap is never a strength
    # a value not given at all is not a gap
    shown = {f: 0.5 for f in FEATURE_COLUMNS if f != "avg_quiz_score"}
    text = summarize_shap_to_text(FEATURE_COLUMNS, shown, list(shap.values()), 0.4, threshold=0.5)
    assert "revisit the quiz questions" in text


def test_instructor_report_says_not_recorded():
    shap = dict.fromkeys(FEATURE_COLUMNS, 0.0) | {"stress_index": -0.5, "prereq_mastery": -0.4}
    values = dict.fromkeys(FEATURE_COLUMNS, 0.5) | {
        "stress_index": np.nan,
        "device_reliability": np.nan,
        "prereq_mastery": np.nan,
    }
    report = summarize_for_instructor(FEATURE_COLUMNS, values, list(shap.values()), 0.3, "logreg")
    assert "nan" not in report.lower()
    assert "Not recorded : enrolment survey, placement check" in report
    assert "value=not recorded" in report
    assert "no enrolment survey" in report and "ask the student directly" in report


# ── The evaluation ────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def missing_result():
    cfg = Settings(
        n_students=500,
        data_seed=3,
        models=["logreg", "gam"],
        bootstrap_samples=100,
        calibration_folds=3,
    )
    complete, _observed = simulate_both(cfg)
    ids = list(complete.index)
    train_ids, test_ids = ids[:350], ids[350:]
    trained = {
        "logreg": build_calibrated_model("logreg", settings=cfg).fit(
            complete.loc[train_ids, FEATURE_COLUMNS], complete.loc[train_ids, TARGET_COLUMN]
        )
    }
    return cfg, run_missing_data(cfg, train_ids, test_ids, trained), trained


def test_every_model_is_trained_four_ways(missing_result):
    _cfg, result, _ = missing_result
    assert list(result["models"]) == ["logreg"]  # missing_models defaults to the trained ones
    rows = result["models"]["logreg"]
    assert list(rows) == list(STRATEGIES)
    assert "vs_indicators" not in rows["indicators"]
    for s in ("complete", "impute", "drop"):
        assert 0 <= rows[s]["vs_indicators"]["p_holm"] <= 1
    for r in rows.values():
        g = r["with_missing_record"]
        assert g["n"] == result["n_test_with_missing_record"] > 0
        assert g["bias_ci"][0] <= g["bias"] <= g["bias_ci"][1]
        assert r["roc_auc_ci"][0] <= r["roc_auc"] <= r["roc_auc_ci"][1]
    assert result["n_train_complete_records"] < 350
    json.dumps(result)  # finite and serializable


def test_the_trained_model_is_reused(missing_result):
    cfg, result, trained = missing_result
    complete, _ = simulate_both(cfg)
    test = complete.iloc[350:]
    p = trained["logreg"].predict_proba(test[FEATURE_COLUMNS])[:, 1]
    row = result["models"]["logreg"]["complete"]
    assert row["threshold"] == pytest.approx(float(trained["logreg"].threshold_))
    assert row["roc_auc"] == pytest.approx(roc_auc(test[TARGET_COLUMN], p))


def test_who_goes_missing_is_described(missing_result):
    _, result, _ = missing_result
    who = result["missingness"]
    assert who["n"] == 500
    assert set(who["share_missing"]) == set(MAY_BE_MISSING)
    assert set(who["any_missing_by_ses"]) == {"low", "middle", "high"}
    assert set(who["any_missing_by_first_gen"]) == {"0", "1"}
    assert who["at_risk_rate"]["missing"] > who["at_risk_rate"]["complete"]


# ── Do gaps treat groups alike? ───────────────────────────────────────────────


@pytest.fixture(scope="module")
def gap_equity():
    cfg = Settings(
        data_seed=3,
        equity_models=["logreg", "xgb"],
        equity_courses=2,
        equity_fresh=3000,
        calibration_folds=3,
        workers=1,
    )
    return cfg, run_missing_equity(cfg, ["logreg"], 500)


def test_gaps_are_judged_by_group_on_the_same_students(gap_equity):
    _, result = gap_equity
    assert list(result["models"]) == ["logreg"]  # only models that were trained
    harms = result["models"]["logreg"]["harms"]
    assert list(harms) == ["complete", "indicators"]
    for by_part in harms.values():
        assert set(by_part) == set(result["parts"])
        for by_group in by_part.values():
            for axis, (first, second) in DIFFERENCES.items():
                for harm, difference in by_group[axis].items():
                    apart = by_group[first][harm]["mean"] - by_group[second][harm]["mean"]
                    assert difference["mean"] == pytest.approx(apart)
    json.dumps(result, allow_nan=False)


def test_a_change_is_after_minus_before(gap_equity):
    model = gap_equity[1]["models"]["logreg"]
    after, before = (model["harms"][s] for s in CHANGES["gaps"])
    for part, by_group in model["changes"]["gaps"].items():
        for who, by_harm in by_group.items():
            for harm, change in by_harm.items():
                a, b = (h[part][who][harm]["mean"] for h in (after, before))
                assert change["mean"] == pytest.approx(a - b)
                assert change["interval"][0] <= change["mean"] <= change["interval"][1]
    usual = {r["strategy"]: r for r in model["strengths"] if r["strength"] == 1.0}
    for name, (new, old) in CHANGES.items():
        for part in ("missing", "recorded"):
            for harm, change in model["changes"][name][part]["All"].items():
                a, b = (usual[s][f"{harm}_{part}"]["mean"] for s in (new, old))
                assert change["mean"] == pytest.approx(a - b)


def test_a_missing_record_costs_students_who_are_on_track(gap_equity):
    """The finding the documents state, on a small run."""
    harms = gap_equity[1]["models"]["logreg"]["harms"]["indicators"]
    missing, recorded = (harms[p]["All"]["stigma"]["mean"] for p in ("missing", "recorded"))
    assert missing > recorded + 0.1


def test_every_strength_is_judged_against_the_same_complete_model(gap_equity):
    result = gap_equity[1]
    rows = result["models"]["logreg"]["strengths"]
    assert [(r["strength"], r["strategy"]) for r in rows] == [
        (s, k) for s in STRENGTHS for k in STRATEGIES
    ]
    complete = [r for r in rows if r["strategy"] == "complete"]
    assert len({r["roc_auc"]["mean"] for r in complete}) == 1
    apart = [s["at_risk_missing"] - s["at_risk_recorded"] for s in result["students"]]
    assert apart == sorted(apart)  # the stronger the dependence, the more a gap says


def test_the_report_tells_what_gaps_do_to_groups(gap_equity):
    from xai_ed.pipeline import _points, _report_missing_equity

    lines = _report_missing_equity(gap_equity[1])
    text = "\n".join(lines)
    assert "Low SES − High SES" in text and "| logreg | 2 |" in text
    tables = [line for line in lines if line.startswith("|")]
    assert {line.count("|") for line in tables} == {9}
    assert _report_missing_equity(None) == []
    assert _points(None) == "—" and _points({"mean": 0.123}) == "12.3"


def test_gaps_need_courses_and_models_to_be_judged(gap_equity):
    cfg, _ = gap_equity
    assert run_missing_equity(cfg, ["gam"], 500) is None
    none = cfg.model_copy(update={"equity_courses": 0})
    assert run_missing_equity(none, ["logreg"], 500) is None


def test_the_stage_skips_and_cleans_up(tmp_path):
    from xai_ed.pipeline import stage_data, stage_missing

    cfg = Settings(data_dir=tmp_path / "data", outputs_dir=tmp_path / "out", n_students=120)
    stale = cfg.metrics_dir / "missing.json"

    def stale_result():
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("{}")

    stale_result()
    assert stage_missing(cfg.model_copy(update={"run_missing": False})) is None
    assert not stale.exists()
    stale_result()
    assert stage_missing(cfg) is None  # no dataset yet
    assert not stale.exists()
    stage_data(cfg)
    stale_result()
    assert stage_missing(cfg.model_copy(update={"data_seed": 43})) is None  # not this data
    assert stage_missing(cfg.model_copy(update={"missing_data": "mnar"})) is None
    assert not stale.exists()
    legacy = Settings(data_dir=tmp_path / "legacy", outputs_dir=tmp_path / "out", scenario="legacy")
    assert stage_missing(legacy) is None
