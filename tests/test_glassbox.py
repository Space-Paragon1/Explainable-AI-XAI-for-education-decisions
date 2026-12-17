"""
test_glassbox.py — The glass-box models (sparse GAM, points scorecard, EBM) and the exact
SHAP values of additive models.
"""

import sys
from itertools import product
from math import factorial

import numpy as np
import pytest
from scipy.special import expit

from xai_ed.config import FEATURE_COLUMNS, GLASS_BOX_MODELS, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.glassbox import (
    PointsScorecard,
    SparseGAM,
    additive_shap,
    describe,
    is_additive,
    scorecard_table,
    term_scores,
)
from xai_ed.settings import Hyperparameters, Settings
from xai_ed.train_model import build_calibrated_model, build_model

from .conftest import AVAILABLE_MODELS

ADDITIVE = [m for m in ("gam", "scorecard", "ebm") if m in AVAILABLE_MODELS]


@pytest.fixture(scope="module")
def data():
    df = generate_student_dataset(n=700, seed=11)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=int)
    return X[:500], y[:500], X[500:]


@pytest.fixture(scope="module", params=ADDITIVE)
def classifier(request, data):
    """A bare glass-box classifier, as build_model makes it, fitted on raw features."""
    X, y, _ = data
    clf = build_model(request.param).named_steps["clf"].fit(X, y)
    return request.param, clf


def brute_force_shapley(f, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Interventional Shapley values of f at x by enumerating every coalition."""
    d = len(x)
    coalitions = np.array(list(product([0, 1], repeat=d)), dtype=bool)
    # features in the coalition come from x, the rest from each background row
    Z = np.where(coalitions[:, None, :], x[None, None, :], background[None, :, :])
    v = f(Z.reshape(-1, d)).reshape(len(coalitions), len(background)).mean(axis=1)
    index = {tuple(c): i for i, c in enumerate(coalitions)}
    phi = np.zeros(d)
    for c in coalitions:
        size = int(c.sum())
        for j in np.flatnonzero(~c):
            with_j = c.copy()
            with_j[j] = True
            weight = factorial(size) * factorial(d - size - 1) / factorial(d)
            phi[j] += weight * (v[index[tuple(with_j)]] - v[index[tuple(c)]])
    return phi


# ── Exact SHAP for additive models ───────────────────────────────────────────


def test_additive_shap_equals_brute_force_shapley(classifier, data):
    name, clf = classifier
    X, _, X_new = data
    background = X[:20]
    phi, base = additive_shap(clf, X_new[:3], background)
    for i in range(3):
        expected = brute_force_shapley(clf.decision_function, X_new[i], background)
        np.testing.assert_allclose(phi[i], expected, atol=1e-9, err_msg=name)
    np.testing.assert_allclose(base + phi.sum(axis=1), clf.decision_function(X_new[:3]), atol=1e-12)
    assert base == pytest.approx(float(clf.decision_function(background).mean()), abs=1e-12)


@pytest.mark.skipif("ebm" not in AVAILABLE_MODELS, reason="InterpretML is not installed")
def test_ebm_pairs_are_split_between_their_features(data):
    """The EBM is built with pairwise terms, so the two-player Shapley split is exercised."""
    X, y, X_new = data
    clf = build_model("ebm").named_steps["clf"].fit(X, y)
    pairs = [f for f in clf.term_features_ if len(f) == 2]
    assert 0 < len(pairs) <= Hyperparameters().ebm.interactions
    phi, base = additive_shap(clf, X_new, X[:50], chunk_rows=500)  # several chunks
    np.testing.assert_allclose(base + phi.sum(axis=1), clf.decision_function(X_new), atol=1e-10)


def test_terms_add_up_to_the_decision_function(classifier, data):
    _, clf = classifier
    _, _, X_new = data
    assert is_additive(clf)
    total = float(np.ravel(clf.intercept_)[0]) + term_scores(clf, X_new).sum(axis=1)
    np.testing.assert_allclose(total, clf.decision_function(X_new), atol=1e-10)
    np.testing.assert_allclose(expit(total), clf.predict_proba(X_new)[:, 1], atol=1e-10)


def test_glass_boxes_refit_identically(classifier, data):
    name, clf = classifier
    X, y, X_new = data
    again = build_model(name).named_steps["clf"].fit(X, y)
    np.testing.assert_array_equal(again.decision_function(X_new), clf.decision_function(X_new))


# ── Sparse GAM ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def known_gam():
    """Data from a known additive model: a U shape, a line, and a feature of pure noise."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(2000, 3))
    f0 = 8 * (X[:, 0] - 0.5) ** 2 - 0.67
    f1 = 2.5 * (X[:, 1] - 0.5)
    y = (rng.uniform(size=2000) < expit(f0 + f1)).astype(int)
    return X, y, SparseGAM().fit(X, y)


def test_gam_drops_noise_and_recovers_the_shapes(known_gam):
    X, _, gam = known_gam
    assert gam.selected_ == [0, 1]
    grid = np.linspace(0.05, 0.95, 50)
    Z = np.full((50, 3), 0.5)
    Z[:, 0] = grid
    shape0 = term_scores(gam, Z)[:, 0]
    assert np.corrcoef(shape0, (grid - 0.5) ** 2)[0, 1] > 0.95
    Z = np.full((50, 3), 0.5)
    Z[:, 1] = grid
    assert np.corrcoef(term_scores(gam, Z)[:, 1], grid)[0, 1] > 0.99
    np.testing.assert_array_equal(term_scores(gam, X)[:, 2], 0.0)


def test_gam_penalty_is_chosen_by_cross_validation(known_gam):
    _, _, gam = known_gam
    assert len(gam.cv_loss_) == len(gam.penalties_) == gam.n_penalties
    assert np.all(np.diff(gam.penalties_) < 0)  # from the largest penalty down
    chosen = gam.penalties_.index(gam.penalty_)
    # the one-standard-error rule picks the minimum or a larger, sparser penalty
    assert chosen <= int(np.argmin(gam.cv_loss_))
    assert gam.penalty_ > 0


def test_gam_ignores_a_constant_feature():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(size=400), np.full(400, 3.0)])
    y = (rng.uniform(size=400) < expit(3 * (X[:, 0] - 0.5))).astype(int)
    gam = SparseGAM(cv=3).fit(X, y)
    assert gam.splines_[1] is None
    np.testing.assert_array_equal(term_scores(gam, X)[:, 1], 0.0)


# ── Points scorecard ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def scorecard(data):
    X, y, _ = data
    return PointsScorecard().fit(X, y)


def test_scorecard_points_are_small_whole_numbers(scorecard):
    assert 0 < len(scorecard.selected_) <= scorecard.max_features
    for j in range(len(FEATURE_COLUMNS)):
        pts = scorecard.points_[j]
        assert pts.dtype.kind == "i"
        assert ((pts >= 0) & (pts <= scorecard.max_points)).all()
        if j in scorecard.selected_:
            assert pts.min() == 0 and pts.max() > 0  # every used feature has a 0-point bin
        else:
            assert (pts == 0).all()


def test_scorecard_cut_points_are_round(scorecard):
    for edges in scorecard.edges_:
        assert all(float(f"{e:.2g}") == e for e in edges)
        assert np.all(np.diff(edges) > 0)


def test_scorecard_log_odds_are_linear_in_the_total(scorecard, data):
    _, _, X_new = data
    total = scorecard.total_points(X_new)
    np.testing.assert_allclose(
        scorecard.decision_function(X_new),
        scorecard.intercept_[0] + scorecard.slope_ * total,
    )
    assert scorecard.slope_ < 0  # more risk points, lower P(mastery)


def test_scorecard_respects_max_features(data):
    X, y, _ = data
    small = PointsScorecard(max_features=2, max_points=3).fit(X, y)
    assert 0 < len(small.selected_) <= 2
    assert max(int(small.points_[j].max()) for j in small.selected_) <= 3


def test_scorecard_table_lists_every_bin(scorecard):
    rows = scorecard_table(scorecard, FEATURE_COLUMNS)
    expected = sum(len(scorecard.edges_[j]) + 1 for j in scorecard.selected_)
    assert len(rows) == expected
    assert {r["feature"] for r in rows} == {FEATURE_COLUMNS[j] for j in scorecard.selected_}
    assert rows[0]["range"].startswith("< ")


def test_calibrated_scorecard_flags_by_one_points_cut_off(data):
    X, y, X_new = data
    import pandas as pd

    frame = pd.DataFrame(X, columns=FEATURE_COLUMNS)
    model = build_calibrated_model("scorecard").fit(frame, y)
    info = describe(model, FEATURE_COLUMNS)
    assert info["kind"] == "PointsScorecard"
    assert info["features_used"]
    p = [r["p_mastery"] for r in info["p_mastery_by_total"]]
    assert np.all(np.diff(p) < 0)
    k = info["flag_at_points"]
    new = pd.DataFrame(X_new, columns=FEATURE_COLUMNS)
    total = model.base_.named_steps["clf"].total_points(new.to_numpy())
    np.testing.assert_array_equal(model.predict(new) == 0, total >= k)


def test_describe_gam_and_ebm(data):
    import pandas as pd

    X, y, _ = data
    frame = pd.DataFrame(X, columns=FEATURE_COLUMNS)
    gam = build_calibrated_model("gam").fit(frame, y)
    info = describe(gam, FEATURE_COLUMNS)
    assert info["kind"] == "SparseGAM"
    assert set(info["features_used"]) <= set(FEATURE_COLUMNS)
    if "ebm" in AVAILABLE_MODELS:
        ebm = build_calibrated_model("ebm").fit(frame, y)
        terms = describe(ebm, FEATURE_COLUMNS)["terms"]
        assert any(len(t["features"]) == 2 for t in terms)
        assert all(t["importance"] >= 0 for t in terms)


# ── Configuration ────────────────────────────────────────────────────────────


def test_glass_box_settings(monkeypatch):
    assert set(GLASS_BOX_MODELS) <= set(Settings().models)
    monkeypatch.setenv("XAI_ED_HYPERPARAMETERS__SCORECARD__MAX_FEATURES", "3")
    monkeypatch.setenv("XAI_ED_HYPERPARAMETERS__EBM__INTERACTIONS", "0")
    cfg = Settings()
    assert cfg.hyperparameters.for_model("scorecard")["max_features"] == 3
    assert cfg.hyperparameters.for_model("ebm")["interactions"] == 0
    monkeypatch.setenv("XAI_ED_HYPERPARAMETERS__GAM__CV", "1")
    with pytest.raises(ValueError):
        Settings()


def test_missing_interpret_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "interpret.glassbox", None)
    with pytest.raises(RuntimeError, match="interpret-core"):
        build_model("ebm")


# ── Report section ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("lower", "upper", "verdict"),
    [(-0.03, 0.02, "includes zero"), (0.01, 0.05, "gam is ahead"), (-0.05, -0.01, "xgb is ahead")],
)
def test_report_section_reads_the_interval(lower, upper, verdict):
    from xai_ed.pipeline import _report_glass_box

    metrics = {
        "glass_vs_black": {
            "glass_box": "gam",
            "black_box": "xgb",
            "glass_box_models": ["gam", "ebm"],
            "black_box_models": ["xgb"],
            "difference": (lower + upper) / 2,
            "difference_lower": lower,
            "difference_upper": upper,
            "p_value": 0.5,
        },
        "gam": {"glass_box": {"kind": "SparseGAM", "features_used": ["a", "b"], "penalty": 0.1}},
        "ebm": {
            "glass_box": {
                "kind": "ExplainableBoostingClassifier",
                "terms": [
                    {"features": ["a"], "importance": 0.4},
                    {"features": ["a", "b"], "importance": 0.1},
                ],
            }
        },
        "xgb": {},
    }
    text = "\n".join(_report_glass_box(metrics, ["gam", "ebm", "xgb"]))
    assert verdict in text
    assert "Uses 2 of" in text and "`explanations/gam_shape_functions.png`" in text
    assert "Pairwise terms: a × b." in text
