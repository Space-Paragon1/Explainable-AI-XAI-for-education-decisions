"""
test_explain.py — Exact SHAP in one output space, and stored SHAP that matches live SHAP.
"""

import numpy as np
import pytest
from scipy.special import expit

from xai_ed.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset
from xai_ed.explain import (
    CALIBRATED_OUTPUT_SPACE,
    ShapExplainer,
    build_shap_store,
    load_shap_store,
    lookup_student_shap,
)
from xai_ed.train_model import build_calibrated_model

from .conftest import AVAILABLE_MODELS


@pytest.fixture(scope="module")
def data():
    df = generate_student_dataset(n=500, seed=5).set_index(ID_COLUMN, drop=False)
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(int)
    return X.iloc[:400], y.iloc[:400], X.iloc[400:]


@pytest.fixture(scope="module", params=AVAILABLE_MODELS)
def fitted(request, data):
    X_train, y_train, _ = data
    return request.param, build_calibrated_model(request.param).fit(X_train, y_train)


EXPLAINERS = {
    "logreg": "LinearExplainer",
    "rf": "TreeExplainer",
    "xgb": "TreeExplainer",
    "lgbm": "TreeExplainer",
    "ebm": "AdditiveExplainer",
    "gam": "AdditiveExplainer",
    "scorecard": "AdditiveExplainer",
}


def test_explainer_choice(fitted):
    name, model = fitted
    assert ShapExplainer(model).method == EXPLAINERS[name]


def test_shap_adds_up_to_the_calibrated_output(fitted, data):
    _, model = fitted
    _, _, X_test = data
    res = ShapExplainer(model).explain(X_test)
    assert res.values.shape == (len(X_test), len(FEATURE_COLUMNS))
    assert res.output_space == CALIBRATED_OUTPUT_SPACE
    total = res.base_value + res.values.sum(axis=1)
    np.testing.assert_allclose(total, model.decision_function(X_test), atol=1e-4)
    np.testing.assert_allclose(expit(total), model.predict_proba(X_test)[:, 1], atol=1e-5)


def test_store_covers_every_student(fitted, data):
    _, model = fitted
    _, _, X_test = data
    store = build_shap_store(model, X_test, FEATURE_COLUMNS)
    assert list(store[ID_COLUMN]) == list(X_test.index)
    for col in ("base_value", "model_output", "p_mastery", "output_space"):
        assert col in store.columns
    assert store[FEATURE_COLUMNS].notna().all().all()


def test_stored_shap_equals_live_shap_by_id(fitted, data, tmp_path):
    """Phase 0 exit criterion: every displayed explanation matches live SHAP."""
    _, model = fitted
    _, _, X_test = data
    explainer = ShapExplainer(model)

    path = tmp_path / "shap.parquet"
    store = build_shap_store(model, X_test, FEATURE_COLUMNS, explainer)
    store.sample(frac=1.0, random_state=0).to_parquet(path, index=False)  # rows out of order
    loaded = load_shap_store(path)

    ids = np.random.default_rng(0).choice(X_test.index.to_numpy(), size=25, replace=False)
    live = explainer.explain(X_test.loc[ids])
    for k, sid in enumerate(ids):
        values, base, source = lookup_student_shap(
            loaded, explainer, sid, X_test.loc[[sid]], FEATURE_COLUMNS
        )
        assert source == "stored"
        np.testing.assert_allclose(values, live.values[k], rtol=0, atol=1e-9)
        assert base == pytest.approx(live.base_value)


def test_rows_from_another_model_are_recomputed(data):
    X_train, y_train, X_test = data
    model_a = build_calibrated_model("logreg").fit(X_train, y_train)
    model_b = build_calibrated_model("logreg").fit(X_train.iloc[:200], y_train.iloc[:200])
    store = build_shap_store(model_a, X_test, FEATURE_COLUMNS).set_index(ID_COLUMN)

    explainer_b = ShapExplainer(model_b)
    sid = X_test.index[0]
    values, _, source = lookup_student_shap(
        store, explainer_b, sid, X_test.loc[[sid]], FEATURE_COLUMNS
    )
    assert source == "live"
    np.testing.assert_allclose(values, explainer_b.explain(X_test.loc[[sid]]).values[0])


def test_unknown_student_is_computed_live(data):
    X_train, y_train, X_test = data
    model = build_calibrated_model("logreg").fit(X_train, y_train)
    explainer = ShapExplainer(model)
    store = build_shap_store(model, X_test.iloc[:10], FEATURE_COLUMNS).set_index(ID_COLUMN)
    sid = X_test.index[-1]
    _, _, source = lookup_student_shap(store, explainer, sid, X_test.loc[[sid]], FEATURE_COLUMNS)
    assert source == "live"
    _, _, source = lookup_student_shap(None, explainer, sid, X_test.loc[[sid]], FEATURE_COLUMNS)
    assert source == "live"


# ── Interventional SHAP for the tree ensembles ────────────────────────────────

TREES = [m for m in ("rf", "xgb", "lgbm") if m in AVAILABLE_MODELS]


def _brute_force(model, X, background):
    """Shapley values of the model's log-odds from the definition, over every coalition."""
    from itertools import combinations
    from math import comb

    d, bg = X.shape[1], background.to_numpy(float)
    out = np.zeros(X.shape)
    for i, x in enumerate(X.to_numpy(float)):
        Z = np.repeat(bg[None], 2**d, axis=0)
        for mask in range(2**d):
            known = [j for j in range(d) if mask >> j & 1]
            Z[mask][:, known] = x[known]
        frame = type(X)(Z.reshape(-1, d), columns=X.columns)
        v = model.decision_function(frame).reshape(2**d, len(bg)).mean(axis=1)
        for j in range(d):
            others = [m for m in range(d) if m != j]
            for size in range(d):
                weight = 1 / (d * comb(d - 1, size))
                for s in combinations(others, size):
                    mask = sum(1 << m for m in s)
                    out[i, j] += weight * (v[mask | 1 << j] - v[mask])
    return out


@pytest.mark.parametrize("name", TREES)
def test_interventional_shap_equals_brute_force(name, data):
    X_train, y_train, X_test = data
    model = build_calibrated_model(name).fit(X_train, y_train)
    background, students = X_train.iloc[:12], X_test.iloc[:2]
    explainer = ShapExplainer(model, background=background, interventional_trees=True)
    assert explainer.method == "TreeExplainer (interventional)"
    np.testing.assert_allclose(
        explainer.explain(students).values,
        _brute_force(model, students, background),
        atol=1e-5,
    )


@pytest.mark.parametrize("name", TREES)
def test_interventional_shap_adds_up_for_values_on_a_split_point(name, data):
    """SHAP keeps split points in single precision, which sent such students the wrong way."""
    X_train, y_train, X_test = data
    model = build_calibrated_model(name).fit(X_train, y_train)
    explainer = ShapExplainer(model, background=X_train.iloc[:50], interventional_trees=True)
    on_split = X_test.copy()
    for j, f in enumerate(FEATURE_COLUMNS):
        points = explainer.to_splits.splits[j]
        if len(points):
            on_split[f] = np.resize(points, len(on_split))
    for X in (X_test, on_split):
        res = explainer.explain(X)
        total = res.base_value + res.values.sum(axis=1)
        np.testing.assert_allclose(total, model.decision_function(X), atol=1e-4)
