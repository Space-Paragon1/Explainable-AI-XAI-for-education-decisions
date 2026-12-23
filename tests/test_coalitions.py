"""
test_coalitions.py — Exact Shapley values and interactions against independent answers.
"""

import numpy as np
import pandas as pd
import pytest

from xai_ed.coalitions import (
    Copula,
    coalitions,
    conditional_values,
    interaction_values,
    marginal_values,
    shapley_values,
)
from xai_ed.config import FEATURE_COLUMNS
from xai_ed.explain import ShapExplainer
from xai_ed.simulator import TRUE_TERMS, true_effects, true_logit


@pytest.fixture(scope="module")
def students(synthetic_df):
    X = synthetic_df[FEATURE_COLUMNS]
    return X.iloc[:6], X.iloc[50:80]


def test_every_set_once():
    sets = coalitions(4)
    assert sets.shape == (16, 4) and len({tuple(s) for s in sets}) == 16
    assert not sets[0].any() and sets[-1].all()
    with pytest.raises(ValueError):
        coalitions(20)


def test_shapley_values_of_a_known_game():
    """The glove game: one left glove (0), two right ones (1, 2); a pair is worth 1."""
    v = np.array([[float(s[0] and (s[1] or s[2])) for s in coalitions(3)]])
    assert shapley_values(v)[0] == pytest.approx([2 / 3, 1 / 6, 1 / 6])


def test_the_truth_gets_its_true_effects(students):
    X, background = students
    phi = shapley_values(marginal_values(true_logit, X, background))
    assert phi == pytest.approx(true_effects(X, background)[0].to_numpy(), abs=1e-10)


def test_agrees_with_the_explainer(trained_logreg, students):
    X, background = students
    phi = shapley_values(marginal_values(trained_logreg.decision_function, X, background))
    exact = ShapExplainer(trained_logreg, background=background).explain(X).values
    assert phi == pytest.approx(exact, abs=1e-8)


def test_interactions_add_up_and_find_only_the_true_pair(students):
    X, background = students
    v = marginal_values(true_logit, X, background)
    pairs = interaction_values(v)
    assert pairs.sum(axis=2) == pytest.approx(shapley_values(v), abs=1e-10)
    assert pairs == pytest.approx(np.swapaxes(pairs, 1, 2))
    (true_pair,) = [t.features for t in TRUE_TERMS if len(t.features) == 2]
    for i, a in enumerate(FEATURE_COLUMNS):
        for j, b in enumerate(FEATURE_COLUMNS):
            if i != j:
                assert (np.abs(pairs[:, i, j]).max() > 1e-6) == ({a, b} == set(true_pair))


@pytest.fixture(scope="module")
def related():
    r = np.array([[1, 0.6, 0], [0.6, 1, 0.3], [0, 0.3, 1.0]])
    z = np.random.default_rng(0).multivariate_normal(np.zeros(3), r, 8000)
    return pd.DataFrame(z, columns=list("abc")), r


def test_conditional_values_match_the_closed_form(related):
    """A linear function of normal features: the unknown ones take their conditional mean."""
    Z, r = related
    beta = np.array([1.0, 0.0, 2.0])
    X = Z.iloc[:30]
    v = conditional_values(lambda F: F.to_numpy() @ beta, X, Copula.fit(Z), n_draws=400)
    exact = np.empty_like(v)
    for s, known in enumerate(coalitions(3)):
        k, u = np.flatnonzero(known), np.flatnonzero(~known)
        z = X.to_numpy().copy()
        z[:, u] = z[:, k] @ np.linalg.solve(r[np.ix_(k, k)], r[np.ix_(k, u)]) if len(k) else 0
        exact[:, s] = z @ beta
    assert shapley_values(v) == pytest.approx(shapley_values(exact), abs=0.12)
    # b is never used, but it goes together with a and c
    assert np.abs(shapley_values(v)[:, 1]).mean() > 0.3
    marginal = shapley_values(marginal_values(lambda F: F.to_numpy() @ beta, X, Z.iloc[:50]))
    assert np.abs(marginal[:, 1]).max() < 1e-10


def test_draws_keep_the_known_values_and_the_range(related):
    Z, _ = related
    copula = Copula.fit(Z)
    x = Z.to_numpy()[:4]
    known = np.array([True, False, False])
    noise = np.random.default_rng(1).standard_normal((500, 3))
    drawn = copula.draw(x, known, noise)
    assert (drawn[:, :, 0] == x[:, [0]]).all()
    assert drawn[:, :, 1].min() >= Z["b"].min() and drawn[:, :, 1].max() <= Z["b"].max()
    assert np.sign(drawn[:, :, 1].mean(axis=1)).tolist() == np.sign(x[:, 0]).tolist()


def test_the_copula_needs_complete_records_and_survives_a_constant(related):
    Z, _ = related
    with pytest.raises(ValueError, match="complete"):
        Copula.fit(Z.mask(Z > 1))
    constant = Copula.fit(Z.assign(c=1.0))
    drawn = constant.draw(
        Z.assign(c=1.0).to_numpy()[:2], np.array([True, False, False]), np.ones((3, 3))
    )
    assert (drawn[:, :, 2] == 1.0).all()
