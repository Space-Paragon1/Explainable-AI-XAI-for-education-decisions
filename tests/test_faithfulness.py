"""
test_faithfulness.py — Checks on explanations that need no ground truth.

The models here are formulas, so the right answer of every measure is known beforehand.
"""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xai_ed import faithfulness as F

COLUMNS = ["a", "b", "c", "d", "e"]
WEIGHTS = np.array([3.0, -2.0, 1.0, 0.5, 0.0])


def additive(rows: pd.DataFrame) -> np.ndarray:
    return rows.to_numpy(float) @ WEIGHTS


def interacting(rows: pd.DataFrame) -> np.ndarray:
    x = rows.to_numpy(float)
    return 2 * x[:, 0] * x[:, 1] + x[:, 2] - 0.5 * x[:, 3]


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(12, 5)), columns=COLUMNS)
    background = pd.DataFrame(rng.normal(size=(25, 5)), columns=COLUMNS)
    return X, background


def exact(X: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
    """The Shapley values of ``additive``, in closed form."""
    return (X.to_numpy() - background.to_numpy().mean(axis=0)) * WEIGHTS


ALONE = F.Reasons.of(COLUMNS)


# ── Columns and reasons ───────────────────────────────────────────────────────


def test_columns_that_belong_together_are_one_reason():
    reasons = F.Reasons.of(["age", "maths", "art", "clicks"], {"Course": ("maths", "art")})
    assert reasons.names == ("age", "Course", "clicks")
    assert reasons.columns(1).tolist() == [1, 2]
    assert reasons.add_up(np.array([[1.0, 2.0, -5.0, 4.0]])).tolist() == [[1.0, -3.0, 4.0]]


# ── Taking reasons away ───────────────────────────────────────────────────────


def test_nothing_taken_away_is_the_prediction_and_everything_the_average(data, monkeypatch):
    X, background = data
    away = np.zeros((len(X), 2, 5), dtype=bool)
    away[:, 1] = True
    out = F.output_without(interacting, X, background, away, ALONE)
    assert out[:, 0] == pytest.approx(interacting(X))
    assert out[:, 1] == pytest.approx(np.full(len(X), interacting(background).mean()))
    monkeypatch.setattr(F, "CHUNK_ROWS", 60)  # in small parts, with the same result
    assert F.output_without(interacting, X, background, away, ALONE) == pytest.approx(out)


def test_columns_of_one_reason_are_taken_away_together():
    """No student is ever in two courses, or in none."""
    seen = []

    def score(rows: pd.DataFrame) -> np.ndarray:
        seen.append(rows)
        return rows["x"].to_numpy(float)

    course = np.eye(3)
    X = pd.DataFrame(np.c_[[1.0, 2.0, 3.0], course], columns=["x", "k", "l", "m"])
    background = X.iloc[::-1].reset_index(drop=True)
    reasons = F.Reasons.of(X.columns, {"Course": ("k", "l", "m")})
    rng = np.random.default_rng(0)
    phi = np.ones((3, 2))
    F.removal_scores(score, X, background, phi, reasons, rng)
    F.sensitivity_n(score, X, background, phi, reasons, rng)
    rows = pd.concat(seen)
    assert (rows[["k", "l", "m"]].sum(axis=1) == 1).all()


def test_missing_values_can_be_taken_away_and_put_in(data):
    X, background = data
    X, background = X.copy(), background.copy()
    X.loc[0, "a"] = background.loc[1, "b"] = np.nan

    def filled(rows: pd.DataFrame) -> np.ndarray:
        return additive(rows.fillna(0.0))

    areas = F.removal_scores(
        filled, X, background, np.ones((len(X), 5)), ALONE, np.random.default_rng(0)
    )
    assert all(np.isfinite(v).all() for v in areas.values())


def test_exact_attributions_of_an_additive_model_are_perfectly_faithful(data):
    X, background = data
    rng = np.random.default_rng(1)
    areas = F.removal_scores(additive, X, background, exact(X, background), ALONE, rng)
    for kind in ("deletion", "insertion"):
        assert F.relative_faithfulness(areas, kind, "explained") == pytest.approx([1.0])
        # one list for everyone cannot do better, and here it does worse
        assert F.relative_faithfulness(areas, kind, "one_list")[0] < 0.9
    n = F.sensitivity_n(additive, X, background, exact(X, background), ALONE, rng)
    assert n == pytest.approx(np.ones(len(X)))


def test_wrong_attributions_score_lower(data):
    X, background = data
    phi = exact(X, background)

    def scores(attributions: np.ndarray) -> tuple[float, float]:
        rng = np.random.default_rng(1)
        areas = F.removal_scores(additive, X, background, attributions, ALONE, rng, 30)
        n = F.sensitivity_n(additive, X, background, attributions, ALONE, rng)
        return float(F.relative_faithfulness(areas, "deletion", "explained")[0]), float(n.mean())

    shuffled = np.random.default_rng(5).permuted(phi, axis=1)
    assert scores(-phi)[0] < -0.5 and scores(-phi)[1] == pytest.approx(-1.0)
    assert scores(-phi)[0] < scores(shuffled)[0] < scores(phi)[0]
    assert abs(scores(shuffled)[1]) < 0.5


def test_the_best_order_is_the_best_of_all_orders(data):
    """Greedy search against every one of the 120 orders, for an additive model."""
    X, background = data
    X = X.iloc[:4]
    phi = exact(X, background)
    areas = F.removal_scores(additive, X, background, phi, ALONE, np.random.default_rng(0))
    start, end = additive(X), additive(background).mean()
    toward = np.where(start >= end, 1, -1)
    every = [
        toward * np.mean([phi[:, order[:k]].sum(axis=1) for k in range(1, 5)], axis=0)
        for order in permutations(range(5))
    ]
    assert areas["deletion_best"] == pytest.approx(np.max(every, axis=0))
    many = F.removal_scores(additive, X, background, phi, ALONE, np.random.default_rng(0), 3000)
    error = np.std(every, axis=0) / np.sqrt(3000)  # of a mean over 3000 random orders
    assert (np.abs(many["deletion_random"] - np.mean(every, axis=0)) < 4 * error).all()


def test_a_model_with_an_interaction_is_not_described_perfectly_by_a_sum(data):
    X, background = data
    phi = np.zeros((len(X), 5))
    base = interacting(background).mean()
    for order in permutations(range(5)):  # Shapley values by brute force
        gone = np.array([np.isin(range(5), order[k:]) for k in range(6)])
        path = F.output_without(
            interacting, X, background, gone[None].repeat(len(X), axis=0), ALONE
        )
        phi[:, order] += np.diff(path, axis=1) / 120
    assert phi.sum(axis=1) == pytest.approx(interacting(X) - base)
    n = F.sensitivity_n(interacting, X, background, phi, ALONE, np.random.default_rng(0))
    assert 0.5 < n.mean() < 0.999


def test_weights_resample_the_students(data):
    X, background = data
    phi = np.random.default_rng(5).permuted(exact(X, background), axis=1)
    areas = F.removal_scores(additive, X, background, phi, ALONE, np.random.default_rng(1))
    twice_first = np.zeros((1, len(X)))
    twice_first[0, 0] = 2
    alone = {k: v[:1] for k, v in areas.items()}
    assert F.relative_faithfulness(areas, "deletion", "explained", twice_first) == pytest.approx(
        F.relative_faithfulness(alone, "deletion", "explained")
    )
    flat = {k: np.zeros(3) for k in areas}  # a model that predicts the same for everyone
    assert np.isnan(F.relative_faithfulness(flat, "deletion", "explained")).all()


# ── Holding still ─────────────────────────────────────────────────────────────


def test_refits_that_agree_and_refits_that_do_not():
    phi = np.array([[3.0, 2.0, -1.0], [1.0, -2.0, 3.0]])
    same = F.refit_agreement([phi, 2 * phi, phi], k=2)
    assert all(v.tolist() == [1.0, 1.0] for v in same.values())
    other = np.array([[3.0, 2.0, -1.0], [-3.0, 2.0, -1.0]])
    found = F.refit_agreement([phi, other], k=2)
    assert found["rank_agreement"].tolist() == [1.0, -1.0]
    assert found["same_main_reason"].tolist() == [1.0, 0.0]
    assert found["top_k_jaccard"].tolist() == [1.0, pytest.approx(1 / 3)]
    assert found["sign_agreement"].tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="at least two"):
        F.refit_agreement([phi], k=2)


def test_one_list_for_everyone_is_noticed():
    same = np.tile([[3.0, -2.0, 1.0]], (4, 1))
    assert F.like_everyone(same).tolist() == [1.0] * 4
    personal = np.array([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0], [0.1, 0.2, 0.3]])
    assert F.like_everyone(personal).tolist() == [1.0, 1.0, -1.0]


def test_a_nudged_student_is_a_possible_student():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame(
        {
            "mark": rng.normal(50, 10, 400).round(),
            "rare": (np.arange(400) < 4).astype(float),  # yes for one student in a hundred
            "days": np.where(rng.random(400) < 0.2, np.nan, rng.integers(0, 60, 400)),
            "none": np.full(400, np.nan),
        }
    )
    X = reference.iloc[:100]
    near = F.nudge(X, reference, np.random.default_rng(1), width=0.05)
    assert near.index.equals(X.index) and list(near) == list(X)
    assert near["rare"].equals(X["rare"])
    assert near["days"].isna().equals(X["days"].isna()) and near["none"].isna().all()
    assert set(near["mark"]) <= set(reference["mark"])
    assert (near["mark"] != X["mark"]).any()
    share = reference["mark"].rank(pct=True, method="average")
    at = dict(zip(reference["mark"], share, strict=True))
    moved = near["mark"].map(at) - X["mark"].map(at)
    assert moved.abs().max() < 0.05 + 0.03  # the width, and half of a tied value's own share
    assert X.equals(reference.iloc[:100]), "the original is left alone"


# ── Remove and retrain ────────────────────────────────────────────────────────


def test_the_features_to_drop_follow_the_mean_attribution():
    phi = np.array([[0.1, -5.0, 1.0, 0.0], [0.2, 4.0, -2.0, 0.0]])
    sets = F.feature_sets(phi, 2, np.random.default_rng(0), random_sets=6)
    assert [s.tolist() for s in sets["top"]] == [[1, 2]]
    assert [s.tolist() for s in sets["bottom"]] == [[0, 3]]
    assert len(sets["random"]) == 6 and all(len(set(s)) == 2 for s in sets["random"])
    for size in (0, 4):
        with pytest.raises(ValueError, match="between 1 and 3"):
            F.feature_sets(phi, size, np.random.default_rng(0), 1)


def test_the_example_in_the_docs_works(capsys):
    text = (Path(__file__).resolve().parents[1] / "docs" / "explanation-checks.md").read_text()
    code = text.split("```python\n")[1].split("```")[0]
    exec(compile(code, "docs/explanation-checks.md", "exec"), {})
    shown = text.split("```text\n")[1].split("```")[0]
    assert capsys.readouterr().out.strip() == shown.strip()
