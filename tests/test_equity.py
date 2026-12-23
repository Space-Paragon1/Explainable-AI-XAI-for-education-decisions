"""
test_equity.py — The two harms, their gaps and three mitigations, on cases with known answers.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from xai_ed.equity import (
    INTERSECTION,
    apply_thresholds,
    attribution_gap,
    calibration_by_group,
    equalized_odds_gap,
    exponentiated_gradient,
    gap,
    gap_inference,
    group_labels,
    group_thresholds,
    harm_rates,
    mean_harm,
    pareto_front,
    proxy_audit,
    reweighing,
    ses_cuts,
)


def _class(missed=(0.5, 0.25), needless=(0.1, 0.3), n=40):
    """Two groups of n at-risk and n on-track students each, with the harms asked for."""
    y, flagged, groups = [], [], []
    for g, m, s in zip("ab", missed, needless, strict=True):
        y += [0] * n + [1] * n
        flagged += [0] * int(m * n) + [1] * (n - int(m * n))
        flagged += [1] * int(s * n) + [0] * (n - int(s * n))
        groups += [g] * (2 * n)
    return np.array(y), np.array(flagged), np.array(groups)


# ── Harms and gaps ────────────────────────────────────────────────────────────


def test_both_harms_and_their_gaps_by_hand():
    y, flagged, groups = _class()
    rates = harm_rates(y, flagged, groups)
    assert rates["a"]["missed_support"] == 0.5 and rates["b"]["missed_support"] == 0.25
    assert rates["a"]["stigma"] == 0.1 and rates["b"]["stigma"] == 0.3
    worst = gap(rates, "missed_support")
    assert (worst["gap"], worst["worst"], worst["best"]) == (0.25, "a", "b")
    assert gap(rates, "stigma")["worst"] == "b"
    assert equalized_odds_gap(y, flagged, groups) == pytest.approx(0.25)
    assert mean_harm(y, flagged) == pytest.approx((0.375 + 0.2) / 2)


def test_small_groups_are_counted_but_not_judged():
    y, flagged, groups = _class()
    groups = groups.astype(object)
    groups[:5] = "c"  # five at-risk students
    rates = harm_rates(y, flagged, groups)
    assert rates["c"]["n"] == 5 and rates["c"]["missed_support"] is None
    found = gap(rates, "missed_support")
    assert found["groups_judged"] == 2 and found["groups"] == 3
    assert gap({"a": rates["a"], "c": rates["c"]}, "missed_support") is None


def test_chance_alone_makes_a_gap_and_a_real_one_stands_out():
    rng = np.random.default_rng(0)
    y, groups = np.zeros(400, dtype=int), np.repeat(list("abcd"), 100)
    alike = (rng.random(400) < 0.6).astype(int)
    none = gap_inference(y, alike, groups, "missed_support", 2000, 0.95, seed=1)
    assert none["by_chance"] > 0.05 and none["p_value"] > 0.05
    unequal = np.where(groups == "a", rng.random(400) < 0.3, rng.random(400) < 0.7).astype(int)
    real = gap_inference(y, unequal, groups, "missed_support", 2000, 0.95, seed=1)
    assert real["p_value"] < 0.01
    low, high = real["interval"]
    assert low < gap(harm_rates(y, unequal, groups), "missed_support")["gap"] < high


def test_the_chance_gap_equals_shuffled_groups():
    y, flagged, groups = _class(missed=(0.5, 0.25))
    exact = gap_inference(y, flagged, groups, "missed_support", 4000, 0.95, seed=3)["by_chance"]
    rng = np.random.default_rng(4)
    at_risk = y == 0
    dealt = []
    for _ in range(2000):
        g = rng.permutation(groups[at_risk])
        missed = 1 - flagged[at_risk]
        dealt.append(abs(missed[g == "a"].mean() - missed[g == "b"].mean()))
    assert exact == pytest.approx(np.mean(dealt), abs=0.006)


def test_groups_on_every_axis_and_together():
    people = pd.DataFrame(
        {"ses_index": [0.1, 0.5, 0.9], "first_gen": [1, 0, 0], "gender": [0, 1, 2]}
    )
    labels = group_labels(people, ses_cuts(people["ses_index"]))
    assert labels["ses_index"].tolist() == ["Low SES", "Middle SES", "High SES"]
    assert labels[INTERSECTION].tolist()[0] == "Low SES, First-gen, Female"


def test_calibration_of_a_group_that_is_underrated():
    rng = np.random.default_rng(1)
    groups = np.repeat(["a", "b"], 2000)
    p = rng.uniform(0.3, 0.9, 4000)
    y = (rng.random(4000) < np.where(groups == "a", p, np.minimum(p + 0.1, 1))).astype(int)
    out = calibration_by_group(y, p, groups)
    assert out["a"]["interval"][0] < 0 < out["a"]["interval"][1]
    assert out["b"]["error"] == pytest.approx(-0.1, abs=0.03) and out["b"]["interval"][1] < 0


# ── Proxies ───────────────────────────────────────────────────────────────────


def test_a_proxy_is_found_and_noise_is_not():
    rng = np.random.default_rng(2)
    member = rng.integers(0, 2, 600)
    X = pd.DataFrame({"proxy": member + rng.normal(0, 0.8, 600), "noise": rng.normal(size=600)})
    X.loc[:20, "noise"] = np.nan
    found = proxy_audit(X, member, seed=0)
    assert found["roc_auc"] > 0.75
    assert next(iter(found["each_feature"])) == "proxy" and found["each_feature"]["noise"] < 0.56


def test_attribution_differences_add_up():
    rng = np.random.default_rng(3)
    phi = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("xyz"))
    member = np.arange(200) % 2
    phi.loc[member == 1, "y"] -= 1
    out = attribution_gap(phi, member)
    total = phi.sum(axis=1)
    assert out["total"] == pytest.approx(total[member == 1].mean() - total[member == 0].mean())
    assert next(iter(out["features"])) == "y" and out["features"]["y"]["interval"][1] < 0


# ── Mitigation ────────────────────────────────────────────────────────────────


def test_reweighing_makes_outcome_and_group_independent():
    y = np.array([1] * 30 + [0] * 10 + [1] * 10 + [0] * 30)
    g = np.array(["a"] * 40 + ["b"] * 40)
    w = reweighing(y, g)
    assert w.mean() == pytest.approx(1)
    share = [np.average(y[g == k], weights=w[g == k]) for k in "ab"]
    assert share[0] == pytest.approx(share[1])
    np.testing.assert_allclose(reweighing(y, g, strength=0), 1)


def test_group_thresholds_reach_the_target_in_every_group():
    rng = np.random.default_rng(5)
    g = np.repeat(["a", "b"], 1000)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.4 * y + rng.uniform(0, 0.5, 2000) + 0.1 * (g == "b"), 0, 1)
    own = group_thresholds(y, p, g, 0.8, common=0.5)
    flagged = apply_thresholds(p, g, own)
    for k in "ab":
        assert flagged[(g == k) & (y == 0)].mean() == pytest.approx(0.8, abs=0.01)
    half = group_thresholds(y, p, g, 0.8, common=0.5, strength=0.5)
    assert half["a"] == pytest.approx((own["a"] + 0.5) / 2)


def test_constrained_training_narrows_the_gap_and_its_slack_is_respected():
    rng = np.random.default_rng(6)
    n = 3000
    group = rng.integers(0, 2, n)
    skill = rng.normal(size=n)
    X = pd.DataFrame({"skill": skill, "proxy": group + rng.normal(0, 0.3, n)})
    y = (skill + 0.9 * group + rng.normal(size=n) > 0.4).astype(int)

    def fit(labels, weights):
        if len(set(labels)) == 1:
            return lambda frame: np.full(len(frame), float(labels[0]))
        model = LogisticRegression().fit(X, labels, sample_weight=weights)
        return lambda frame: model.predict(frame).astype(float)

    free = 1 - fit(y, np.ones(n))(X)
    fair = exponentiated_gradient(fit, X, y, group, slack=0.02)
    assert fair.gap_reached <= 0.02 + 1e-6
    assert fair.weights.sum() == pytest.approx(1) and (fair.weights >= 0).all()
    before = equalized_odds_gap(y, free, group.astype(str))
    lottery = fair.flag_share(X)
    after = max(
        abs(lottery[(y == o) & (group == 0)].mean() - lottery[(y == o) & (group == 1)].mean())
        for o in (0, 1)
    )
    assert before > 0.15 and after < 0.06
    assert set(np.unique(fair.flagged(X))) <= {0.0, 1.0}


def test_the_front_holds_what_nothing_beats():
    points = [(0.1, 0.5), (0.2, 0.3), (0.2, 0.4), (0.4, 0.3), (0.3, 0.1)]
    assert pareto_front(points) == [0, 1, 4]
    assert pareto_front([(1.0, 1.0), (1.0, 1.0)]) == [0, 1]  # equals do not beat each other


def test_the_sets_are_checked_within_each_group():
    """One group the model is overconfident about is covered less, however good the total."""
    from types import SimpleNamespace

    from xai_ed.equity_audit import _sets_by_group

    rng = np.random.default_rng(0)
    n = 4000
    p = rng.uniform(0.05, 0.95, n)
    low = np.arange(n) % 2 == 0
    y = (rng.uniform(size=n) < np.where(low, 0.5 * p, p)).astype(int)  # too hopeful about low
    model = SimpleNamespace(oof_p_mastery_=p, oof_y_=y)
    groups = pd.DataFrame(
        {"ses_index": np.where(low, "Low SES", "High SES"), "first_gen": ["First-gen"] * n}
    )
    groups.loc[:19, "first_gen"] = "Continuing"
    found = _sets_by_group(model, y, p, groups, alpha=0.1)
    ses, first = found["ses_index"], found["first_gen"]
    assert first["First-gen"]["coverage_at_risk"] == pytest.approx(0.9, abs=0.01)
    assert ses["Low SES"]["coverage_at_risk"] < 0.88 < ses["High SES"]["coverage_at_risk"]
    assert first["Continuing"]["refer_rate"] is None  # twenty students say nothing
