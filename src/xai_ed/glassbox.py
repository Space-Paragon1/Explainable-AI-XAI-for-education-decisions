"""
glassbox.py — Models whose whole reasoning can be read, and exact SHAP for them.

Three glass-box models sit next to the black boxes (Rudin, 2019: for high-stakes
decisions, use an interpretable model if one does as well):

* ``SparseGAM`` — a generalized additive model. Each feature gets a smooth cubic-spline
  shape function; a group-lasso penalty removes whole features, and a second-difference
  penalty keeps the curves smooth (P-splines, Eilers & Marx, 1996). The penalty is chosen
  by cross-validation with the one-standard-error rule.
* ``PointsScorecard`` — a point-based risk score of the kind used on paper: each feature is
  cut into a few bins with round edges, each bin carries 0 to ``max_points`` risk points, and
  the total maps to a probability. Features are chosen by the same group lasso, at most
  ``max_features`` of them; points are rounded coefficients, scaled to fit the data best.
* The Explainable Boosting Machine (InterpretML), built in ``train_model.build_model``:
  boosted shape functions plus a few pairwise interactions (GA²M, Lou et al., 2013).

All three are additive in the log-odds: an intercept plus terms of one or two features.
For such a model interventional SHAP values have a closed form: a one-feature term t(x)
contributes t(x) − E_b[t] to its feature, and a two-feature term is split between its
features by the two-player Shapley value. ``additive_shap`` computes it exactly (no
sampling), so the explanations of a glass box are as exact as TreeExplainer's.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

from .train_model import fit_platt

# Classifier classes whose log-odds are a sum of terms of one or two features
ADDITIVE_CLASSES = {"SparseGAM", "PointsScorecard", "ExplainableBoostingClassifier"}


# ── Additive models: terms and exact SHAP ────────────────────────────────────


def is_additive(clf: Any) -> bool:
    return clf.__class__.__name__ in ADDITIVE_CLASSES


def term_scores(clf: Any, X: np.ndarray) -> np.ndarray:
    """(n, n_terms) log-odds contribution of each term; their sum plus the intercept is
    the classifier's decision function."""
    if hasattr(clf, "term_scores"):
        return np.asarray(clf.term_scores(X), dtype=float)
    return np.asarray(clf.eval_terms(X), dtype=float)  # InterpretML EBM


def intercept(clf: Any) -> float:
    return float(np.ravel(clf.intercept_)[0])


def additive_shap(
    clf: Any, X: np.ndarray, background: np.ndarray, chunk_rows: int = 200_000
) -> tuple[np.ndarray, float]:
    """
    Exact interventional SHAP values of an additive classifier's log-odds.

    Returns (phi, base) with phi of shape (n, n_features) and base the background's mean
    log-odds, so that ``base + phi.sum(1) == decision_function(X)`` for every row.
    """
    X = np.asarray(X, dtype=float)
    B = np.asarray(background, dtype=float)
    n, d = X.shape
    m = len(B)
    tx, tb = term_scores(clf, X), term_scores(clf, B)
    v_none = tb.mean(axis=0)
    phi = np.zeros((n, d))
    pairs = [(t, f) for t, f in enumerate(clf.term_features_) if len(f) == 2]

    def mixed_means(keep: int) -> np.ndarray:
        """E_b over the background of every term, with feature ``keep`` set to each x."""
        out = np.empty((n, tx.shape[1]))
        rows = max(1, chunk_rows // m)
        for s in range(0, n, rows):
            xs = X[s : s + rows]
            Z = np.repeat(B[None, :, :], len(xs), axis=0)
            Z[:, :, keep] = xs[:, keep][:, None]
            out[s : s + rows] = term_scores(clf, Z.reshape(-1, d)).reshape(len(xs), m, -1).mean(1)
        return out

    known: dict[int, np.ndarray] = {}
    for t, f in enumerate(clf.term_features_):
        if len(f) == 1:
            phi[:, f[0]] += tx[:, t] - v_none[t]
        elif len(f) != 2:  # pragma: no cover - EBM is built with pairs at most
            raise NotImplementedError("additive_shap handles terms of one or two features")
    for t, (j, k) in pairs:
        for feat in (j, k):
            if feat not in known:
                known[feat] = mixed_means(feat)
        v_j, v_k = known[j][:, t], known[k][:, t]
        phi[:, j] += 0.5 * ((v_j - v_none[t]) + (tx[:, t] - v_k))
        phi[:, k] += 0.5 * ((v_k - v_none[t]) + (tx[:, t] - v_j))
    base = intercept(clf) + float(v_none.sum())
    return phi, base


# ── Group-lasso logistic regression (shared by the GAM and the scorecard) ─────


def _group_prox(w: np.ndarray, sizes: np.ndarray, thr: float) -> np.ndarray:
    """Block soft-thresholding for contiguous groups of the given sizes."""
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    norms = np.sqrt(np.add.reduceat(w * w, starts))
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(norms > 0, np.maximum(0.0, 1.0 - thr * np.sqrt(sizes) / norms), 0.0)
    return w * np.repeat(scale, sizes)


def _lipschitz(Z: np.ndarray, smoothing: float, P: np.ndarray | None) -> float:
    n = len(Z)
    Za = np.column_stack([np.ones(n), Z])
    L = 0.25 * np.linalg.norm(Za, 2) ** 2 / n
    if P is not None and smoothing > 0:
        L += smoothing * float(np.linalg.eigvalsh(P).max())
    return float(L)


def _fit_group_logistic(
    Z: np.ndarray,
    y: np.ndarray,
    sizes: np.ndarray,
    lam: float,
    L: float,
    w0: np.ndarray,
    b0: float,
    smoothing: float = 0.0,
    P: np.ndarray | None = None,
    max_iter: int = 5000,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """
    Minimise mean log-loss + lam * sum_g sqrt(|g|) ||w_g|| + smoothing/2 * w'Pw by FISTA
    with adaptive restart (O'Donoghue & Candès, 2015). The intercept is not penalised.
    """
    n = len(Z)
    w, b = w0.copy(), float(b0)
    vw, vb, t = w.copy(), b, 1.0
    step = 1.0 / L
    for _ in range(max_iter):
        r = expit(Z @ vw + vb) - y
        gw = Z.T @ r / n
        if P is not None and smoothing > 0:
            gw = gw + smoothing * (P @ vw)
        w_new = _group_prox(vw - step * gw, sizes, step * lam)
        b_new = vb - step * float(r.mean())
        if np.dot(vw - w_new, w_new - w) + (vb - b_new) * (b_new - b) > 0:
            t = 1.0  # momentum overshot: restart
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_new
        vw = w_new + mom * (w_new - w)
        vb = b_new + mom * (b_new - b)
        delta = max(float(np.max(np.abs(w_new - w), initial=0.0)), abs(b_new - b))
        w, b, t = w_new, b_new, t_new
        if delta < tol:
            break
    return w, b


def _lambda_max(Z: np.ndarray, y: np.ndarray, sizes: np.ndarray) -> float:
    """The smallest penalty at which every group is zero."""
    g = Z.T @ (np.full(len(y), y.mean()) - y) / len(y)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    return float(np.max(np.sqrt(np.add.reduceat(g * g, starts)) / np.sqrt(sizes)))


def _log_loss(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def _second_difference_penalty(sizes: Sequence[int]) -> np.ndarray:
    """Block-diagonal D'D with D the second-difference matrix of each feature's coefficients."""
    total = int(sum(sizes))
    P = np.zeros((total, total))
    start = 0
    for k in sizes:
        if k >= 3:
            D = np.diff(np.eye(k), n=2, axis=0)
            P[start : start + k, start : start + k] = D.T @ D
        start += k
    return P


# ── Sparse GAM ────────────────────────────────────────────────────────────────


class SparseGAM(ClassifierMixin, BaseEstimator):
    """
    Logistic GAM with one cubic-spline shape function per feature, sparse at the
    feature level (group lasso) and smooth (second-difference penalty).

    Fitted attributes
    -----------------
    intercept_     : log-odds when every shape function is at its training mean
    term_features_ : [(0,), (1,), ...] one term per input feature
    selected_      : indices of the features whose shape function is not zero
    penalties_     : the group-lasso penalties tried, largest first
    penalty_       : the one chosen by cross-validation
    cv_loss_       : mean validation log-loss at each of them
    """

    def __init__(
        self,
        n_knots: int = 6,
        degree: int = 3,
        smoothing: float = 0.01,
        n_penalties: int = 20,
        cv: int = 5,
        one_se_rule: bool = True,
        random_state: int = 42,
    ):
        self.n_knots = n_knots
        self.degree = degree
        self.smoothing = smoothing
        self.n_penalties = n_penalties
        self.cv = cv
        self.one_se_rule = one_se_rule
        self.random_state = random_state

    # Basis: B-splines on quantile knots, centered on the training data
    def _basis(self, X: np.ndarray) -> np.ndarray:
        blocks = []
        for j, spline in enumerate(self.splines_):
            if spline is None:
                continue
            blocks.append(spline.transform(X[:, [j]]) - self.basis_mean_[j])
        return np.column_stack(blocks) if blocks else np.zeros((len(X), 0))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        d = X.shape[1]
        self.splines_: list[SplineTransformer | None] = []
        self.basis_mean_: dict[int, np.ndarray] = {}
        sizes, owners = [], []
        for j in range(d):
            knots = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_knots)))
            if len(knots) < 2:
                self.splines_.append(None)  # constant feature: no shape function
                continue
            spline = SplineTransformer(
                knots=knots.reshape(-1, 1), degree=self.degree, extrapolation="constant"
            ).fit(X[:, [j]])
            self.splines_.append(spline)
            self.basis_mean_[j] = spline.transform(X[:, [j]]).mean(axis=0)
            k = int(spline.n_features_out_)
            sizes.append(k)
            owners.append(j)
        Z = self._basis(X)
        starts = np.cumsum([0, *sizes])
        groups = [np.arange(starts[g], starts[g + 1]) for g in range(len(sizes))]
        size_arr = np.asarray(sizes, dtype=int)
        P = _second_difference_penalty(sizes)

        lam_max = _lambda_max(Z, y, size_arr) if groups else 0.0
        lams = lam_max * np.logspace(0, -3, self.n_penalties)

        def path(Zf, yf, upto: int | None = None):
            """Warm-started fits from the largest penalty down (to ``upto``)."""
            L = _lipschitz(Zf, self.smoothing, P)
            w, b = np.zeros(Zf.shape[1]), _logit(float(yf.mean()))
            fits = []
            for lam in lams[: len(lams) if upto is None else upto]:
                w, b = _fit_group_logistic(Zf, yf, size_arr, lam, L, w, b, self.smoothing, P)
                fits.append((w.copy(), b))
            return fits

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        losses = np.zeros((self.cv, len(lams)))
        for f, (tr, va) in enumerate(skf.split(Z, y.astype(int))):
            for i, (w, b) in enumerate(path(Z[tr], y[tr])):
                losses[f, i] = _log_loss(y[va], Z[va] @ w + b)
        mean = losses.mean(axis=0)
        best = int(np.argmin(mean))
        if self.one_se_rule:
            se = losses[:, best].std(ddof=1) / np.sqrt(self.cv)
            best = int(np.flatnonzero(mean <= mean[best] + se)[0])  # largest penalty within 1 SE
        w, b = path(Z, y, upto=best + 1)[-1]

        self.penalties_ = lams.tolist()
        self.penalty_ = float(lams[best])
        self.cv_loss_ = mean.tolist()
        self.coef_: dict[int, np.ndarray] = {
            j: w[idx] for j, idx in zip(owners, groups, strict=True)
        }
        self.intercept_ = np.array([b])
        self.selected_ = [j for j in owners if np.any(self.coef_[j] != 0)]
        self.term_features_ = [(j,) for j in range(d)]
        self.n_features_in_ = d
        self.classes_ = np.array([0, 1])
        return self

    def term_scores(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros((len(X), self.n_features_in_))
        for j, spline in enumerate(self.splines_):
            if spline is not None and j in self.selected_:
                B = spline.transform(X[:, [j]]) - self.basis_mean_[j]
                out[:, j] = B @ self.coef_[j]
        return out

    def decision_function(self, X) -> np.ndarray:
        return intercept(self) + self.term_scores(X).sum(axis=1)

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)


# ── Points scorecard ─────────────────────────────────────────────────────────


def _round_edge(v: float) -> float:
    """Two significant figures: cut points a person can read off a form."""
    return float(f"{v:.2g}")


class PointsScorecard(ClassifierMixin, BaseEstimator):
    """
    A point-based at-risk score: bins with round edges, whole-number risk points per bin,
    and a logistic map from the total to P(mastery).

    Fitted attributes
    -----------------
    edges_     : per feature, the interior cut points; bin i is edges[i-1] <= x < edges[i]
    points_    : per feature, the risk points of each bin (all zero if the feature is unused)
    selected_  : features that carry points
    slope_, intercept_ : log-odds of mastery = intercept_ + slope_ * total points
    scale_     : multiplier from group-lasso coefficients to points, before rounding
    """

    def __init__(
        self,
        n_bins: int = 4,
        max_features: int = 6,
        max_points: int = 5,
        n_penalties: int = 30,
        min_bin_share: float = 0.05,
    ):
        self.n_bins = n_bins
        self.max_features = max_features
        self.max_points = max_points
        self.n_penalties = n_penalties
        self.min_bin_share = min_bin_share

    def _bin(self, X: np.ndarray, j: int) -> np.ndarray:
        return np.searchsorted(self.edges_[j], X[:, j], side="right")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        risk = 1.0 - y  # points count towards being at risk

        self.edges_: list[np.ndarray] = []
        for j in range(d):
            qs = np.quantile(X[:, j], np.arange(1, self.n_bins) / self.n_bins)
            edges = sorted({_round_edge(q) for q in qs})
            keep = [
                e
                for e in edges
                if min((X[:, j] < e).mean(), (X[:, j] >= e).mean()) >= self.min_bin_share
            ]
            self.edges_.append(np.array(keep, dtype=float))

        # One-hot bins, centered, one group per feature
        owners = [j for j in range(d) if len(self.edges_[j]) > 0]
        blocks = []
        for j in owners:
            onehot = np.eye(len(self.edges_[j]) + 1)[self._bin(X, j)]
            blocks.append(onehot - onehot.mean(axis=0))
        Z = np.column_stack(blocks) if blocks else np.zeros((n, 0))
        starts = np.cumsum([0, *[b.shape[1] for b in blocks]])
        groups = [np.arange(starts[g], starts[g + 1]) for g in range(len(blocks))]
        size_arr = np.diff(starts).astype(int)

        # Largest model on the penalty path that uses at most max_features features
        w = np.zeros(Z.shape[1])
        if groups:
            L = _lipschitz(Z, 0.0, None)
            lams = _lambda_max(Z, risk, size_arr) * np.logspace(0, -3, self.n_penalties)
            b = _logit(float(risk.mean()))
            for lam in lams:
                w_try, b = _fit_group_logistic(Z, risk, size_arr, lam, L, w, b)
                used = sum(np.any(w_try[idx] != 0) for idx in groups)
                if used > self.max_features:
                    break
                w = w_try

        # Shift each feature's bin coefficients so its lowest-risk bin is 0, then scale
        raw: dict[int, np.ndarray] = {}
        for j, idx in zip(owners, groups, strict=True):
            if np.any(w[idx] != 0):
                raw[j] = w[idx] - np.min(w[idx])
        top = max((float(r.max()) for r in raw.values()), default=0.0)

        def totals(points: dict[int, np.ndarray]) -> np.ndarray:
            tot = np.zeros(n)
            for j, pts in points.items():
                tot += pts[self._bin(X, j)]
            return tot

        def rounded(scale: float) -> dict[int, np.ndarray]:
            return {
                j: np.clip(np.rint(scale * r), 0, self.max_points).astype(int)
                for j, r in raw.items()
            }

        best: tuple[float, float, dict[int, np.ndarray]] = (np.inf, 0.0, {})
        if top > 0:
            for scale in np.linspace(0.5, self.max_points + 0.49, 120) / top:
                pts = rounded(scale)
                tot = totals(pts)
                if np.ptp(tot) == 0:
                    continue
                a, c = fit_platt(tot, y)
                loss = _log_loss(y, a * tot + c)
                if loss < best[0] - 1e-12:
                    best = (loss, float(scale), pts)

        _, self.scale_, chosen = best
        self.points_ = [
            chosen.get(j, np.zeros(len(self.edges_[j]) + 1, dtype=int)) for j in range(d)
        ]
        self.selected_ = [j for j in range(d) if np.any(self.points_[j] != 0)]
        tot = totals({j: self.points_[j] for j in self.selected_})
        if np.ptp(tot) > 0:
            self.slope_, c = fit_platt(tot, y)
        else:
            self.slope_, c = 0.0, _logit(float(y.mean()))
        self.intercept_ = np.array([c])
        self.term_features_ = [(j,) for j in range(d)]
        self.n_features_in_ = d
        self.classes_ = np.array([0, 1])
        return self

    def points(self, X) -> np.ndarray:
        """(n, n_features) risk points of each student on each feature."""
        X = np.asarray(X, dtype=float)
        out = np.zeros((len(X), self.n_features_in_), dtype=int)
        for j in self.selected_:
            out[:, j] = self.points_[j][self._bin(X, j)]
        return out

    def total_points(self, X) -> np.ndarray:
        return self.points(X).sum(axis=1)

    def term_scores(self, X) -> np.ndarray:
        return self.slope_ * self.points(X).astype(float)

    def decision_function(self, X) -> np.ndarray:
        return intercept(self) + self.slope_ * self.total_points(X)

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)


# ── Reading a fitted glass box ───────────────────────────────────────────────


def _fmt_edge(v: float) -> str:
    return f"{v:g}"


def scorecard_table(clf: PointsScorecard, feature_names: Sequence[str]) -> list[dict[str, Any]]:
    """One row per bin of every feature that carries points: feature, range, points."""
    rows = []
    for j in clf.selected_:
        edges = clf.edges_[j]
        for i, pts in enumerate(clf.points_[j]):
            if i == 0:
                rng = f"< {_fmt_edge(edges[0])}"
            elif i == len(edges):
                rng = f"≥ {_fmt_edge(edges[-1])}"
            else:
                rng = f"{_fmt_edge(edges[i - 1])} to < {_fmt_edge(edges[i])}"
            rows.append({"feature": feature_names[j], "range": rng, "points": int(pts)})
    return rows


def describe(model: Any, feature_names: Sequence[str]) -> dict[str, Any]:
    """
    What a glass box looks like inside, for the report and metrics.json. ``model`` is a
    ``CalibratedModel`` whose base classifier is additive; probabilities include its
    Platt scaling (calibrated log-odds = platt_a * model log-odds + platt_b).
    """
    clf = model.base_.named_steps["clf"]
    a, b = float(model.platt_a_), float(model.platt_b_)
    names = list(feature_names)
    out: dict[str, Any] = {"kind": clf.__class__.__name__}
    if isinstance(clf, PointsScorecard):
        max_total = int(sum(int(clf.points_[j].max()) for j in clf.selected_))
        totals = np.arange(max_total + 1)
        p = expit(a * (intercept(clf) + clf.slope_ * totals) + b)
        flagged = [int(t) for t, pp in zip(totals, p, strict=True) if pp < model.threshold_]
        out |= {
            "features_used": [names[j] for j in clf.selected_],
            "points": scorecard_table(clf, names),
            # risk points rise as P(mastery) falls, so one cut-off decides who is flagged
            "flag_at_points": min(flagged) if flagged else None,
            "p_mastery_by_total": [
                {"total": int(t), "p_mastery": float(pp)} for t, pp in zip(totals, p, strict=True)
            ],
        }
    elif isinstance(clf, SparseGAM):
        out |= {
            "features_used": [names[j] for j in clf.selected_],
            "penalty": clf.penalty_,
        }
    else:  # EBM
        importances = np.asarray(clf.term_importances(), dtype=float)
        out |= {
            "terms": [
                {"features": [names[j] for j in f], "importance": float(a * imp)}
                for f, imp in zip(clf.term_features_, importances, strict=True)
            ],
        }
    return out


def plot_shape_functions(model: Any, X_ref, feature_names: Sequence[str], path) -> None:
    """
    Each one-feature term of a glass box on the calibrated log-odds scale, over the range
    of ``X_ref`` (other features do not matter: the terms are additive). Pairwise terms
    are listed in the title, not drawn. ``feature_names`` name the classifier's columns,
    was-missing flags included (``xai_ed.train_model.model_feature_names``).
    """
    import matplotlib.pyplot as plt

    clf = model.base_.named_steps["clf"]
    a = float(model.platt_a_)
    # what the classifier sees: missing values filled, was-missing flags appended
    Xr = np.asarray(model.base_.named_steps["preprocess"].transform(X_ref), dtype=float)
    mains = [f[0] for f in clf.term_features_ if len(f) == 1]
    pairs = [f for f in clf.term_features_ if len(f) == 2]
    ncols = 5
    nrows = int(np.ceil(len(mains) / ncols)) or 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), sharey=True)
    flat = np.atleast_1d(axes).ravel()
    ref = np.median(Xr, axis=0)
    for ax, j in zip(flat, mains, strict=False):
        grid = np.linspace(Xr[:, j].min(), Xr[:, j].max(), 200)
        Z = np.tile(ref, (len(grid), 1))
        Z[:, j] = grid
        t = term_scores(clf, Z)[:, clf.term_features_.index((j,))]
        t = a * (t - term_scores(clf, Xr)[:, clf.term_features_.index((j,))].mean())
        ax.plot(grid, t, color="#1565c0")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_title(feature_names[j], fontsize=9)
    for ax in flat[len(mains) :]:
        ax.axis("off")
    title = f"{clf.__class__.__name__}: shape functions (calibrated log-odds of mastery)"
    if pairs:
        title += "\npairs: " + ", ".join(" × ".join(feature_names[j] for j in f) for f in pairs)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
