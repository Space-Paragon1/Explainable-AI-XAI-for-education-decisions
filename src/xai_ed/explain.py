"""
explain.py — SHAP explanations in one output space for every model.

Output space: **calibrated log-odds of mastery**. For a ``CalibratedModel`` the
calibrated log-odds are ``platt_a_ * base_score + platt_b_``, an affine function of the
base model's raw score, so exact SHAP values of the base score (TreeExplainer for the
tree models, LinearExplainer for logistic regression, the closed form of
``xai_ed.glassbox.additive_shap`` for the EBM, sparse GAM and scorecard) scaled by
``platt_a_`` are exact SHAP values of the calibrated model. For every student:

    base_value + sum(shap_values) == model.decision_function(x)

A model trained on data with missing values also sees a was-missing column for each
feature that can be missing (``xai_ed.train_model.FillMissing``). Its SHAP value is added
to its feature's, so an explanation always has one value per feature: for a student with
no placement check, ``prereq_mastery`` carries the effect of the check being absent. The
sum is unchanged, so the identity above still holds.

Explanations are stored for **every** test student, keyed by ``student_id``, in
``outputs/explanations/{model}_shap_values.parquet``. Consumers look rows up by ID
(``lookup_student_shap``) and fall back to a live computation when a row is missing or
was computed with a different model.
"""

from __future__ import annotations

import inspect
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import ID_COLUMN
from .glassbox import additive_shap, is_additive
from .train_model import base_score, column_owners, score_space

TREE_MODELS = {"RandomForestClassifier", "XGBClassifier", "LGBMClassifier"}
INTERVENTIONAL_CHUNK = 20  # students explained per call
CALIBRATED_OUTPUT_SPACE = "calibrated log-odds of mastery"
STORE_META_COLUMNS = [ID_COLUMN, "base_value", "model_output", "p_mastery", "output_space"]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _fix_xgb_base_score(clf) -> None:
    """
    Patch XGBoost 2.x + SHAP incompatibility.

    XGBoost >= 2.0 serialises base_score as '[5E-1]' (JSON array notation).
    SHAP's TreeEnsemble loader calls float('[5E-1]') which raises ValueError.
    We patch the booster config in-place to store a plain float string instead.
    """
    try:
        booster = clf.get_booster()
        config = json.loads(booster.save_config())
        bs = config["learner"]["learner_model_param"]["base_score"]
        if isinstance(bs, str) and bs.startswith("["):
            val = float(bs.strip("[]"))
            config["learner"]["learner_model_param"]["base_score"] = str(val)
            booster.load_config(json.dumps(config))
    except Exception:
        pass  # If patching fails, let SHAP raise its own error


def _extract_class1_shap(shap_output) -> np.ndarray:
    """
    Robustly extract class-1 SHAP values from any SHAP output format.

    Handles:
    - Old SHAP API: list of arrays [class0, class1], each (n_samples, n_features)
    - New SHAP API: single 3-D array (n_samples, n_features, n_classes)
    - SHAP Explanation object (shap >= 0.40)
    - 2-D array passed directly
    """
    if hasattr(shap_output, "values"):
        vals = np.array(shap_output.values)
        if vals.ndim == 3:
            return vals[:, :, 1]
        return vals

    if isinstance(shap_output, list):
        return np.array(shap_output[1])

    arr = np.array(shap_output)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _class1_rows(shap_output) -> np.ndarray:
    return np.atleast_2d(np.array(_extract_class1_shap(shap_output), dtype=float))


def _class1_expected_value(expected_value) -> float:
    ev = np.ravel(np.asarray(expected_value, dtype=float))
    return float(ev[1] if ev.size == 2 else ev[0])


@dataclass
class SplitRanks:
    """Replaces a value by its position among a tree ensemble's split points on the feature."""

    splits: list[np.ndarray]  # per feature, every split point in the ensemble, sorted
    dtype: Any  # the precision the trees read a value in (float32 for a Random Forest)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """x <= splits[i] exactly when rank(x) <= i, so every tree decides as before."""
        seen = np.asarray(X).astype(self.dtype).astype(np.float64)
        ranks = [np.searchsorted(s, seen[:, j], side="left") for j, s in enumerate(self.splits)]
        return np.column_stack(ranks).astype(np.float64)


def _interventional_explainer(clf, background: np.ndarray) -> tuple[Any, SplitRanks]:
    """
    An interventional TreeExplainer that is exact for values lying on a split point.

    SHAP's interventional algorithm stores split points in single precision. Features here
    are rounded when recorded, so students often sit exactly on a split and can take the
    wrong branch, after which the SHAP values no longer add up to the model's output. Whole
    numbers survive single precision, so the split points are replaced by their positions
    in sorted order and the students' values by theirs.
    """
    explainer = shap.TreeExplainer(
        clf,
        data=shap.maskers.Independent(background, max_samples=len(background)),
        feature_perturbation="interventional",
        model_output="raw",
    )
    trees = explainer.model
    inner = np.asarray(trees.children_left) >= 0  # the others are leaves
    features, thresholds = np.asarray(trees.features), np.asarray(trees.thresholds, dtype=float)
    ranks, splits = np.zeros(thresholds.shape), []
    for j in range(background.shape[1]):
        here = inner & (features == j)
        points = np.unique(thresholds[here])
        ranks[here] = np.searchsorted(points, thresholds[here], side="left")
        splits.append(points)
    to_splits = SplitRanks(splits, trees.input_dtype)
    explainer.data = to_splits(background)
    trees.thresholds = ranks
    return explainer, to_splits


@dataclass
class ShapResult:
    values: np.ndarray  # (n_samples, n_features)
    base_value: float
    output_space: str
    feature_names: list[str]


class ShapExplainer:
    """
    Build once per model, then call ``explain`` for any number of students.

    Works with a ``CalibratedModel`` (output: calibrated log-odds of mastery) and,
    for tests and legacy code, with a plain fitted Pipeline (output: the base
    model's own raw score space, uncalibrated).

    What "a feature is unknown" means differs by model. For the glass boxes and logistic
    regression its value is drawn from the background students, whatever the student's
    other values are (*interventional*). For the tree ensembles, TreeExplainer follows the
    paths the training students took (*path-dependent*), which lets correlated features
    share credit. ``interventional_trees=True`` gives the tree models the first definition
    too: slower, and comparable with the glass boxes and with ``simulator.true_effects``.
    """

    def __init__(
        self,
        model,
        background: pd.DataFrame | None = None,
        interventional_trees: bool = False,
    ):
        if hasattr(model, "base_") and hasattr(model, "platt_a_"):
            self.base = model.base_
            self.a, self.b = float(model.platt_a_), float(model.platt_b_)
            self.output_space = CALIBRATED_OUTPUT_SPACE
            if background is None:
                background = model.background_
        else:
            self.base = model
            self.a, self.b = 1.0, 0.0
            self.output_space = f"{score_space(model)} of mastery (uncalibrated)"

        self.preprocess = self.base.named_steps["preprocess"]
        self.n_features = int(self.preprocess.n_features_in_)
        # the feature each of the classifier's columns belongs to (was-missing flags last)
        self.owners = column_owners(self.base, self.n_features)
        clf = self.base.named_steps["clf"]
        name = clf.__class__.__name__
        self.clf = clf
        self.background_t: np.ndarray | None = None
        self.to_splits: SplitRanks | None = None
        self.explainer: Any = None

        if is_additive(clf):
            if background is None:
                raise ValueError("Additive SHAP needs background data for a plain pipeline.")
            # Interventional SHAP of the glass box's log-odds, exact in closed form
            self.background_t = np.ascontiguousarray(
                self.preprocess.transform(background), dtype=np.float64
            )
            self.method = "AdditiveExplainer"
        elif name in TREE_MODELS:
            if name == "XGBClassifier":
                _fix_xgb_base_score(clf)
            if interventional_trees:
                if background is None:
                    raise ValueError("Interventional SHAP needs background data.")
                bg = np.ascontiguousarray(self.preprocess.transform(background), dtype=np.float64)
                self.explainer, self.to_splits = _interventional_explainer(clf, bg)
                self.method = "TreeExplainer (interventional)"
            else:
                # Path-dependent TreeExplainer: exact, fast, explains the raw score.
                self.explainer = shap.TreeExplainer(clf)
                self.method = "TreeExplainer"
        elif name == "LogisticRegression":
            if background is None:
                raise ValueError("LinearExplainer needs background data for a plain pipeline.")
            bg = np.ascontiguousarray(self.preprocess.transform(background), dtype=np.float64)
            # Interventional (independent-feature) SHAP of the linear log-odds.
            masker = shap.maskers.Independent(bg, max_samples=len(bg))
            self.explainer = shap.LinearExplainer(clf, masker)
            self.method = "LinearExplainer"
        else:
            raise ValueError(f"No exact SHAP explainer configured for {name}.")

    def model_output(self, X) -> np.ndarray:
        """The quantity the SHAP values add up to (calibrated log-odds for CalibratedModel)."""
        return self.a * base_score(self.base, X) + self.b

    def _per_feature(self, phi: np.ndarray) -> np.ndarray:
        """Add each was-missing column's SHAP value to its feature's."""
        if phi.shape[1] == self.n_features:
            return phi
        out = phi[:, : self.n_features].copy()
        for col in range(self.n_features, phi.shape[1]):
            out[:, self.owners[col]] += phi[:, col]
        return out

    def explain(self, X) -> ShapResult:
        feature_names = list(X.columns) if hasattr(X, "columns") else None
        Xt = np.ascontiguousarray(self.preprocess.transform(X), dtype=np.float64)
        if self.background_t is not None:
            phi, ev = additive_shap(self.clf, Xt, self.background_t)
            phi = self._per_feature(phi)
            return ShapResult(
                values=self.a * phi,
                base_value=self.a * ev + self.b,
                output_space=self.output_space,
                feature_names=feature_names or [f"f{j}" for j in range(phi.shape[1])],
            )
        if self.to_splits is not None:
            Xt = self.to_splits(Xt)
        with warnings.catch_warnings():
            # SHAP notes that LightGBM's binary output became a list; _extract_class1_shap handles both.
            warnings.filterwarnings(
                "ignore", message="LightGBM binary classifier with TreeExplainer"
            )
            if self.to_splits is None:
                raw = self.explainer.shap_values(Xt)
                sv = np.array(_extract_class1_shap(raw), dtype=float)
            else:  # in parts, because SHAP prints a progress bar after ten seconds
                parts = np.array_split(Xt, int(np.ceil(len(Xt) / INTERVENTIONAL_CHUNK)) or 1)
                sv = np.vstack([_class1_rows(self.explainer.shap_values(x)) for x in parts])
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)
        sv = self._per_feature(sv)
        ev = _class1_expected_value(self.explainer.expected_value)
        return ShapResult(
            values=self.a * sv,
            base_value=self.a * ev + self.b,
            output_space=self.output_space,
            feature_names=feature_names or [f"f{j}" for j in range(sv.shape[1])],
        )


def compute_shap_values(model, X, background: pd.DataFrame | None = None) -> ShapResult:
    """One-shot helper: SHAP values for the rows of X."""
    return ShapExplainer(model, background=background).explain(X)


# ── Stored explanations (keyed by student_id) ────────────────────────────────


def shap_store_path(explanations_dir: str | Path, model_name: str) -> Path:
    return Path(explanations_dir) / f"{model_name}_shap_values.parquet"


def build_shap_store(
    model, X: pd.DataFrame, feature_names: list[str], explainer: ShapExplainer | None = None
) -> pd.DataFrame:
    """Full SHAP vectors for every row of X (indexed by student_id)."""
    explainer = explainer or ShapExplainer(model)
    res = explainer.explain(X[feature_names])
    store = pd.DataFrame(res.values, columns=feature_names)
    store.insert(0, ID_COLUMN, [str(i) for i in X.index])
    store["base_value"] = res.base_value
    store["model_output"] = explainer.model_output(X[feature_names])
    store["p_mastery"] = model.predict_proba(X[feature_names])[:, 1]
    store["output_space"] = res.output_space
    return store


def load_shap_store(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    store = pd.read_parquet(path)
    store[ID_COLUMN] = store[ID_COLUMN].astype(str)
    return store.set_index(ID_COLUMN)


def lookup_student_shap(
    store: pd.DataFrame | None,
    explainer: ShapExplainer,
    student_id: str,
    x_row: pd.DataFrame,
    feature_names: list[str],
    tol: float = 1e-6,
) -> tuple[np.ndarray, float, str]:
    """
    SHAP vector for one student, looked up by ID.

    Returns (values, base_value, source) where source is "stored" or "live". A stored
    row is used only if it was produced by the same model (its stored model output
    matches the live one); otherwise the explanation is recomputed.
    """
    x_row = x_row[feature_names]
    sid = str(student_id)
    if store is not None and sid in store.index:
        live_output = float(explainer.model_output(x_row)[0])
        if abs(store.loc[sid, ["model_output"]].to_numpy(dtype=float)[0] - live_output) <= tol:
            return (
                store.loc[sid, feature_names].to_numpy(dtype=float),
                float(store.loc[sid, ["base_value"]].to_numpy(dtype=float)[0]),
                "stored",
            )
    res = explainer.explain(x_row)
    return res.values[0], res.base_value, "live"


def explain_with_shap(
    trained_pipeline,
    X_explain: pd.DataFrame,
    feature_names: list[str],
    out_dir: str | Path,
    model_name: str,
) -> dict:
    """
    Produces:
    - Full SHAP vectors for every row of X_explain, keyed by student_id (Parquet)
    - SHAP beeswarm summary plot (global, PNG)
    """
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    explainer = ShapExplainer(trained_pipeline)
    store = build_shap_store(trained_pipeline, X_explain, feature_names, explainer)
    store_path = shap_store_path(out_dir, model_name)
    store.to_parquet(store_path, index=False)

    summary_path = out_dir / f"{model_name}_shap_summary.png"
    plt.figure()
    # Deterministic beeswarm jitter on SHAP versions that accept an explicit generator
    rng_kw = (
        {"rng": np.random.default_rng(0)}
        if "rng" in inspect.signature(shap.summary_plot).parameters
        else {}
    )
    shap.summary_plot(
        store[feature_names].to_numpy(),
        X_explain[feature_names].to_numpy(dtype=float),
        feature_names=np.array(feature_names),
        show=False,
        **rng_kw,
    )
    plt.xlabel(f"SHAP value (impact on {explainer.output_space})")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200)
    plt.close()

    return {
        "summary_plot": str(summary_path),
        "shap_values_parquet": str(store_path),
        "n_explained": len(store),
        "explainer": explainer.method,
        "output_space": explainer.output_space,
    }
