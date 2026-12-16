"""
train_model.py — Model construction, calibration and decision thresholds.

Every trained model is a ``CalibratedModel``:

1. A base sklearn Pipeline (preprocessing + classifier) trained **without** class
   re-weighting, so its scores are not pushed away from the real base rate.
2. Platt scaling fitted on out-of-fold scores of that base model. The calibrated
   log-odds of mastery are an affine function of the base score, which keeps SHAP
   values exact after calibration (see ``src/explain.py``).
3. A decision threshold chosen on the same out-of-fold predictions so that a target
   share of truly at-risk students is flagged. Class imbalance is handled here,
   through the threshold, instead of through ``class_weight``.

Convention: the target is ``mastery`` (1 = on track). ``predict_proba[:, 1]`` is the
calibrated probability of mastery; a student is flagged at risk when it is below
``threshold_``.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_TARGET_AT_RISK_RECALL, ModelName

# Output space of each classifier's raw score, which is also the space that
# shap.TreeExplainer / shap.LinearExplainer explain exactly.
SCORE_SPACE = {
    "LogisticRegression": "log-odds",
    "RandomForestClassifier": "probability",
    "XGBClassifier": "log-odds",
    "LGBMClassifier": "log-odds",
}


@dataclass
class TrainedModel:
    name: ModelName
    pipeline: "CalibratedModel | Pipeline"


def build_model(model_name: ModelName, y_train=None) -> Pipeline:
    """
    Build the (uncalibrated) base Pipeline for a model name.

    LogReg uses a StandardScaler; the tree models use a passthrough preprocessor
    because they are invariant to feature scaling. No model uses class weights:
    imbalance is handled by the decision threshold of ``CalibratedModel``.

    ``y_train`` is accepted for backward compatibility and ignored.
    """
    if model_name == "logreg":
        preprocessor = ColumnTransformer(
            transformers=[("num", StandardScaler(), slice(0, None))],
            remainder="drop",
        )
        clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)

    elif model_name == "rf":
        preprocessor = ColumnTransformer(
            transformers=[("passthrough", "passthrough", slice(0, None))],
            remainder="drop",
        )
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "xgb":
        from xgboost import XGBClassifier

        preprocessor = ColumnTransformer(
            transformers=[("passthrough", "passthrough", slice(0, None))],
            remainder="drop",
        )
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

    elif model_name == "lgbm":
        from lightgbm import LGBMClassifier

        preprocessor = ColumnTransformer(
            transformers=[("passthrough", "passthrough", slice(0, None))],
            remainder="drop",
        )
        clf = LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    else:
        raise ValueError(f"Unknown model_name: {model_name!r}. Choose from: logreg, rf, xgb, lgbm")

    return Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])


# ── Scores ────────────────────────────────────────────────────────────────────

def score_space(pipeline: Pipeline) -> str:
    name = pipeline.named_steps["clf"].__class__.__name__
    return SCORE_SPACE.get(name, "probability")


def base_score(pipeline: Pipeline, X) -> np.ndarray:
    """
    The base model's raw score for class 1 (mastery), in ``score_space(pipeline)``:
    log-odds for LogReg / XGBoost / LightGBM, probability for Random Forest.
    """
    clf = pipeline.named_steps["clf"]
    name = clf.__class__.__name__
    if name == "LogisticRegression":
        return np.asarray(pipeline.decision_function(X), dtype=float)
    if name in ("XGBClassifier", "LGBMClassifier"):
        Xt = np.ascontiguousarray(pipeline.named_steps["preprocess"].transform(X), dtype=float)
        if name == "XGBClassifier":
            return np.asarray(clf.predict(Xt, output_margin=True), dtype=float)
        return np.asarray(clf.predict(Xt, raw_score=True), dtype=float)
    return np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)


def choose_threshold(y_true, p_mastery, target_at_risk_recall: float) -> float:
    """
    Smallest threshold t such that flagging ``p_mastery < t`` catches at least
    ``target_at_risk_recall`` of the truly at-risk students (y == 0).
    """
    y_true = np.asarray(y_true)
    p_mastery = np.asarray(p_mastery, dtype=float)
    at_risk_scores = np.sort(p_mastery[y_true == 0])
    if len(at_risk_scores) == 0:
        return 0.5
    k = int(np.ceil(target_at_risk_recall * len(at_risk_scores)))
    k = min(max(k, 1), len(at_risk_scores))
    return float(np.nextafter(at_risk_scores[k - 1], 1.0))


def fit_platt(scores, y) -> tuple[float, float]:
    """
    Platt scaling: unpenalised 1-D logistic regression of y on the score.

    Returns (a, b) with calibrated log-odds = a * score + b. Fitted directly with
    SciPy so the result does not depend on scikit-learn's LogisticRegression API,
    whose regularisation arguments changed in 1.10.
    """
    s = np.asarray(scores, dtype=float)
    t = np.asarray(y, dtype=float)

    def loss_and_grad(w):
        z = w[0] * s + w[1]
        # log(1 + e^z) - t*z, written to stay finite for large |z|
        loss = np.sum(np.logaddexp(0.0, z) - t * z)
        r = expit(z) - t
        return loss, np.array([np.dot(r, s), r.sum()])

    res = minimize(loss_and_grad, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


# ── Calibrated model ──────────────────────────────────────────────────────────

class CalibratedModel(ClassifierMixin, BaseEstimator):
    """
    Base pipeline + Platt scaling on out-of-fold scores + an at-risk decision threshold.

    Fitted attributes
    -----------------
    base_            : base Pipeline refitted on all training data
    platt_a_, platt_b_ : calibrated log-odds of mastery = platt_a_ * base_score + platt_b_
    threshold_       : flag at risk when calibrated P(mastery) < threshold_
    score_space_     : output space of the base score ("log-odds" or "probability")
    background_      : sample of training rows, used as the SHAP / LIME background
    oof_summary_     : out-of-fold diagnostics used to pick the threshold
    """

    def __init__(
        self,
        base: Pipeline,
        cv: int = 5,
        target_at_risk_recall: float = DEFAULT_TARGET_AT_RISK_RECALL,
        background_size: int = 200,
        random_state: int = 42,
    ):
        self.base = base
        self.cv = cv
        self.target_at_risk_recall = target_at_risk_recall
        self.background_size = background_size
        self.random_state = random_state

    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y = pd.Series(np.asarray(y).astype(int), index=X.index)

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_score = np.empty(len(X), dtype=float)
        for tr, va in skf.split(X, y):
            fold_model = clone(self.base).fit(X.iloc[tr], y.iloc[tr])
            oof_score[va] = base_score(fold_model, X.iloc[va])

        self.platt_a_, self.platt_b_ = fit_platt(oof_score, y.to_numpy())

        oof_p = expit(self.platt_a_ * oof_score + self.platt_b_)
        self.threshold_ = choose_threshold(y.to_numpy(), oof_p, self.target_at_risk_recall)

        flagged = oof_p < self.threshold_
        at_risk = y.to_numpy() == 0
        self.oof_summary_ = {
            "target_at_risk_recall": float(self.target_at_risk_recall),
            "at_risk_recall": float(flagged[at_risk].mean()) if at_risk.any() else float("nan"),
            "at_risk_precision": float(at_risk[flagged].mean()) if flagged.any() else float("nan"),
            "flag_rate": float(flagged.mean()),
            "mean_p_mastery": float(oof_p.mean()),
            "mastery_rate": float(y.mean()),
        }

        self.base_ = clone(self.base).fit(X, y)
        self.score_space_ = score_space(self.base_)
        self.background_ = X.sample(
            n=min(self.background_size, len(X)), random_state=self.random_state
        ).copy()
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    @property
    def named_steps(self):
        """The base pipeline's steps (kept so older notebooks keep working)."""
        return self.base_.named_steps

    def decision_function(self, X) -> np.ndarray:
        """Calibrated log-odds of mastery."""
        return self.platt_a_ * base_score(self.base_, X) + self.platt_b_

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        """1 = on track, 0 = flagged at risk (calibrated P(mastery) < threshold_)."""
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


def build_calibrated_model(
    model_name: ModelName,
    target_at_risk_recall: float = DEFAULT_TARGET_AT_RISK_RECALL,
) -> CalibratedModel:
    return CalibratedModel(
        base=build_model(model_name), target_at_risk_recall=target_at_risk_recall
    )


def train(
    model_name: ModelName,
    X_train,
    y_train,
    target_at_risk_recall: float = DEFAULT_TARGET_AT_RISK_RECALL,
) -> TrainedModel:
    model = build_calibrated_model(model_name, target_at_risk_recall)
    model.fit(X_train, y_train)
    return TrainedModel(name=model_name, pipeline=model)


def save_model(trained: TrainedModel, path: str) -> None:
    joblib.dump(trained, path)


def load_model(path: str) -> TrainedModel:
    obj = joblib.load(path)
    if not isinstance(obj, TrainedModel):
        raise TypeError(f"{path} does not contain a TrainedModel; re-run scripts/run_all.py.")
    return obj
