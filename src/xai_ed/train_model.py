"""
train_model.py — Model construction, calibration and decision thresholds.

Every trained model is a ``CalibratedModel``:

1. A base sklearn Pipeline (preprocessing + classifier) trained **without** class
   re-weighting, so its scores are not pushed away from the real base rate.
2. Platt scaling fitted on out-of-fold scores of that base model. The calibrated
   log-odds of mastery are an affine function of the base score, which keeps SHAP
   values exact after calibration (see ``xai_ed/explain.py``).
3. A decision threshold chosen on the same out-of-fold predictions so that a target
   share of truly at-risk students is flagged. Class imbalance is handled here,
   through the threshold, instead of through ``class_weight``.

Convention: the target is ``mastery`` (1 = on track). ``predict_proba[:, 1]`` is the
calibrated probability of mastery; a student is flagged at risk when it is below
``threshold_``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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

from .config import ALL_MODELS, DEFAULT_TARGET_AT_RISK_RECALL, ModelName
from .policy import Policy, policy_threshold, recall_threshold

if TYPE_CHECKING:
    from .settings import Settings

# Output space of each classifier's raw score, which is also the space that
# shap.TreeExplainer / shap.LinearExplainer explain exactly.
SCORE_SPACE = {
    "LogisticRegression": "log-odds",
    "RandomForestClassifier": "probability",
    "XGBClassifier": "log-odds",
    "LGBMClassifier": "log-odds",
    "ExplainableBoostingClassifier": "log-odds",
    "SparseGAM": "log-odds",
    "PointsScorecard": "log-odds",
}

# Classifiers whose decision_function is their log-odds of mastery
DECISION_FUNCTION_LOG_ODDS = {
    "LogisticRegression",
    "ExplainableBoostingClassifier",
    "SparseGAM",
    "PointsScorecard",
}


@dataclass
class TrainedModel:
    name: ModelName
    pipeline: CalibratedModel | Pipeline


def _import_booster(module: str, cls: str) -> Any:
    """Import XGBoost / LightGBM with a clear message when their OpenMP runtime is missing."""
    import importlib

    try:
        return getattr(importlib.import_module(module), cls)
    except Exception as exc:  # XGBoostError / OSError when libomp cannot be loaded
        hint = " On macOS run `brew install libomp`." if "libomp" in str(exc) else ""
        first = next((ln.strip() for ln in str(exc).splitlines() if ln.strip()), type(exc).__name__)
        raise RuntimeError(
            f"Cannot load {module} ({first[:160]}).{hint} "
            f'Or train without it, e.g. XAI_ED_MODELS=\'["logreg","rf"]\'.'
        ) from exc


def _import_ebm() -> Any:
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError as exc:
        raise RuntimeError(
            "The EBM needs InterpretML: `pip install interpret-core`. "
            'Or train without it, e.g. XAI_ED_MODELS=\'["logreg","gam","scorecard"]\'.'
        ) from exc
    return ExplainableBoostingClassifier


def build_model(
    model_name: ModelName,
    y_train=None,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """
    Build the (uncalibrated) base Pipeline for a model name.

    LogReg uses a StandardScaler. The tree models are invariant to feature scaling, and
    the glass boxes (EBM, sparse GAM, scorecard; see ``xai_ed.glassbox``) must see the
    features in their own units to be readable, so they get a passthrough preprocessor.
    No model uses class weights: imbalance is handled by the decision threshold of
    ``CalibratedModel``.

    ``params`` are the classifier's hyperparameters; by default they come from
    ``Settings().hyperparameters`` (see ``xai_ed/settings.py``). ``y_train`` is
    accepted for backward compatibility and ignored.
    """
    if model_name not in ALL_MODELS:
        raise ValueError(
            f"Unknown model_name: {model_name!r}. Choose from: {', '.join(ALL_MODELS)}"
        )
    if params is None:
        from .settings import Hyperparameters

        params = Hyperparameters().for_model(model_name)
    params = dict(params)

    if model_name == "logreg":
        preprocessor = ColumnTransformer(
            transformers=[("num", StandardScaler(), slice(0, None))],
            remainder="drop",
        )
        return Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", LogisticRegression(random_state=random_state, **params)),
            ]
        )

    preprocessor = ColumnTransformer(
        transformers=[("passthrough", "passthrough", slice(0, None))],
        remainder="drop",
    )
    clf: Any
    if model_name == "rf":
        clf = RandomForestClassifier(random_state=random_state, **params)
    elif model_name == "xgb":
        XGBClassifier = _import_booster("xgboost", "XGBClassifier")
        clf = XGBClassifier(eval_metric="logloss", verbosity=0, random_state=random_state, **params)
    elif model_name == "lgbm":
        LGBMClassifier = _import_booster("lightgbm", "LGBMClassifier")
        clf = LGBMClassifier(verbose=-1, random_state=random_state, **params)
    elif model_name == "ebm":
        clf = _import_ebm()(random_state=random_state, **params)
    elif model_name == "gam":
        from .glassbox import SparseGAM

        clf = SparseGAM(random_state=random_state, **params)
    else:  # scorecard: deterministic, no random state
        from .glassbox import PointsScorecard

        clf = PointsScorecard(**params)

    return Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])


# ── Scores ────────────────────────────────────────────────────────────────────


def score_space(pipeline: Pipeline) -> str:
    name = pipeline.named_steps["clf"].__class__.__name__
    return SCORE_SPACE.get(name, "probability")


def base_score(pipeline: Pipeline, X) -> np.ndarray:
    """
    The base model's raw score for class 1 (mastery), in ``score_space(pipeline)``:
    log-odds for every model except Random Forest, whose score is a probability.
    """
    clf = pipeline.named_steps["clf"]
    name = clf.__class__.__name__
    if name in DECISION_FUNCTION_LOG_ODDS:
        return np.asarray(pipeline.decision_function(X), dtype=float)
    if name in ("XGBClassifier", "LGBMClassifier"):
        Xt = np.ascontiguousarray(pipeline.named_steps["preprocess"].transform(X), dtype=float)
        if name == "XGBClassifier":
            return np.asarray(clf.predict(Xt, output_margin=True), dtype=float)
        return np.asarray(clf.predict(Xt, raw_score=True), dtype=float)
    return np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)


def predict_in_tree_order(pipeline: Pipeline) -> Pipeline:
    """
    Make a fitted Random Forest add up its trees in a fixed order, and return it.

    With ``n_jobs != 1`` the forest's ``predict_proba`` sums tree outputs in the order
    threads finish. Float addition is not associative, so students with near-equal
    scores could swap ranks from run to run, moving ROC-AUC in the fifth digit.
    Fitting stays parallel (each tree has its own seed); predicting 300 trees on one
    thread takes milliseconds. Set once after fitting rather than toggled per call,
    because the API predicts from several threads at once.
    """
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, RandomForestClassifier):
        clf.set_params(n_jobs=1)
    return pipeline


choose_threshold = recall_threshold  # the name earlier code and notebooks use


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
    threshold_       : flag at risk when calibrated P(mastery) < threshold_, chosen by
                       ``policy`` on the out-of-fold predictions (see ``xai_ed.policy``)
    score_space_     : output space of the base score ("log-odds" or "probability")
    background_      : sample of training rows, used as the SHAP / LIME background
    oof_summary_     : out-of-fold diagnostics used to pick the threshold
    oof_p_mastery_, oof_y_ : the out-of-fold predictions and labels themselves, so the
                       threshold another policy would choose can be computed later
    """

    def __init__(
        self,
        base: Pipeline,
        cv: int = 5,
        target_at_risk_recall: float = DEFAULT_TARGET_AT_RISK_RECALL,
        background_size: int = 200,
        random_state: int = 42,
        policy: Policy = "recall",
        cost_missed: float = 5.0,
        cost_outreach: float = 1.0,
        capacity: float = 0.2,
    ):
        self.base = base
        self.cv = cv
        self.target_at_risk_recall = target_at_risk_recall
        self.background_size = background_size
        self.random_state = random_state
        self.policy = policy
        self.cost_missed = cost_missed
        self.cost_outreach = cost_outreach
        self.capacity = capacity

    def policy_threshold(self, policy: Policy | None = None) -> float:
        """The threshold ``policy`` (default: this model's own) picks on the out-of-fold predictions."""
        return policy_threshold(
            policy or self.policy,
            self.oof_y_,
            self.oof_p_mastery_,
            target_at_risk_recall=self.target_at_risk_recall,
            cost_missed=self.cost_missed,
            cost_outreach=self.cost_outreach,
            capacity=self.capacity,
        )

    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y = pd.Series(np.asarray(y).astype(int), index=X.index)

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_score = np.empty(len(X), dtype=float)
        for tr, va in skf.split(X, y):
            fold_model = predict_in_tree_order(clone(self.base).fit(X.iloc[tr], y.iloc[tr]))
            oof_score[va] = base_score(fold_model, X.iloc[va])

        self.platt_a_, self.platt_b_ = fit_platt(oof_score, y.to_numpy())

        oof_p = expit(self.platt_a_ * oof_score + self.platt_b_)
        self.oof_p_mastery_ = oof_p
        self.oof_y_ = y.to_numpy()
        self.threshold_ = self.policy_threshold()

        flagged = oof_p < self.threshold_
        at_risk = y.to_numpy() == 0
        self.oof_summary_ = {
            "policy": self.policy,
            "target_at_risk_recall": float(self.target_at_risk_recall),
            "at_risk_recall": float(flagged[at_risk].mean()) if at_risk.any() else float("nan"),
            "at_risk_precision": float(at_risk[flagged].mean()) if flagged.any() else float("nan"),
            "flag_rate": float(flagged.mean()),
            "mean_p_mastery": float(oof_p.mean()),
            "mastery_rate": float(y.mean()),
        }

        self.base_ = predict_in_tree_order(clone(self.base).fit(X, y))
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
    target_at_risk_recall: float | None = None,
    settings: Settings | None = None,
) -> CalibratedModel:
    """
    A ``CalibratedModel`` configured from ``settings`` (the environment by default).
    ``target_at_risk_recall``, when given, overrides the settings' recall target.
    """
    from .settings import Settings

    cfg = settings if settings is not None else Settings()
    return CalibratedModel(
        base=build_model(
            model_name,
            params=cfg.hyperparameters.for_model(model_name),
            random_state=cfg.random_state,
        ),
        cv=cfg.calibration_folds,
        target_at_risk_recall=(
            cfg.target_at_risk_recall if target_at_risk_recall is None else target_at_risk_recall
        ),
        background_size=cfg.background_size,
        random_state=cfg.random_state,
        policy=cfg.decision_policy,
        cost_missed=cfg.cost_missed_at_risk,
        cost_outreach=cfg.cost_unneeded_outreach,
        capacity=cfg.outreach_capacity,
    )


def train(
    model_name: ModelName,
    X_train,
    y_train,
    target_at_risk_recall: float | None = None,
    settings: Settings | None = None,
) -> TrainedModel:
    model = build_calibrated_model(model_name, target_at_risk_recall, settings=settings)
    model.fit(X_train, y_train)
    return TrainedModel(name=model_name, pipeline=model)


def save_model(trained: TrainedModel, path: str) -> None:
    joblib.dump(trained, path)


def load_model(path: str) -> TrainedModel:
    obj = joblib.load(path)
    if not isinstance(obj, TrainedModel):
        raise TypeError(f"{path} does not contain a TrainedModel; retrain with `make train`.")
    return obj
