"""
settings.py — One typed configuration for XAI-ED.

Every value can be overridden with an environment variable prefixed ``XAI_ED_``
(nested fields use ``__``), or in a ``.env`` file in the working directory:

    XAI_ED_OUTPUTS_DIR=/tmp/run1
    XAI_ED_TARGET_AT_RISK_RECALL=0.85
    XAI_ED_MODELS='["logreg","rf"]'
    XAI_ED_FAIRNESS__DISPARATE_IMPACT_MIN=0.75
    XAI_ED_HYPERPARAMETERS__RF__N_ESTIMATORS=500

``Settings()`` reads the environment each time it is built, so tests and
alternative runs can change it per process.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .config import (
    ALL_MODELS,
    AUDIT_SIZE,
    DEFAULT_TARGET_AT_RISK_RECALL,
    PROJECT_ROOT,
    SPLIT_SEED,
    TEST_SIZE,
    WINDOW_WEEKS,
    ModelName,
)
from .data_gen import DatasetScenario
from .missingness import MissingData
from .policy import Policy


class FairnessTolerances(BaseModel):
    """Thresholds behind the pass/fail flags of the fairness report."""

    disparate_impact_min: float = Field(0.80, ge=0, le=1, description="80% rule")
    equal_opportunity_max_gap: float = Field(0.10, ge=0, le=1)
    demographic_parity_max_gap: float = Field(0.10, ge=0, le=1)


class LogRegParams(BaseModel):
    C: float = Field(1.0, gt=0, description="inverse L2 penalty")
    max_iter: int = 2000
    solver: str = "lbfgs"


class RandomForestParams(BaseModel):
    n_estimators: int = 300
    max_depth: int | None = None
    min_samples_split: int = 4
    min_samples_leaf: int = 2
    max_features: float | Literal["sqrt", "log2"] = "sqrt"
    n_jobs: int = -1


class BoostingParams(BaseModel):
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    n_jobs: int = -1


class XGBParams(BoostingParams):
    min_child_weight: float = Field(1.0, ge=0)
    reg_lambda: float = Field(1.0, ge=0, description="L2 penalty on leaf values")


class LGBMParams(BoostingParams):
    num_leaves: int = Field(31, ge=2)
    min_child_samples: int = Field(20, ge=1)
    reg_lambda: float = Field(0.0, ge=0, description="L2 penalty on leaf values")
    # LightGBM ignores ``subsample`` unless it is told how often to resample; 0 = never
    subsample_freq: int = Field(0, ge=0)


class EBMParams(BaseModel):
    """Explainable Boosting Machine (InterpretML); other arguments keep its defaults."""

    outer_bags: int = Field(8, ge=1)
    interactions: int = Field(3, ge=0, description="pairwise terms; 0 for a pure GAM")
    learning_rate: float = Field(0.015, gt=0)
    max_leaves: int = Field(2, ge=2)
    min_samples_leaf: int = Field(4, ge=1)
    n_jobs: int = -1


class GAMParams(BaseModel):
    n_knots: int = Field(6, ge=2)
    degree: int = Field(3, ge=1)
    smoothing: float = Field(0.01, ge=0, description="second-difference penalty")
    n_penalties: int = Field(20, ge=2, description="group-lasso penalties tried by CV")
    cv: int = Field(5, ge=2)
    one_se_rule: bool = True


class ScorecardParams(BaseModel):
    n_bins: int = Field(4, ge=2)
    max_features: int = Field(6, ge=1)
    max_points: int = Field(5, ge=1)


class Hyperparameters(BaseModel):
    logreg: LogRegParams = LogRegParams()
    rf: RandomForestParams = RandomForestParams()
    xgb: XGBParams = XGBParams()
    lgbm: LGBMParams = LGBMParams()
    ebm: EBMParams = EBMParams()
    gam: GAMParams = GAMParams()
    scorecard: ScorecardParams = ScorecardParams()

    def for_model(self, name: str) -> dict[str, Any]:
        params: BaseModel = getattr(self, name)
        return params.model_dump()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="XAI_ED_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    # Data and split
    n_students: int = Field(3000, ge=50)
    data_seed: int = 42
    # Simulator 2.0 scenario (baseline, new_cohort, device_loan) or the first,
    # linear simulator (legacy); see xai_ed.simulator
    scenario: DatasetScenario = "baseline"
    # Prediction time: the features as recorded by the end of this week of the 6-week
    # measurement window (see xai_ed.weekly). 6, the whole window, is the simulator's own.
    prediction_week: int = Field(WINDOW_WEEKS, ge=1, le=WINDOW_WEEKS)
    # Records an institution would hold: complete (none) or with the enrolment survey,
    # placement check and weekly quizzes missing not at random (mnar; see
    # xai_ed.missingness)
    missing_data: MissingData = "none"
    split_seed: int = SPLIT_SEED
    test_size: float = Field(TEST_SIZE, gt=0, lt=1)
    # Students only the fairness report sees (0: report fairness on the test set)
    audit_size: float = Field(AUDIT_SIZE, ge=0, lt=1)

    # Models and the decision rule
    models: list[ModelName] = Field(default_factory=lambda: list(ALL_MODELS))
    random_state: int = 42
    calibration_folds: int = Field(5, ge=2)
    background_size: int = Field(200, ge=10)
    hyperparameters: Hyperparameters = Hyperparameters()

    # The operating point: how each threshold is chosen, on training data only
    # (see xai_ed.policy). Only the active policy's parameters change the models;
    # the others are still reported for comparison.
    decision_policy: Policy = "recall"
    target_at_risk_recall: float = Field(DEFAULT_TARGET_AT_RISK_RECALL, gt=0, le=1)
    cost_missed_at_risk: float = Field(5.0, gt=0)  # relative to one unneeded outreach
    cost_unneeded_outreach: float = Field(1.0, gt=0)
    outreach_capacity: float = Field(0.2, gt=0, le=1)  # share of students advisors can reach

    # Conformal prediction sets (see xai_ed.conformal): at level 1 - alpha for each outcome,
    # a student whose set holds both outcomes is referred to a human
    conformal_alpha: float = Field(0.10, gt=0, lt=1)
    conformal_alphas_report: list[float] = Field(
        default_factory=lambda: [0.05, 0.1, 0.15, 0.2, 0.3]
    )

    # Evaluation and explanations
    bootstrap_samples: int = Field(2000, ge=100)
    ci_level: float = Field(0.95, gt=0.5, lt=1)
    capacity_report: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.2])
    matched_flag_rate: float | None = Field(None, gt=0, lt=1)  # None: training at-risk rate
    cv_folds: int = Field(5, ge=2)
    cv_repeats: int = Field(3, ge=1)
    run_cv: bool = True
    run_lime: bool = True
    lime_n: int = Field(100, ge=0)
    lime_num_samples: int = Field(1000, ge=50)
    fairness: FairnessTolerances = FairnessTolerances()
    # "How early can we predict?": the models refitted on the features of every week
    # (None: every trained model)
    run_timeline: bool = True
    timeline_models: list[ModelName] | None = None
    # "What do missing records cost?": the models with no missing values, filled gaps with
    # was-missing flags, filled gaps only, and trained on complete records only, compared
    # on the same students (None: every trained model)
    run_missing: bool = True
    missing_models: list[ModelName] | None = None

    # "Is tuning worth it?": nested cross-validation on the training students. Each outer
    # fold tunes every model on its own training part (tuning_trials Optuna trials, scored
    # by an inner CV) and is scored next to the hand-set hyperparameters (None: every
    # trained model). See xai_ed.tuning.
    run_nested: bool = True
    nested_models: list[ModelName] | None = None
    nested_folds: int = Field(5, ge=2)
    nested_repeats: int = Field(2, ge=1)
    inner_folds: int = Field(3, ge=2)
    tuning_trials: int = Field(20, ge=1)

    # Benchmarks on public datasets (see xai_ed.datasets and xai_ed.benchmark). Each is read
    # from data_dir/external/<name>, where ``xai-ed fetch`` puts it, and listed as not
    # downloaded when it is not there. None: every dataset, every model of ``models``.
    run_benchmarks: bool = True
    benchmark_datasets: list[str] | None = None
    benchmark_models: list[ModelName] | None = None
    # Repeats of the cross-validation, for datasets too small for one test set
    benchmark_repeats: int = Field(5, ge=1)
    # Are the explanations right? (see xai_ed.quality) Scored against the simulator's true
    # effects on the test students, with the quality_top_k most important features as the
    # reasons given, then repeated on quality_cohorts freshly simulated courses (0: skip),
    # because a different class would have trained different models. None: every model.
    run_quality: bool = True
    quality_top_k: int = Field(3, ge=1, le=10)
    quality_cohorts: int = Field(10, ge=0)
    quality_models: list[ModelName] | None = None

    # Do explanations hold up where the truth is not known? (see xai_ed.explanation_checks)
    # On the main dataset and on every benchmark dataset, for checks_students test students:
    # do the reasons drive the prediction, and do they stay the same when the model is fitted
    # again on checks_refits random halves of the training students? checks_removal_students
    # of them for the slower first question. It also uses quality_top_k, and the fresh courses
    # of quality_cohorts to measure what the checks are worth. None: every model.
    run_checks: bool = True
    checks_students: int = Field(200, ge=20)
    checks_removal_students: int = Field(100, ge=10)
    checks_refits: int = Field(8, ge=2)
    checks_models: list[ModelName] | None = None

    # How sure is each student's explanation? (see xai_ed.confidence) Every trained model is
    # fitted again on confidence_refits random halves of the training students; the spread of
    # a SHAP value over them gives its range. confidence_courses simulated courses test
    # whether the ranges hold what they promise (0: skip the test).
    run_confidence: bool = True
    confidence_refits: int = Field(20, ge=2)
    confidence_courses: int = Field(5, ge=0)

    # More ways to explain, each one tested (see xai_ed.methods): rules for the first
    # methods_students test students, SHAP values that account for related features for the
    # first methods_related, a small tree that imitates each model, and effect curves.
    run_methods: bool = True
    methods_students: int = Field(200, ge=1)
    methods_related: int = Field(30, ge=1)

    # Who is missed and who is flagged without need, and what would help? (see
    # xai_ed.equity_audit) Every model is audited; the mitigations are tried on equity_models,
    # trained on equity_courses simulated courses and judged on equity_fresh new students. The
    # missing-data stage judges the same models that way on records with gaps.
    run_equity: bool = True
    equity_models: list[ModelName] = ["logreg", "xgb"]
    equity_courses: int = Field(5, ge=0)
    equity_fresh: int = Field(20_000, ge=500)

    # Advice that asks for the least effort and holds up (see xai_ed.recourse_audit): it must
    # work for the model and most of advice_refits refits on half the students. Compared with
    # other ways to find advice, and between groups, on advice_courses simulated courses of
    # advice_students test students each (0: skip the comparison). None: every model.
    run_advice: bool = True
    advice_refits: int = Field(10, ge=1)
    advice_courses: int = Field(5, ge=0)
    advice_students: int = Field(1000, ge=50)
    advice_models: list[ModelName] | None = None

    # What models give away about their students, and what a guarantee costs (see
    # xai_ed.privacy): draws of the noise per level, and how many students must look alike in
    # an export.
    run_privacy: bool = True
    privacy_draws: int = Field(200, ge=10)
    export_k: int = Field(10, ge=2)

    # Use by people (see xai_ed.access, oversight, narrative and caseload). Without a key file
    # everything is open: fine on your own computer, never on a server.
    api_keys_file: Path | None = None
    rate_limit_per_minute: int = Field(120, ge=0)
    narrative_writer: str | None = None  # "module:function"; None: the built-in sentences
    # Or a language model behind any server that speaks the common chat format (see
    # xai_ed.writer): its address up to /v1, a model it has, and a file with the key if it wants
    # one. writer_options go into each request as they are, such as {"temperature": 0.3}.
    writer_url: str | None = None
    writer_model: str | None = None
    writer_key_file: Path | None = None
    writer_timeout: float = Field(30, gt=0, le=600)  # seconds, for the whole answer
    writer_options: dict[str, Any] = Field(default_factory=dict)
    advisor_capacity: int | None = Field(None, ge=1)  # students an advisor can see today
    live_model: ModelName = "ebm"  # the model whose results students see
    # The folder of a study (see xai_ed.study). While it is set, anybody can open the study's own
    # pages, and everything else needs a key even without a key file.
    study_dir: Path | None = None
    # How Canvas or Moodle may open this software (see xai_ed.lti). Needs a key otherwise, too.
    lti_file: Path | None = None

    # A public demonstration with simulated students: open to everybody, and nothing is saved
    demo: bool = False

    # Your own datasets, as "module:NAME" of a DatasetAdapter (see docs/datasets.md)
    dataset_adapters: list[str] = Field(default_factory=list)

    # Processes for cross-validation, tuning and benchmarks (-1: every core). Models are fitted
    # on one thread each there, so this changes how long a run takes, never its results.
    workers: int = -1

    # Logging
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    @field_validator("data_dir", "outputs_dir")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("capacity_report")
    @classmethod
    def _fractions(cls, value: list[float]) -> list[float]:
        if not value or any(not 0 < f <= 1 for f in value):
            raise ValueError("capacity_report needs fractions in (0, 1], e.g. [0.05, 0.1, 0.2]")
        return sorted(set(value))

    @field_validator("conformal_alphas_report")
    @classmethod
    def _alphas(cls, value: list[float]) -> list[float]:
        if not value or any(not 0 < a < 1 for a in value):
            raise ValueError("conformal_alphas_report needs values in (0, 1), e.g. [0.1, 0.2]")
        return sorted(set(value))

    @field_validator("workers")
    @classmethod
    def _workers(cls, value: int) -> int:
        if value == 0:
            raise ValueError("workers must be a number of processes, or -1 for every core")
        return value

    @model_validator(mode="after")
    def _one_writer(self) -> Settings:
        if self.writer_url and self.narrative_writer:
            raise ValueError("set writer_url or narrative_writer, not both")
        if bool(self.writer_url) != bool(self.writer_model):
            raise ValueError("a language model needs both writer_url and writer_model")
        return self

    @model_validator(mode="after")
    def _a_demo_is_only_that(self) -> Settings:
        for name in ("api_keys_file", "lti_file", "study_dir", "writer_url", "narrative_writer"):
            if self.demo and getattr(self, name) is not None:
                raise ValueError(f"a demo is open to everybody: unset {name}")
        return self

    @model_validator(mode="after")
    def _leaves_students_to_train_on(self) -> Settings:
        if self.test_size + self.audit_size > 0.8:
            raise ValueError(
                "test_size + audit_size must leave at least 20% of the students for training"
            )
        return self

    @model_validator(mode="after")
    def _weeks_need_the_weekly_simulator(self) -> Settings:
        if self.scenario == "legacy" and self.prediction_week != WINDOW_WEEKS:
            raise ValueError(
                "the legacy simulator has no weekly records: prediction_week must be "
                f"{WINDOW_WEEKS} with scenario 'legacy'"
            )
        if self.scenario == "legacy" and self.missing_data != "none":
            raise ValueError(
                "the legacy simulator has no weekly records: missing_data must be 'none' "
                "with scenario 'legacy'"
            )
        return self

    # Derived paths
    @property
    def dataset_path(self) -> Path:
        return self.data_dir / "student_data.csv"

    @property
    def weekly_path(self) -> Path:
        return self.data_dir / "student_weekly.csv"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.outputs_dir / "metrics"

    @property
    def explanations_dir(self) -> Path:
        return self.outputs_dir / "explanations"

    @property
    def splits_path(self) -> Path:
        return self.outputs_dir / "splits.json"


def get_settings(**overrides: Any) -> Settings:
    """Settings from the environment, with keyword overrides on top."""
    return Settings(**overrides)
