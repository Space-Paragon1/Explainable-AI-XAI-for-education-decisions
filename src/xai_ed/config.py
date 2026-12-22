"""
config.py — Constants shared by every module: columns, model names and paths.

Tunable values (seeds, hyperparameters, thresholds, tolerances) live in
``settings.py``; the defaults below are the ones it starts from.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def _find_project_root() -> Path:
    """The repository root when running from a checkout, else the working directory."""
    env = os.environ.get("XAI_ED_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = _find_project_root()


def _settings_dir(name: str) -> Path:
    # Imported lazily: settings.py imports the constants defined in this module.
    from .settings import Settings

    value: Path = getattr(Settings(), name)
    return value


@dataclass(frozen=True)
class Paths:
    """
    Project paths. Defaults come from ``Settings`` (``XAI_ED_DATA_DIR``,
    ``XAI_ED_OUTPUTS_DIR`` or a ``.env`` file), which lets tests and alternative
    runs point the pipeline, the API and the dashboard at another set of artifacts.
    """

    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: _settings_dir("data_dir"))
    outputs_dir: Path = field(default_factory=lambda: _settings_dir("outputs_dir"))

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

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / "student_data.csv"

    @property
    def weekly_path(self) -> Path:
        return self.data_dir / "student_weekly.csv"


# Stable identifier for every student. Every stored artifact (splits, SHAP,
# LIME) is keyed by this column, never by row position.
ID_COLUMN = "student_id"

FEATURE_COLUMNS = [
    "study_time_min",
    "practice_completion_rate",
    "avg_quiz_score",
    "quiz_attempts",
    "hint_usage_rate",
    "attendance_rate",
    "days_since_last_activity",
    "stress_index",
    "prereq_mastery",
    "device_reliability",
]

# Factors that describe a student's circumstances rather than their choices.
# They stay in the model and in the instructor view, but are never presented
# to a student as something they did wrong or should change.
STRUCTURAL_FEATURES = ["stress_index", "device_reliability"]

# Demographic columns included in CSV for fairness analysis — NOT used in model training
DEMOGRAPHIC_COLUMNS = [
    "gender",  # 0=female, 1=male, 2=non-binary
    "ses_index",  # Socioeconomic status 0.0–1.0 (higher = more resources)
    "first_gen",  # First-generation college student: 1=yes, 0=no
]

TARGET_COLUMN = "mastery"  # 1 = mastered / on-track, 0 = at-risk

# The features summarize weeks 1–6 of a 12-week course (the measurement window); a model
# can be built at the end of any of those weeks (see xai_ed.weekly)
WINDOW_WEEKS = 6
COURSE_WEEKS = 12

# The record behind each feature that can go missing (see xai_ed.missingness): activity
# logs and attendance are recorded automatically and never go missing
MISSING_RECORDS: dict[str, str] = {
    "stress_index": "enrolment survey",
    "device_reliability": "enrolment survey",
    "prereq_mastery": "placement check",
    "avg_quiz_score": "weekly quizzes",
}

# Synthetic data only: each student's true probability of a recorded mastery label,
# kept for evaluation (never a feature). Real datasets do not have it.
TRUE_P_COLUMN = "true_p_mastery"

ModelName = Literal["logreg", "rf", "xgb", "lgbm", "ebm", "gam", "scorecard"]
ALL_MODELS: list[ModelName] = ["logreg", "rf", "xgb", "lgbm", "ebm", "gam", "scorecard"]
MODEL_LABELS: dict[str, str] = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "ebm": "Explainable Boosting",
    "gam": "Sparse GAM",
    "scorecard": "Points Scorecard",
}

# Models a person can read in full: a weight per feature, a curve per feature (plus a few
# pairwise surfaces for the EBM), or a table of points. The rest are black boxes, read
# only through post-hoc explanations (see xai_ed.glassbox).
GLASS_BOX_MODELS: list[ModelName] = ["logreg", "ebm", "gam", "scorecard"]

# Share of truly at-risk students the decision threshold should catch.
# The threshold is chosen on out-of-fold training predictions, never on the test set.
DEFAULT_TARGET_AT_RISK_RECALL = 0.80

SPLIT_SEED = 42
TEST_SIZE = 0.20
# Students held out for the fairness report alone: no model, threshold or comparison sees them
AUDIT_SIZE = 0.20
