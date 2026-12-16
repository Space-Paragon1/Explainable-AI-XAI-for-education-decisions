import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).resolve() if value else default


@dataclass(frozen=True)
class Paths:
    """
    Project paths. ``XAI_ED_DATA_DIR`` and ``XAI_ED_OUTPUTS_DIR`` override the
    defaults, which lets tests and alternative runs point the API and the
    dashboard at a different set of artifacts.
    """
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(
        default_factory=lambda: _env_path("XAI_ED_DATA_DIR", PROJECT_ROOT / "data")
    )
    outputs_dir: Path = field(
        default_factory=lambda: _env_path("XAI_ED_OUTPUTS_DIR", PROJECT_ROOT / "outputs")
    )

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
    "gender",       # 0=female, 1=male, 2=non-binary
    "ses_index",    # Socioeconomic status 0.0–1.0 (higher = more resources)
    "first_gen",    # First-generation college student: 1=yes, 0=no
]

TARGET_COLUMN = "mastery"  # 1 = mastered / on-track, 0 = at-risk

ModelName = Literal["logreg", "rf", "xgb", "lgbm"]
ALL_MODELS: list[str] = ["logreg", "rf", "xgb", "lgbm"]

# Share of truly at-risk students the decision threshold should catch.
# The threshold is chosen on out-of-fold training predictions, never on the test set.
DEFAULT_TARGET_AT_RISK_RECALL = 0.80

SPLIT_SEED = 42
TEST_SIZE = 0.20
