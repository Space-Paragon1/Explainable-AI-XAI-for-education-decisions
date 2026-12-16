"""
conftest.py — Shared pytest fixtures for XAI-ED test suite.
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURE_COLUMNS, TARGET_COLUMN, Paths
from src.data_gen import generate_student_dataset


def _importable(module: str) -> bool:
    """True if the module imports. XGBoost/LightGBM can fail with a non-ImportError
    (e.g. XGBoostError or OSError) when the OpenMP runtime is missing."""
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


# Models whose libraries load on this machine. logreg and rf only need scikit-learn.
AVAILABLE_MODELS = ["logreg", "rf"] + [
    name for name, module in (("xgb", "xgboost"), ("lgbm", "lightgbm")) if _importable(module)
]

# Models trained by the shared pipeline_run fixture (kept small for speed)
PIPELINE_MODELS = ["logreg", "rf"]


@pytest.fixture(scope="session")
def synthetic_df():
    """Small synthetic dataset (200 rows) for fast tests."""
    return generate_student_dataset(n=200, seed=0)


@pytest.fixture(scope="session")
def X_y(synthetic_df):
    X = synthetic_df[FEATURE_COLUMNS].copy()
    y = synthetic_df[TARGET_COLUMN].astype(int).copy()
    return X, y


@pytest.fixture(scope="session")
def demo_df(synthetic_df):
    return synthetic_df[["gender", "ses_index", "first_gen"]].copy()


@pytest.fixture(scope="session")
def trained_logreg(X_y):
    """A fast LogisticRegression pipeline fitted on the test data."""
    X, y = X_y
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), slice(0, None))],
        remainder="drop",
    )
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced",
                                   random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """
    A complete ``run_all.py`` run on a small dataset in a temporary folder:
    data, split, calibrated models, metrics, SHAP and LIME stores.
    The API and dashboard tests point at it through ``Paths``.
    """
    from src.pipeline import run_pipeline

    root = tmp_path_factory.mktemp("xai_ed_run")
    paths = Paths(data_dir=root / "data", outputs_dir=root / "outputs")
    paths.data_dir.mkdir(parents=True)
    generate_student_dataset(n=600, seed=7).to_csv(paths.dataset_path, index=False)

    results = run_pipeline(
        data_path=paths.dataset_path,
        out_dir=paths.outputs_dir,
        models=PIPELINE_MODELS,
        run_lime=True,
        lime_n=8,
        run_cv=False,
        log=lambda *_: None,
    )
    return SimpleNamespace(paths=paths, results=results, models=PIPELINE_MODELS)
