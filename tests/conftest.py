"""
conftest.py — Shared pytest fixtures for XAI-ED test suite.
"""

import importlib
import logging
import os
from types import SimpleNamespace

# Headless plotting for every test (the pipeline saves figures to files)
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xai_ed.config import FEATURE_COLUMNS, TARGET_COLUMN, Paths
from xai_ed.data_gen import generate_student_dataset


def _importable(module: str) -> bool:
    """True if the module imports. XGBoost/LightGBM can fail with a non-ImportError
    (e.g. XGBoostError or OSError) when the OpenMP runtime is missing."""
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


# Models whose libraries load on this machine. logreg, rf, the sparse GAM and the
# scorecard only need scikit-learn.
AVAILABLE_MODELS = ["logreg", "rf", "gam", "scorecard"] + [
    name
    for name, module in (("xgb", "xgboost"), ("lgbm", "lightgbm"), ("ebm", "interpret"))
    if _importable(module)
]

# Models trained by the shared pipeline_run fixture (kept small for speed): a glass box
# and a black box, so every report section is exercised
PIPELINE_MODELS = ["logreg", "rf", "scorecard"]


@pytest.fixture(autouse=True)
def _default_logging():
    """
    Every test starts with ``xai_ed`` logs reaching caplog. ``configure_logging``, which
    any test of the command line runs, would otherwise stop that for all tests after it.
    """
    logger = logging.getLogger("xai_ed")

    def reset() -> None:
        logger.handlers.clear()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True

    reset()
    yield
    reset()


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
    pipe = Pipeline(
        [
            ("preprocess", preprocessor),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(X, y)
    return pipe


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """
    A complete pipeline run (every stage) on a small dataset in a temporary folder:
    data, split, calibrated models with manifests, metrics, fairness, SHAP and LIME
    stores, and the report. The API and dashboard tests point at it through
    ``settings`` (or the XAI_ED_* environment variables). Its records go missing not at
    random, so every consumer meets students with gaps (``xai_ed.missingness``). Made-up
    files in the formats of the public datasets stand in for the real ones.
    """
    from tests.fake_datasets import write_oulad, write_uci
    from xai_ed.pipeline import run_all
    from xai_ed.settings import Settings

    root = tmp_path_factory.mktemp("xai_ed_run")
    write_oulad(root / "data" / "external" / "oulad")
    write_uci(root / "data" / "external" / "uci_student")
    settings = Settings(
        data_dir=root / "data",
        outputs_dir=root / "outputs",
        n_students=600,
        data_seed=7,
        models=PIPELINE_MODELS,
        lime_n=8,
        run_cv=False,
        nested_models=["logreg", "scorecard"],
        nested_folds=2,
        nested_repeats=1,
        inner_folds=2,
        tuning_trials=2,
        cv_folds=2,
        benchmark_repeats=1,
        quality_cohorts=2,
        checks_students=20,
        checks_removal_students=10,
        checks_refits=2,
        confidence_refits=3,
        confidence_courses=1,
        methods_students=15,
        methods_related=3,
        advice_refits=2,
        privacy_draws=10,
        workers=1,
        bootstrap_samples=200,
        missing_data="mnar",
    )
    results = run_all(settings)
    paths = Paths(data_dir=settings.data_dir, outputs_dir=settings.outputs_dir)
    return SimpleNamespace(paths=paths, settings=settings, results=results, models=PIPELINE_MODELS)


@pytest.fixture(scope="session")
def quality_run(tmp_path_factory):
    """
    The stages up to the explanation quality results, on complete records: the simulator's
    true effects are those of complete records, so ``pipeline_run`` has no such results.
    """
    from xai_ed.pipeline import (
        stage_advice,
        stage_data,
        stage_equity,
        stage_explain,
        stage_methods,
        stage_nested,
        stage_quality,
        stage_train,
    )
    from xai_ed.settings import Settings

    root = tmp_path_factory.mktemp("xai_ed_quality")
    settings = Settings(
        data_dir=root / "data",
        outputs_dir=root / "outputs",
        n_students=600,
        data_seed=7,
        models=PIPELINE_MODELS,
        lime_n=8,
        run_cv=False,
        nested_folds=2,
        nested_repeats=1,
        inner_folds=2,
        tuning_trials=2,
        cv_folds=2,
        quality_cohorts=2,
        methods_students=15,
        methods_related=3,
        equity_models=["logreg"],
        equity_courses=2,
        equity_fresh=1000,
        advice_refits=2,
        advice_courses=2,
        advice_students=60,
        advice_models=["logreg"],
        workers=1,
        bootstrap_samples=100,
    )
    stage_data(settings)
    models = stage_train(settings)
    stage_explain(settings, models)
    stage_nested(settings, models)
    result = stage_quality(settings, models)
    stage_methods(settings, models)
    stage_equity(settings, models)
    stage_advice(settings, models)
    return SimpleNamespace(settings=settings, models=PIPELINE_MODELS, result=result)


# ── Command-line options ──────────────────────────────────────────────────────


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        help="Rewrite tests/golden/*.txt from the current translator output.",
    )
    parser.addoption(
        "--artifacts",
        default=None,
        metavar="OUTPUTS_DIR",
        help="Run tests/test_artifacts.py against a real pipeline run in OUTPUTS_DIR "
        "(the data directory comes from the settings) instead of a small fresh run.",
    )


@pytest.fixture(scope="session")
def update_golden(request):
    return request.config.getoption("--update-golden")
