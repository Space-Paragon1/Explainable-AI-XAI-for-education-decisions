"""
lime_explain.py — LIME-based local explanations for XAI-ED.

Complements SHAP explanations by providing a second, model-agnostic
local explanation method (Local Interpretable Model-agnostic Explanations).

LIME fits a simple linear model locally around each prediction. Its weights are in
probability space (calibrated P(mastery)), while SHAP values are in log-odds, so the
two are compared by feature *ranking*, not by magnitude.

Stored LIME weights are keyed by ``student_id``, like the SHAP store.

LIME explains a student by sampling values around theirs, which means nothing for a value
that was never recorded, so it explains students with complete records only. Its sampling
statistics come from the training data with missing values filled by the median.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ID_COLUMN


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def make_lime_explainer(X_train, feature_names: list[str], random_state: int = 42):
    """LIME explainer whose sampling statistics come from the training data."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as e:
        raise ImportError("lime is required: pip install lime") from e

    data = np.asarray(X_train, dtype=float)
    if np.isnan(data).any():
        data = np.where(np.isnan(data), np.nanmedian(data, axis=0), data)
    return LimeTabularExplainer(
        training_data=data,
        feature_names=feature_names,
        class_names=["at-risk", "on-track"],
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )


def lime_weights_for_row(
    explainer,
    model,
    x_row,
    feature_names: list[str],
    num_samples: int = 1000,
) -> dict[str, float]:
    """LIME weight per feature (class: on-track) for one student with every value recorded."""
    row = np.asarray(x_row, dtype=float).ravel()
    if np.isnan(row).any():
        missing = [f for f, v in zip(feature_names, row, strict=True) if np.isnan(v)]
        raise ValueError(f"LIME needs every value recorded; missing: {', '.join(missing)}")

    def predict_fn(x_raw: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(x_raw, columns=feature_names))

    exp = explainer.explain_instance(
        row,
        predict_fn,
        num_features=len(feature_names),
        num_samples=num_samples,
        labels=(1,),
    )
    # as_map gives (feature index, weight) pairs, so no string matching is needed.
    return {feature_names[int(j)]: float(w) for j, w in exp.as_map()[1]}


def lime_store_path(explanations_dir: str | Path, model_name: str) -> Path:
    return Path(explanations_dir) / f"{model_name}_lime_values.parquet"


def load_lime_store(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    store = pd.read_parquet(path)
    store[ID_COLUMN] = store[ID_COLUMN].astype(str)
    return store.set_index(ID_COLUMN)


def explain_with_lime(
    trained_pipeline,
    X_train,
    X_explain: pd.DataFrame,
    feature_names: list[str],
    out_dir: str | Path,
    model_name: str,
    max_local: int = 100,
    num_samples: int = 1000,
    random_state: int = 42,
) -> dict:
    """
    Generate LIME explanations for the first ``max_local`` rows of X_explain (indexed by
    student_id) with every value recorded, and save:

    - ``{model}_lime_values.parquet``: one row per student, one weight per feature
    - ``{model}_lime_summary.png``: mean |LIME weight| per feature
    """
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    explainer = make_lime_explainer(X_train, feature_names, random_state=random_state)
    complete = X_explain[feature_names].notna().all(axis=1)
    X_sub = X_explain.loc[complete, feature_names].iloc[:max_local]

    p_mastery = trained_pipeline.predict_proba(X_sub)[:, 1]
    rows = []
    for (student_id, x_row), p in zip(X_sub.iterrows(), p_mastery, strict=True):
        weights = lime_weights_for_row(
            explainer, trained_pipeline, x_row.to_numpy(), feature_names, num_samples
        )
        rows.append(
            {
                ID_COLUMN: str(student_id),
                **{f: weights.get(f, 0.0) for f in feature_names},
                # Lets readers detect weights computed with a different model
                "p_mastery": float(p),
            }
        )

    store = pd.DataFrame(rows, columns=[ID_COLUMN, *feature_names, "p_mastery"])
    store_path = lime_store_path(out_dir, model_name)
    store.to_parquet(store_path, index=False)

    mean_abs_weights = {f: float(store[f].abs().mean()) for f in feature_names}
    sorted_features = sorted(mean_abs_weights.items(), key=lambda kv: kv[1], reverse=True)

    _fig, ax = plt.subplots(figsize=(9, 5))
    feat_labels = [fn for fn, _ in sorted_features]
    feat_vals = [v for _, v in sorted_features]
    ax.barh(feat_labels[::-1], feat_vals[::-1], color="#2196F3")
    ax.set_xlabel("Mean |LIME weight| (calibrated P(mastery))")
    ax.set_title(f"LIME Global Feature Importance — {model_name.upper()}")
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    summary_path = out_dir / f"{model_name}_lime_summary.png"
    plt.savefig(summary_path, dpi=200)
    plt.close()

    return {
        "lime_summary_plot": str(summary_path),
        "lime_values_parquet": str(store_path),
        "n_lime_explained": len(store),
        "mean_abs_weights": mean_abs_weights,
    }
