"""
test_project.py — Quick end-to-end check of the artifacts written by run_all.py.

Usage:
    python scripts/test_project.py
    XAI_ED_OUTPUTS_DIR=/some/other/outputs python scripts/test_project.py

Checks: data and IDs, the stored split, models and thresholds, predictions,
counterfactuals, fairness, SHAP/LIME stores keyed by student_id (and that stored
SHAP matches live SHAP), and metrics.json. Exits 1 if any check fails.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np

from src.config import (
    ALL_MODELS, DEMOGRAPHIC_COLUMNS, FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, Paths,
)
from src.counterfactual import generate_counterfactual
from src.data_loader import load_frame, load_split, load_split_frames
from src.decision import decision_threshold
from src.explain import ShapExplainer, load_shap_store, shap_store_path
from src.fairness import compute_fairness_metrics
from src.lime_explain import load_lime_store, lime_store_path
from src.train_model import load_model

PASS = "[PASS]"
FAIL = "[FAIL]"
failures = 0


def check(label, condition, detail=""):
    global failures
    status = PASS if condition else FAIL
    if not condition:
        failures += 1
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return condition


paths = Paths()
print(f"\n=== XAI-ED Smoke Test ({paths.outputs_dir}) ===\n")

# ── Data ──────────────────────────────────────────────────────────────────────
print("[ Data ]")
csv = paths.dataset_path
if not check("student_data.csv exists", csv.exists(), str(csv)):
    sys.exit(1)
df = load_frame(csv)
check("student_id column present and unique",
      ID_COLUMN in df.columns and df[ID_COLUMN].is_unique)
check("mastery column present", TARGET_COLUMN in df.columns)
check("demographic columns present", all(c in df.columns for c in DEMOGRAPHIC_COLUMNS))
check("SES equity gap exists",
      df[df["ses_index"] < 0.33][TARGET_COLUMN].mean()
      < df[df["ses_index"] > 0.67][TARGET_COLUMN].mean())

# ── Split ─────────────────────────────────────────────────────────────────────
print("\n[ Split ]")
if not check("splits.json exists", paths.splits_path.exists(), str(paths.splits_path)):
    sys.exit(1)
split = load_split(paths.splits_path)
check("train and test do not overlap", not set(split.train_ids) & set(split.test_ids))
check("split covers the dataset", len(split.train_ids) + len(split.test_ids) == len(df),
      f"{len(split.train_ids)} + {len(split.test_ids)} vs {len(df)}")
train_df, test_df = load_split_frames(csv, paths.splits_path)
X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].astype(int)
demo = test_df[DEMOGRAPHIC_COLUMNS]

# ── Models ────────────────────────────────────────────────────────────────────
print("\n[ Models ]")
models = {}
for name in ALL_MODELS:
    path = paths.models_dir / f"{name}.joblib"
    if check(f"{name}.joblib exists", path.exists()):
        models[name] = load_model(str(path)).pipeline
        t = decision_threshold(models[name])
        check(f"{name} has a decision threshold in (0, 1)", 0 < t < 1, f"t={t:.3f}")

# ── Prediction ────────────────────────────────────────────────────────────────
print("\n[ Prediction ]")
for name, model in models.items():
    p = model.predict_proba(X_test)[:, 1]
    check(f"{name} probabilities in [0, 1]", bool(((p >= 0) & (p <= 1)).all()))
    check(f"{name} mean P(mastery) near base rate", abs(p.mean() - y_test.mean()) < 0.05,
          f"mean p={p.mean():.3f} vs rate={y_test.mean():.3f}")

# ── Counterfactual ────────────────────────────────────────────────────────────
print("\n[ Counterfactual ]")
if "rf" in models:
    cf = generate_counterfactual(models["rf"], X_test.iloc[0].copy())
    check("status is valid", cf["status"] in {"flipped", "not_flipped", "already_on_track"})
    check("new_prob >= base", cf["new_prob"] >= cf["base_prob"] - 1e-6,
          f"base={cf['base_prob']:.3f} new={cf['new_prob']:.3f}")
    check("stress_index is never edited", "stress_index" not in cf.get("edits", {}))

# ── Fairness ──────────────────────────────────────────────────────────────────
print("\n[ Fairness ]")
if "rf" in models:
    for group in ["gender", "first_gen", "ses_index"]:
        r = compute_fairness_metrics(models["rf"], X_test, y_test, demo, group)
        di = r["disparate_impact_ratio"]
        check(f"{group}: DI ratio in [0, 1]", 0 <= di <= 1, f"DI={di:.3f}")

# ── Explanation stores ────────────────────────────────────────────────────────
print("\n[ Explanations ]")
rng = np.random.default_rng(0)
for name, model in models.items():
    check(f"{name}_shap_summary.png",
          (paths.explanations_dir / f"{name}_shap_summary.png").exists())
    store = load_shap_store(shap_store_path(paths.explanations_dir, name))
    if not check(f"{name}_shap_values.parquet", store is not None):
        continue
    check(f"{name} SHAP stored for every test student",
          set(X_test.index) <= set(store.index), f"{len(store)} rows")
    sample = list(rng.choice(X_test.index.to_numpy(), size=min(25, len(X_test)), replace=False))
    live = ShapExplainer(model).explain(X_test.loc[sample])
    stored = store.loc[sample, FEATURE_COLUMNS].to_numpy(dtype=float)
    err = float(np.abs(stored - live.values).max())
    check(f"{name} stored SHAP == live SHAP (25 random IDs)", err < 1e-6, f"max err={err:.1e}")

    lime = load_lime_store(lime_store_path(paths.explanations_dir, name))
    if lime is not None:
        check(f"{name} LIME rows are known test IDs", set(lime.index) <= set(X_test.index),
              f"{len(lime)} rows")

# ── Metrics JSON ──────────────────────────────────────────────────────────────
print("\n[ Metrics ]")
metrics_path = paths.metrics_dir / "metrics.json"
if check("metrics.json exists", metrics_path.exists()):
    m = json.loads(metrics_path.read_text())
    for name in models:
        if name not in m:
            continue
        mm = m[name]["metrics"]
        cv = m[name].get("cross_validation", {}).get("roc_auc")
        cv_txt = f"  CV={cv['mean']:.3f}+-{cv['std']:.3f}" if cv else ""
        check(f"{name} AUC > 0.70", mm["roc_auc"] > 0.70, f"AUC={mm['roc_auc']:.3f}{cv_txt}")
        check(f"{name} at-risk recall reported", "at_risk_recall" in mm,
              f"recall={mm.get('at_risk_recall', float('nan')):.3f}")
        check(f"{name} ECE < 0.05", mm.get("ece", 1) < 0.05, f"ECE={mm.get('ece', float('nan')):.3f}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=========================")
print("All checks passed." if failures == 0 else f"{failures} check(s) failed.")
sys.exit(1 if failures else 0)
