"""
explain_student.py — Write a full report (student text, instructor text, SHAP,
counterfactual) for one student, looked up by student_id.

Usage:
    python scripts/explain_student.py --student-id S00042
    python scripts/explain_student.py --student-id S00042 --model xgb
    python scripts/explain_student.py --list            # print a few test-set IDs

Run scripts/run_all.py first: it trains the models and writes outputs/splits.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from xai_ed.config import ALL_MODELS, FEATURE_COLUMNS, Paths
from xai_ed.conformal import conformal_rule
from xai_ed.counterfactual import generate_counterfactual
from xai_ed.data_loader import load_split_frames
from xai_ed.decision import decision_threshold
from xai_ed.explain import ShapExplainer, load_shap_store, lookup_student_shap, shap_store_path
from xai_ed.settings import Settings
from xai_ed.train_model import load_model
from xai_ed.translator import risk_tier, summarize_for_instructor, summarize_shap_to_text


def main():
    paths = Paths()
    parser = argparse.ArgumentParser(description="Explain one student's prediction.")
    parser.add_argument("--student-id", type=str, help="Student ID, e.g. S00042")
    parser.add_argument("--model", type=str, default="rf", choices=ALL_MODELS)
    parser.add_argument("--data", type=str, default=str(paths.dataset_path))
    parser.add_argument("--outputs", type=str, default=str(paths.outputs_dir))
    parser.add_argument("--out", type=str, default=None, help="Report path (JSON)")
    parser.add_argument("--list", action="store_true", help="List some test-set student IDs")
    args = parser.parse_args()

    outputs = Path(args.outputs)
    train_df, test_df = load_split_frames(args.data, outputs / "splits.json")
    if args.list:
        print("Test-set student IDs (first 20):", ", ".join(test_df.index[:20]))
        return
    if not args.student_id:
        parser.error("--student-id is required (or use --list)")

    sid = args.student_id
    if sid in test_df.index:
        row, split_name = test_df.loc[[sid]], "test"
    elif sid in train_df.index:
        row, split_name = train_df.loc[[sid]], "train"
    else:
        sys.exit(f"Unknown student_id {sid!r}. Use --list to see valid IDs.")

    model_path = outputs / "models" / f"{args.model}.joblib"
    if not model_path.exists():
        sys.exit(f"{model_path} not found. Run scripts/run_all.py first.")
    model = load_model(str(model_path)).pipeline

    x_row = row[FEATURE_COLUMNS]
    threshold = decision_threshold(model)
    prob = float(model.predict_proba(x_row)[:, 1][0])
    try:
        conformal = conformal_rule(model, Settings().conformal_alpha).for_student(prob)
    except ValueError:  # a legacy model without out-of-fold predictions
        conformal = None

    explainer = ShapExplainer(model)
    store = load_shap_store(shap_store_path(outputs / "explanations", args.model))
    shap_vals, base_value, source = lookup_student_shap(
        store, explainer, sid, x_row, FEATURE_COLUMNS
    )

    feature_values = {k: float(x_row.iloc[0][k]) for k in FEATURE_COLUMNS}  # NaN: not recorded
    cf = generate_counterfactual(model, x_row.iloc[0].copy())

    student_text = summarize_shap_to_text(
        FEATURE_COLUMNS, feature_values, shap_vals, prob, threshold=threshold
    )
    instructor_text = summarize_for_instructor(
        FEATURE_COLUMNS,
        feature_values,
        shap_vals,
        prob,
        args.model,
        counterfactual=cf,
        threshold=threshold,
        output_space=explainer.output_space,
        conformal=conformal,
        prediction_week=Settings().prediction_week,
    )

    report = {
        "student_id": sid,
        "split": split_name,
        "model": args.model,
        "mastery_probability": prob,
        "decision_threshold": threshold,
        "flagged_at_risk": prob < threshold,
        "risk_tier": risk_tier(prob, threshold),
        "conformal": conformal,
        "feature_values": feature_values,
        "shap": {
            "output_space": explainer.output_space,
            "base_value": base_value,
            "values": dict(zip(FEATURE_COLUMNS, map(float, shap_vals), strict=True)),
            "source": source,
        },
        "student_explanation": student_text,
        "instructor_explanation": instructor_text,
        "counterfactual": cf,
    }

    out_path = Path(args.out or outputs / "explanations" / f"report_{sid}_{args.model}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

    print(f"Saved report: {out_path}  (SHAP {source})")
    print("\n--- Student explanation ---\n")
    print(student_text)
    print("\n--- Instructor explanation ---\n")
    print(instructor_text)


if __name__ == "__main__":
    main()
