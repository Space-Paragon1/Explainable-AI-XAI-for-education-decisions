"""
run_all.py — Full XAI-ED pipeline: train, calibrate, evaluate and explain all models.

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --models logreg,rf
    python scripts/run_all.py --skip-lime          # faster, skips LIME
    python scripts/run_all.py --regen-data         # re-generate student_data.csv first
    python scripts/run_all.py --target-recall 0.85 # flag more at-risk students

See src/pipeline.py for the artifacts it writes.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse

from src.config import ALL_MODELS, DEFAULT_TARGET_AT_RISK_RECALL, Paths
from src.pipeline import run_pipeline


def main():
    paths = Paths()
    parser = argparse.ArgumentParser(
        description="Run the full XAI-ED pipeline: train, calibrate, evaluate, explain."
    )
    parser.add_argument("--data", type=str, default=str(paths.dataset_path))
    parser.add_argument("--out", type=str, default=str(paths.outputs_dir))
    parser.add_argument("--models", type=str, default="all",
                        help="Comma-separated model names, or 'all'.")
    parser.add_argument("--skip-lime", action="store_true",
                        help="Skip LIME generation (faster).")
    parser.add_argument("--lime-n", type=int, default=100,
                        help="Number of test students to explain with LIME.")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip 5-fold cross-validation (faster).")
    parser.add_argument("--regen-data", action="store_true",
                        help="Regenerate student_data.csv before training.")
    parser.add_argument("--target-recall", type=float, default=DEFAULT_TARGET_AT_RISK_RECALL,
                        help="Share of at-risk students the threshold should catch "
                             "(chosen on out-of-fold training predictions).")
    args = parser.parse_args()

    models = ALL_MODELS if args.models == "all" else args.models.split(",")
    run_pipeline(
        data_path=args.data,
        out_dir=args.out,
        models=models,
        run_lime=not args.skip_lime,
        lime_n=args.lime_n,
        run_cv=not args.skip_cv,
        regen_data=args.regen_data,
        target_at_risk_recall=args.target_recall,
    )


if __name__ == "__main__":
    main()
