"""
cli.py — ``xai-ed``: run the pipeline, one stage or all of them.

    xai-ed run                        # every stage, from the data to the report
    xai-ed train --models logreg,rf   # one stage
    xai-ed datasets                   # the datasets, and which of them are here
    xai-ed fetch oulad                # download a public dataset (asks for nothing else)
    xai-ed benchmark                  # the models on every dataset that is here
    xai-ed config                     # print the effective settings as JSON

Options given here override the environment (``XAI_ED_*``) and ``.env``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any, get_args
from urllib.error import URLError

from .config import ALL_MODELS
from .data_gen import SCENARIO_NAMES
from .datasets import DatasetAdapter, DatasetError
from .logs import configure_logging
from .missingness import MissingData
from .policy import POLICIES
from .settings import Settings

logger = logging.getLogger("xai_ed.cli")
MISSING_CHOICES = get_args(MissingData)


def _models(value: str) -> list[str]:
    if value == "all":
        return list(ALL_MODELS)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = sorted(set(names) - set(ALL_MODELS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown model(s) {unknown}; choose from {ALL_MODELS}")
    return names


def _names(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _common_options(*, suppress: bool) -> argparse.ArgumentParser:
    """Options accepted both before and after the subcommand.

    The subcommand's copy uses ``SUPPRESS`` defaults: otherwise its ``None`` would
    overwrite a value given before the subcommand (``xai-ed --models rf train``).
    """
    common = argparse.ArgumentParser(
        add_help=False, argument_default=argparse.SUPPRESS if suppress else None
    )
    common.add_argument("--data-dir", help="Directory holding student_data.csv")
    common.add_argument("--outputs-dir", help="Where models, metrics and explanations go")
    common.add_argument("--models", type=_models, help="Comma-separated names, or 'all'")
    common.add_argument("--log-level", help="DEBUG, INFO, WARNING, ...")
    common.add_argument("--log-format", choices=["text", "json"])
    return common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xai-ed",
        description="Explainable AI for educational decisions: the XAI-ED pipeline.",
        parents=[_common_options(suppress=False)],
    )
    common = _common_options(suppress=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("data", parents=[common], help="Generate the synthetic dataset")
    p_data.add_argument("--n", type=int, dest="n_students", help="Number of students")
    p_data.add_argument("--seed", type=int, dest="data_seed", help="Data generation seed")
    p_data.add_argument("--scenario", choices=SCENARIO_NAMES, help="Simulator scenario")
    p_data.add_argument(
        "--week", type=int, dest="prediction_week", help="Features as recorded by this week (1-6)"
    )
    p_data.add_argument(
        "--missing",
        choices=MISSING_CHOICES,
        dest="missing_data",
        help="Records complete (none) or missing not at random (mnar)",
    )
    p_data.add_argument("--regen", action="store_true", help="Overwrite an existing dataset")
    p_data.add_argument(
        "--sync", action="store_true", help="Rewrite the dataset only if the settings changed it"
    )

    p_train = sub.add_parser("train", parents=[common], help="Split, train, calibrate")
    p_train.add_argument("--target-recall", type=float, dest="target_at_risk_recall")
    p_train.add_argument(
        "--policy",
        choices=POLICIES,
        dest="decision_policy",
        help="How each threshold is chosen: recall target, cost, or advisor capacity",
    )

    p_explain = sub.add_parser("explain", parents=[common], help="SHAP and LIME stores")
    p_explain.add_argument("--skip-lime", action="store_true")
    p_explain.add_argument("--lime-n", type=int)

    p_eval = sub.add_parser(
        "evaluate", parents=[common], help="Metrics with CIs, policies, CV, model comparisons"
    )
    p_eval.add_argument("--skip-cv", action="store_true")
    p_eval.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")

    p_quality = sub.add_parser(
        "quality", parents=[common], help="Are the explanations and the advice right?"
    )
    p_quality.add_argument(
        "--cohorts", type=int, dest="quality_cohorts", help="Fresh simulated courses to repeat on"
    )
    p_quality.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")
    p_quality.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_checks = sub.add_parser(
        "checks",
        parents=[common],
        help="Are the explanations faithful and stable, on real students too?",
    )
    p_checks.add_argument(
        "--datasets", type=_names, dest="benchmark_datasets", help="Comma-separated names"
    )
    p_checks.add_argument(
        "--cohorts", type=int, dest="quality_cohorts", help="Simulated courses to validate on"
    )
    p_checks.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_confidence = sub.add_parser(
        "confidence", parents=[common], help="How sure is each student's explanation?"
    )
    p_confidence.add_argument(
        "--refits", type=int, dest="confidence_refits", help="Random halves to fit again on"
    )
    p_confidence.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_methods = sub.add_parser(
        "methods",
        parents=[common],
        help="Rules, a small tree, effect curves and related features, each tested",
    )
    p_methods.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_nested = sub.add_parser(
        "nested", parents=[common], help="Is tuning worth it? Nested cross-validation with Optuna"
    )
    p_nested.add_argument("--trials", type=int, dest="tuning_trials", help="Trials per search")
    p_nested.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_timeline = sub.add_parser(
        "timeline", parents=[common], help="How early can we predict? Models refitted each week"
    )
    p_timeline.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")
    p_missing = sub.add_parser(
        "missing", parents=[common], help="What do missing records cost? Four ways per model"
    )
    p_missing.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")
    sub.add_parser("fairness", parents=[common], help="Group fairness per model")
    p_bench = sub.add_parser(
        "benchmark", parents=[common], help="The models on public datasets already fetched"
    )
    p_bench.add_argument(
        "--datasets", type=_names, dest="benchmark_datasets", help="Comma-separated names"
    )
    p_bench.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")
    p_bench.add_argument("--workers", type=int, help="Processes (-1: every core)")
    p_fetch = sub.add_parser(
        "fetch", parents=[common], help="Download a public dataset into data/external"
    )
    p_fetch.add_argument("dataset", help="Its name, as listed by xai-ed datasets")
    p_datasets = sub.add_parser(
        "datasets", parents=[common], help="List the datasets, or check one against its format"
    )
    p_datasets.add_argument("--check", metavar="NAME", help="Read NAME and validate every table")
    sub.add_parser("report", parents=[common], help="Write outputs/report.md")

    p_run = sub.add_parser("run", parents=[common], help="Every stage in order")
    p_run.add_argument("--regen-data", action="store_true")
    p_run.add_argument("--n", type=int, dest="n_students")
    p_run.add_argument("--scenario", choices=SCENARIO_NAMES, help="Simulator scenario")
    p_run.add_argument(
        "--week", type=int, dest="prediction_week", help="Features as recorded by this week (1-6)"
    )
    p_run.add_argument(
        "--missing",
        choices=MISSING_CHOICES,
        dest="missing_data",
        help="Records complete (none) or missing not at random (mnar)",
    )
    p_run.add_argument("--target-recall", type=float, dest="target_at_risk_recall")
    p_run.add_argument(
        "--policy",
        choices=POLICIES,
        dest="decision_policy",
        help="How each threshold is chosen: recall target, cost, or advisor capacity",
    )
    p_run.add_argument("--bootstrap", type=int, dest="bootstrap_samples", help="Resamples")
    p_run.add_argument("--skip-lime", action="store_true")
    p_run.add_argument("--lime-n", type=int)
    p_run.add_argument("--skip-cv", action="store_true")
    p_run.add_argument("--skip-quality", action="store_true")
    p_run.add_argument("--skip-checks", action="store_true")
    p_run.add_argument("--skip-confidence", action="store_true")
    p_run.add_argument("--skip-methods", action="store_true")
    p_run.add_argument("--skip-nested", action="store_true")
    p_run.add_argument("--skip-timeline", action="store_true")
    p_run.add_argument("--skip-missing", action="store_true")
    p_run.add_argument("--skip-benchmarks", action="store_true")

    p_config = sub.add_parser("config", parents=[common], help="Print the effective settings")
    p_config.add_argument("--only", help="Comma-separated fields to print")
    p_config.add_argument("--exclude", help="Comma-separated fields to leave out")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    for key in (
        "data_dir",
        "outputs_dir",
        "models",
        "log_level",
        "log_format",
        "n_students",
        "data_seed",
        "scenario",
        "prediction_week",
        "missing_data",
        "target_at_risk_recall",
        "decision_policy",
        "bootstrap_samples",
        "lime_n",
        "tuning_trials",
        "workers",
        "benchmark_datasets",
        "quality_cohorts",
        "confidence_refits",
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    if getattr(args, "skip_lime", False):
        overrides["run_lime"] = False
    if getattr(args, "skip_cv", False):
        overrides["run_cv"] = False
    if getattr(args, "skip_quality", False):
        overrides["run_quality"] = False
    if getattr(args, "skip_checks", False):
        overrides["run_checks"] = False
    if getattr(args, "skip_confidence", False):
        overrides["run_confidence"] = False
    if getattr(args, "skip_methods", False):
        overrides["run_methods"] = False
    if getattr(args, "skip_nested", False):
        overrides["run_nested"] = False
    if getattr(args, "skip_timeline", False):
        overrides["run_timeline"] = False
    if getattr(args, "skip_missing", False):
        overrides["run_missing"] = False
    if getattr(args, "skip_benchmarks", False):
        overrides["run_benchmarks"] = False
    return Settings(**overrides)


def _fetch(cfg: Settings, name: str) -> None:
    """Download one public dataset, saying where it comes from and on what terms."""
    from .datasets import dataset_folder, fetch

    adapter = _adapter(cfg, name)
    spec, folder = adapter.spec, dataset_folder(cfg, adapter)
    for f in spec.files:
        print(f"{f.name} ({f.size / 1e6:.1f} MB) from {f.url}")
    if spec.licence:
        print(f"Licence: {spec.licence}. Please cite: {spec.citation}")
    for path in fetch(spec, folder):
        print(f"Ready: {path}")


def _list_datasets(cfg: Settings) -> None:
    from .datasets import adapters, dataset_folder, missing_files

    for key, adapter in adapters(cfg).items():
        spec, folder = adapter.spec, dataset_folder(cfg, adapter)
        if spec.evaluation == "pipeline":
            here = cfg.dataset_path.exists()
        else:
            here = folder.is_dir() and any(folder.iterdir()) and not missing_files(spec, folder)
        points = ", ".join(p.label.lower() for p in spec.points)
        print(f"{key:<14}{'here' if here else 'not here':<10}{spec.title} ({points})")


def _check_dataset(cfg: Settings, name: str) -> None:
    from .datasets import dataset_folder, load_tables

    adapter = _adapter(cfg, name)
    for key, table in load_tables(adapter, dataset_folder(cfg, adapter)).items():
        print(
            f"{name}, {key}: {len(table.frame)} rows, {table.X.shape[1]} features, "
            f"{(table.y == 0).mean():.1%} at risk. Format OK."
        )


def _adapter(cfg: Settings, name: str) -> DatasetAdapter:
    from .datasets import adapters

    known = adapters(cfg)
    if name not in known:
        raise DatasetError(f"Unknown dataset {name!r}; choose from {sorted(known)}")
    return known[name]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = settings_from_args(args)
    configure_logging(cfg.log_level, cfg.log_format)

    # Batch command: render figures straight to files, never to a window.
    import matplotlib

    matplotlib.use("Agg")

    from . import pipeline

    command = args.command
    try:
        if command == "config":
            include = set(args.only.split(",")) if args.only else None
            exclude = set(args.exclude.split(",")) if args.exclude else None
            dump = cfg.model_dump(mode="json", include=include, exclude=exclude)
            print(json.dumps(dump, indent=2, sort_keys=True))
        elif command == "data":
            pipeline.stage_data(cfg, regen=args.regen, sync=args.sync)
        elif command == "train":
            pipeline.stage_train(cfg)
        elif command == "explain":
            pipeline.stage_explain(cfg)
        elif command == "evaluate":
            pipeline.stage_evaluate(cfg)
        elif command == "quality":
            pipeline.stage_quality(cfg)
        elif command == "checks":
            pipeline.stage_checks(cfg)
        elif command == "confidence":
            pipeline.stage_confidence(cfg)
        elif command == "methods":
            pipeline.stage_methods(cfg)
        elif command == "nested":
            pipeline.stage_nested(cfg)
        elif command == "timeline":
            pipeline.stage_timeline(cfg)
        elif command == "missing":
            pipeline.stage_missing(cfg)
        elif command == "benchmark":
            pipeline.stage_benchmark(cfg)
        elif command == "fetch":
            _fetch(cfg, args.dataset)
        elif command == "datasets":
            if args.check:
                _check_dataset(cfg, args.check)
            else:
                _list_datasets(cfg)
        elif command == "fairness":
            pipeline.stage_fairness(cfg)
        elif command == "report":
            print(pipeline.stage_report(cfg).read_text())
        elif command == "run":
            pipeline.run_all(cfg, regen_data=args.regen_data)
    except FileNotFoundError as exc:
        logger.error("missing_input", extra={"error": str(exc)})
        return 2
    except (DatasetError, URLError) as exc:
        logger.error("dataset_problem", extra={"error": str(exc)})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
