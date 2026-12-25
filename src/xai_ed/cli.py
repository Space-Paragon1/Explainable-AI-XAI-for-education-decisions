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
from datetime import date
from pathlib import Path
from typing import Any, get_args
from urllib.error import URLError

from .access import ROLES, AccessError, KeyRing
from .config import ALL_MODELS
from .data_gen import SCENARIO_NAMES
from .data_loader import load_frame
from .datasets import DatasetAdapter, DatasetError
from .events import CoursePlan, class_list, read_events
from .intake import IntakeError, read_students, safe_csv
from .logs import configure_logging
from .lti import LaunchError, Registration, fetch_keys
from .missingness import MissingData
from .narrative import LANGUAGES
from .oversight import OversightLog
from .policy import POLICIES
from .privacy import k_anonymous
from .settings import Settings
from .study import StudyError
from .texts import TextsError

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

    for command, about in (
        ("equity", "Who is missed, who is flagged without need, and what would help?"),
        ("advice", "Is the advice worth its effort, and who has to make it?"),
        ("privacy", "What do models give away, and what does a guarantee cost?"),
    ):
        p_stage = sub.add_parser(command, parents=[common], help=about)
        p_stage.add_argument("--workers", type=int, help="Processes (-1: every core)")

    p_export = sub.add_parser(
        "export",
        parents=[common],
        help="The dataset without IDs, with demographics too coarse to single anyone out",
    )
    p_export.add_argument("out", type=Path, help="Where to write the CSV")
    p_export.add_argument("--k", type=int, dest="export_k", help="How many must look alike")

    p_events = sub.add_parser(
        "events", parents=[common], help="Turn an xAPI or Caliper log into a class list (CSV)"
    )
    p_events.add_argument("file", type=Path, help="The log: JSON or JSON lines")
    p_events.add_argument("out", type=Path, help="Where to write the class list")
    p_events.add_argument(
        "--start", type=date.fromisoformat, required=True, help="Day 1, e.g. 2026-09-07"
    )
    p_events.add_argument("--weeks", type=int, default=6, help="Use what happened in these weeks")
    p_events.add_argument("--sessions", type=int, required=True, help="Classes held by then")
    p_events.add_argument("--practice", type=int, required=True, help="Exercises set by then")
    p_events.add_argument("--placement", help="Activity ID of the placement test")
    p_events.add_argument("--roster", type=Path, help="Every student's ID, one per line")

    p_monitor = sub.add_parser(
        "monitor", parents=[common], help="Has a new class changed too much for a model?"
    )
    p_monitor.add_argument("file", type=Path, help="CSV with student_id and the features")
    p_monitor.add_argument("--model", required=True, choices=ALL_MODELS)
    p_monitor.add_argument("--label", help="Name of the class (default: the file's name)")

    p_key = sub.add_parser("key", parents=[common], help="Access keys for the API and dashboard")
    p_key.add_argument("action", choices=("add", "list", "revoke"))
    p_key.add_argument("name", nargs="?", help="Whose key it is")
    p_key.add_argument("--role", choices=ROLES, default="advisor")
    p_key.add_argument("--student-id", help="For role student: the student who may use it")

    p_study = sub.add_parser(
        "study", parents=[common], help="The experiment on whether explanations help advisors"
    )
    p_study.add_argument("action", choices=("new", "status", "results"))
    p_study.add_argument("--folder", type=Path, help="Default: study in the outputs folder")
    p_study.add_argument(
        "--conditions",
        type=_names,
        help="new: which to compare, 'none' among them. Default: all five; "
        "'none,bars,ranges' answers H2 and H3 with fewer people",
    )
    p_study.add_argument(
        "--preview", action="store_true", help="results: of the previews, to try the analysis"
    )

    p_texts = sub.add_parser(
        "texts", parents=[common], help="Try the texts of a writer, and have people rate them"
    )
    p_texts.add_argument("action", choices=("try", "sheets", "judge"))
    p_texts.add_argument("--students", type=int, default=20, help="try: how many, at random")
    p_texts.add_argument("--model", choices=ALL_MODELS, help="try: default, the one in use")
    p_texts.add_argument(
        "--audiences", type=_names, default=["student", "advisor"], help="try: who reads them"
    )
    p_texts.add_argument(
        "--languages", type=_names, default=["en"], help=f"try: any of {','.join(LANGUAGES)}"
    )
    p_texts.add_argument("--raters", type=int, default=3, help="sheets: how many people")
    p_texts.add_argument("--folder", type=Path, help="Default: texts in the outputs folder")

    sub.add_parser(
        "lti",
        parents=[common],
        help="Canvas and Moodle: what to enter there, and whether the file XAI_ED_LTI_FILE works",
    )

    p_oversight = sub.add_parser(
        "oversight",
        parents=[common],
        help="Overruled decisions, contests, and whether the log is whole",
    )
    p_oversight.add_argument("--export", type=Path, help="Write every entry to this CSV")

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
    p_run.add_argument("--skip-equity", action="store_true")
    p_run.add_argument("--skip-advice", action="store_true")
    p_run.add_argument("--skip-privacy", action="store_true")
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
    for stage in ("equity", "advice", "privacy"):
        if getattr(args, f"skip_{stage}", False):
            overrides[f"run_{stage}"] = False
    if getattr(args, "skip_nested", False):
        overrides["run_nested"] = False
    if getattr(args, "skip_timeline", False):
        overrides["run_timeline"] = False
    if getattr(args, "skip_missing", False):
        overrides["run_missing"] = False
    if getattr(args, "skip_benchmarks", False):
        overrides["run_benchmarks"] = False
    return Settings(**overrides)


def _events(args: argparse.Namespace) -> None:
    plan = CoursePlan(args.start, args.weeks, args.sessions, args.practice, args.placement)
    events, problems = read_events(args.file)
    roster = args.roster.read_text(encoding="utf-8").split() if args.roster else None
    students = class_list(events, plan, roster)
    args.out.write_text(safe_csv(students.reset_index(), index=False), encoding="utf-8")
    print(f"{len(students)} students from {len(events)} statements in {args.out}.")
    for p in problems[:10]:
        print(f"  statement {p['statement']} left out: {p['problem']}")
    if len(problems) > 10:
        print(f"  … and {len(problems) - 10} more")
    for p in read_students(args.out).problems[:10]:
        print(f"  line {p['line']}, {p['column']}: {p['problem']}")
    if missing := events.attrs.get("not_recorded"):
        print(f"This kind of log does not hold {' or '.join(missing)}: fill them in yourself.")
    if roster is None:
        print("No --roster: students who did nothing at all are not in this list.")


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


def _study(cfg: Settings, args: argparse.Namespace) -> None:
    """``xai-ed study new|status|results``."""
    from .study import CONDITIONS, Study, create, prepare
    from .study_analysis import analyse, report

    folder = args.folder or cfg.study_dir or cfg.outputs_dir / "study"
    if args.action == "new":
        from .service import XaiService

        if (folder / "study.json").exists():
            raise StudyError(f"There is already a study in {folder}. Choose another --folder.")
        design = prepare(XaiService(cfg), args.conditions or tuple(CONDITIONS))
        create(folder, design)
        print(f"{len(design['cases'])} cases for {', '.join(design['conditions'])} in {folder}.")
        print("Next: fill in texts.json there. Without an approval reference it stays a preview.")
        print("Keep study.json to yourself until the study is over: it holds the truth.")
        return
    study = Study(folder)
    if args.action == "status":
        print(json.dumps(study.progress(), indent=2))
        return
    if not args.preview and not study.preview and study.texts["open"]:
        raise StudyError(
            "The study is still open. Looking at results before it is over changes what a p-value "
            'means. Set "open" to false in texts.json first.'
        )
    preview = args.preview or study.preview
    people, decisions = study.tables(preview=preview)
    if people.empty:
        raise StudyError("Nobody has taken part yet.")
    text = report(analyse(people, decisions))
    if preview:
        text = text.replace("# Results of the study", "# Preview: not results", 1)
    for name, table in (("people.csv", people), ("decisions.csv", decisions)):
        (folder / name).write_text(safe_csv(table, index=False), encoding="utf-8")
    (folder / "results.md").write_text(text, encoding="utf-8")
    print(text)


def _texts(cfg: Settings, args: argparse.Namespace) -> None:
    """``xai-ed texts try|sheets|judge``."""
    from . import texts

    folder = args.folder or cfg.outputs_dir / "texts"
    kept = folder / "trial.json"
    if args.action == "try":
        from .casework import Casework
        from .service import XaiService

        for given, known in ((args.audiences, ("student", "advisor")), (args.languages, LANGUAGES)):
            if unknown := set(given) - set(known):
                raise TextsError(f"Unknown: {', '.join(sorted(unknown))}. One of {list(known)}.")
        desk = Casework(XaiService(cfg))
        rows = texts.trial(
            desk, args.model or cfg.live_model, args.students, args.audiences, args.languages
        )
        folder.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        page = texts.outcome_report(texts.outcome(rows), desk.writer is not None)
        (folder / "trial.md").write_text(page + "\n", encoding="utf-8")
        print(page)
    elif args.action == "sheets":
        if not kept.exists():
            raise TextsError("There are no texts yet. Run `xai-ed texts try` first.")
        rated = texts.items(json.loads(kept.read_text(encoding="utf-8")))
        for path in texts.write_sheets(rated, folder / "ratings", args.raters):
            print(path)
        print(f"{len(rated)} texts each. Keep key.json to yourself until all sheets are back.")
    else:
        ratings, wrong = texts.read_sheets(folder / "ratings")
        page = texts.judgement_report(texts.judge(ratings), wrong)
        (folder / "ratings.md").write_text(page + "\n", encoding="utf-8")
        print(page)


def _lti(cfg: Settings) -> None:
    """``xai-ed lti``: the addresses to register, and a look at each platform's keys."""
    if cfg.lti_file is None:
        raise LaunchError("setup", "Set XAI_ED_LTI_FILE to the file with your platforms first.")
    registration = Registration.read(cfg.lti_file)
    print("Enter in Canvas or Moodle:")
    for what, address in registration.addresses().items():
        print(f"  {what}: {address}")
    for platform in registration.platforms:
        n = len(fetch_keys(platform))
        print(
            f"{platform.name}: {n} key{'s' * (n != 1)} found, {len(platform.staff)} staff listed."
        )


def _keys(ring: KeyRing, args: argparse.Namespace) -> None:
    """``xai-ed key add|list|revoke``. A new key is printed once and never stored."""
    if args.action == "list":
        for k in ring.names():
            print(f"{k['name']}: {k['role']}{' ' + k['student_id'] if k['student_id'] else ''}")
        return
    if not args.name:
        raise AccessError("Whose key? Give a name.")
    if args.action == "revoke":
        ring.revoke(args.name)
        print(f"Revoked the key of {args.name}.")
        return
    key = ring.add(args.name, args.role, args.student_id)
    print(f"Key for {args.name} ({args.role}). It is shown only now:\n{key}")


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
        elif command == "equity":
            pipeline.stage_equity(cfg)
        elif command == "advice":
            pipeline.stage_advice(cfg)
        elif command == "privacy":
            pipeline.stage_privacy(cfg)
        elif command == "monitor":
            from .casework import Casework
            from .monitoring import VERDICTS
            from .service import XaiService

            found = Casework(XaiService(cfg)).check_file(
                args.model, args.file, args.label or args.file.stem
            )
            print(f"{found['n']} students, {args.model}: {VERDICTS[found['verdict']]}.")
            for finding in found["findings"]:
                print(f"  {finding['level']}: {finding['text']}")
        elif command == "key":
            _keys(KeyRing(cfg.api_keys_file), args)
        elif command == "study":
            _study(cfg, args)
        elif command == "texts":
            _texts(cfg, args)
        elif command == "lti":
            _lti(cfg)
        elif command == "oversight":
            log = OversightLog(cfg.outputs_dir / "oversight" / "log.jsonl")
            print(json.dumps(log.summary(), indent=2))
            if args.export:
                args.export.write_text(safe_csv(log.table(), index=False), encoding="utf-8")
        elif command == "events":
            _events(args)
        elif command == "export":
            table, note = k_anonymous(load_frame(cfg.dataset_path), cfg.export_k)
            table.to_csv(args.out, index=False)
            print(
                f"{len(table)} students in {args.out}; at least {note['smallest_group']} share "
                f"any gender, first-generation status and SES band ({note['left_out']} left out)."
            )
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
    except (AccessError, IntakeError, LaunchError, StudyError, TextsError) as exc:
        logger.error("cannot_do_that", extra={"error": str(exc)})
        return 2
    except (DatasetError, URLError) as exc:
        logger.error("dataset_problem", extra={"error": str(exc)})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
