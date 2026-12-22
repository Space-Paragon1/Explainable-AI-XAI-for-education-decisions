"""
benchmark.py — The models on public datasets, and one leaderboard for every dataset.

Everything measured on the simulated course says how the models do in a world this project
wrote. The benchmarks train the same models, with the same hyperparameters, calibration
and decision policy, on real students (``xai_ed.datasets``), at each dataset's prediction
points. How they are scored depends on what a dataset allows:

* **latest_cohort**: train on earlier cohorts, test on the latest one, as a school would.
  Anyone in the latest cohort is taken out of the training data, a person who takes two
  courses at once counts once (picked at random), and half of the cohort is kept for the
  fairness audit. Intervals: percentile bootstrap over the test students.
* **cross_validation**: repeated stratified folds, for datasets too small to give up a test
  set; one person's rows always share a fold. Intervals and tests allow for the folds
  sharing training students (``inference.corrected_resampled_test``). Fairness is measured
  on the out-of-fold predictions of the first repeat, as there is no audit set.

At each prediction point the best glass box meets the best black box in one test. Both are
picked on out-of-fold training predictions (within each fold, for cross-validation), so
the comparison favours neither; p-values are Holm-adjusted across a dataset's points.

A new cohort is not a random sample of the old ones: its at-risk rate, courses and habits
drift. So a threshold set for 80% recall on earlier cohorts can miss that target on the
latest, and calibration is worse than on a random split. That is the point of testing this
way; the report gives both at-risk rates.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    train_test_split,
)

from .config import GLASS_BOX_MODELS, MODEL_LABELS, TARGET_COLUMN, ModelName
from .data_loader import file_sha256
from .datasets import (
    COHORT_COLUMN,
    PERSON_COLUMN,
    DatasetAdapter,
    DatasetError,
    DatasetSpec,
    StudentTable,
    adapters,
    dataset_folder,
    load_tables,
)
from .decision import decision_threshold, mastery_proba
from .evaluate import binary_metrics, roc_auc
from .fairness import group_fairness, verdict
from .inference import (
    bootstrap_intervals,
    corrected_resampled_test,
    delong_interval,
    delong_test,
    holm,
)
from .policy import expected_cost
from .settings import Settings
from .train_model import CalibratedModel, build_calibrated_model
from .tuning import single_threaded

logger = logging.getLogger(__name__)

METRICS = (
    "roc_auc",
    "at_risk_pr_auc",
    "at_risk_recall",
    "at_risk_precision",
    "flag_rate",
    "brier_score",
    "ece",
    "expected_cost",
)
# These cannot leave [0, 1], but a t interval around a mean near the edge can
UNIT_METRICS = tuple(m for m in METRICS if m != "expected_cost")


def _score(y: np.ndarray, p: np.ndarray, threshold: float, cfg: Settings) -> dict[str, float]:
    m = binary_metrics(y, p, threshold)
    cost = expected_cost(y, p, threshold, cfg.cost_missed_at_risk, cfg.cost_unneeded_outreach)
    return {**{k: m[k] for k in METRICS if k in m}, "expected_cost": cost}


def _selection_auc(model: CalibratedModel) -> float:
    """ROC-AUC on the model's out-of-fold training predictions: what picks the finalists."""
    return roc_auc(model.oof_y_, model.oof_p_mastery_)


def _best(
    names: Sequence[ModelName], auc: dict[ModelName, float]
) -> tuple[ModelName, ModelName] | None:
    """The best glass box and the best black box by ``auc``; None without one of each."""
    glass = [n for n in names if n in GLASS_BOX_MODELS]
    black = [n for n in names if n not in GLASS_BOX_MODELS]
    if not glass or not black:
        return None
    return max(glass, key=auc.__getitem__), max(black, key=auc.__getitem__)


def _fairness(
    spec: DatasetSpec, y: np.ndarray, on_track: np.ndarray, demo: pd.DataFrame, cfg: Settings
) -> dict[str, Any]:
    """Group fairness on every audit axis. Students whose group is unknown are left out."""
    out: dict[str, Any] = {}
    for axis in spec.demographics:
        known = demo[axis.name].notna().to_numpy()
        if demo.loc[known, axis.name].nunique() < 2:
            continue
        result = group_fairness(
            y[known],
            on_track[known],
            demo.loc[known, axis.name],
            axis.name,
            continuous=axis.values is None,
            tolerances=cfg.fairness,
            n_boot=cfg.bootstrap_samples,
            level=cfg.ci_level,
            seed=cfg.random_state,
        )
        result.pop("tolerances")
        out[axis.name] = {**result, "n_unknown": int((~known).sum())}
    return out


# ── Latest cohort held out ────────────────────────────────────────────────────


def cohort_split(
    tables: dict[str, StudentTable], seed: int
) -> tuple[str, list[str], list[str], list[str]]:
    """
    The latest cohort, and the student ids to train on, test on and audit on. One split for
    every prediction point, so a student is never tested at one week and trained on at
    another. Cohort names must sort in time order.
    """
    everyone = pd.concat(
        [t.frame[[PERSON_COLUMN, COHORT_COLUMN, TARGET_COLUMN]] for t in tables.values()]
    )
    rows = everyone[~everyone.index.duplicated()].sort_index()
    cohorts = sorted(rows[COHORT_COLUMN].unique())
    if len(cohorts) < 2:
        raise DatasetError("Holding out the latest cohort needs at least two cohorts")
    latest = rows[rows[COHORT_COLUMN] == cohorts[-1]]
    train = rows[
        (rows[COHORT_COLUMN] != cohorts[-1]) & ~rows[PERSON_COLUMN].isin(latest[PERSON_COLUMN])
    ]
    shuffled = latest.sample(frac=1.0, random_state=seed)
    one_each = shuffled[~shuffled[PERSON_COLUMN].duplicated()].sort_index()
    test, audit = train_test_split(
        one_each.index.to_numpy(),
        test_size=0.5,
        random_state=seed,
        stratify=one_each[TARGET_COLUMN].to_numpy(),
    )
    return str(cohorts[-1]), list(train.index), sorted(test), sorted(audit)


def _holdout_job(
    name: ModelName,
    cfg: Settings,
    spec: DatasetSpec,
    train: tuple[pd.DataFrame, pd.Series],
    test: tuple[pd.DataFrame, pd.Series],
    audit: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit one model at one prediction point; its results and its test predictions."""
    model = build_calibrated_model(name, settings=cfg).fit(*train)
    threshold = decision_threshold(model)
    X, y = test[0], test[1].to_numpy(int)
    p = mastery_proba(model, X)

    def metric_fn(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        return _score(yy, pp, threshold, cfg)

    intervals = bootstrap_intervals(
        y, p, metric_fn, cfg.bootstrap_samples, cfg.ci_level, cfg.random_state
    )
    on_track = mastery_proba(model, audit[0]) >= threshold
    return {
        "threshold": threshold,
        "selection_auc": _selection_auc(model),
        "metrics": metric_fn(y, p),
        "confidence_intervals": {k: list(v) for k, v in intervals.items()},
        "fairness": _fairness(spec, audit[1].to_numpy(int), on_track, audit[2], cfg),
    }, p


def _latest_cohort(
    cfg: Settings, spec: DatasetSpec, tables: dict[str, StudentTable], names: list[ModelName]
) -> dict[str, Any]:
    from joblib import Parallel, delayed

    latest, train_ids, test_ids, audit_ids = cohort_split(tables, cfg.random_state)
    one = single_threaded(cfg)
    parts: dict[str, dict[str, pd.Index]] = {}
    jobs = []
    for key, table in tables.items():
        parts[key] = {
            part: table.frame.index[table.frame.index.isin(ids)]
            for part, ids in (("train", train_ids), ("test", test_ids), ("audit", audit_ids))
        }
        X, y = table.X, table.y
        tr, te, au = (parts[key][part] for part in ("train", "test", "audit"))
        for name in names:
            args = (X.loc[tr], y.loc[tr]), (X.loc[te], y.loc[te])
            audit = X.loc[au], y.loc[au], table.demographics.loc[au]
            jobs.append(((key, name), delayed(_holdout_job)(name, one, spec, *args, audit)))
    results = Parallel(n_jobs=cfg.workers)(job for _, job in jobs)
    done = {k: r for (k, _), r in zip(jobs, results, strict=True)}

    points = []
    for key, table in tables.items():
        ids, y = parts[key], table.y
        models = {n: done[key, n][0] for n in names}
        y_test = y.loc[ids["test"]].to_numpy(int)
        entry: dict[str, Any] = {
            "key": key,
            "label": table.point.label,
            "n_features": len(table.point.features),
            **{f"n_{part}": len(ids[part]) for part in ids},
            "at_risk_rate": float(np.mean(y_test == 0)),
            "at_risk_rate_train": float((y.loc[ids["train"]] == 0).mean()),
            "models": models,
        }
        if pair := _best(names, {n: m["selection_auc"] for n, m in models.items()}):
            g, b = pair
            test = delong_test(y_test, done[key, g][1], done[key, b][1], cfg.ci_level)
            entry["glass_vs_black"] = {"glass_box": g, "black_box": b, **test}
        points.append(entry)
    return {
        "design": f"Trained on earlier cohorts, tested on the latest ({latest}), half of "
        "which is kept for the fairness audit",
        "fairness_on": "audit students",
        "comparison": "DeLong's test on the test students",
        "latest_cohort": latest,
        "points": points,
        "same_students": _same_students(cfg, tables, parts, names, done),
    }


def _same_students(
    cfg: Settings,
    tables: dict[str, StudentTable],
    parts: dict[str, dict[str, pd.Index]],
    names: list[ModelName],
    done: dict[tuple[str, ModelName], tuple[dict[str, Any], np.ndarray]],
) -> dict[str, Any] | None:
    """
    ROC-AUC at every prediction point on the test students present at all of them, so that
    a change is the models' and not the group's. None with a single point.
    """
    keys = list(tables)
    if len(keys) < 2:
        return None
    common = parts[keys[0]]["test"]
    for key in keys[1:]:
        common = common.intersection(parts[key]["test"])
    common = common.sort_values()
    y = tables[keys[0]].y.loc[common].to_numpy(int)
    models: dict[str, Any] = {}
    for name in names:
        p = {
            k: pd.Series(done[k, name][1], index=parts[k]["test"]).loc[common].to_numpy()
            for k in keys
        }
        gain = delong_test(y, p[keys[-1]], p[keys[0]], cfg.ci_level)
        models[name] = {
            "roc_auc": {k: roc_auc(y, p[k]) for k in keys},
            "roc_auc_ci": {k: list(delong_interval(y, p[k], cfg.ci_level)) for k in keys},
            "gain": gain["difference"],
            "gain_ci": [gain["difference_lower"], gain["difference_upper"]],
        }
    return {
        "n": len(common),
        "at_risk_rate": float(np.mean(y == 0)),
        "first": keys[0],
        "last": keys[-1],
        "models": models,
    }


# ── Cross-validation ──────────────────────────────────────────────────────────


def person_folds(
    y: np.ndarray, persons: np.ndarray, folds: int, repeats: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Repeated stratified folds; rows of one person always fall in the same fold."""
    if len(np.unique(persons)) == len(persons):
        cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
        return list(cv.split(y, y))
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for r in range(repeats):
        grouped = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        out.extend(grouped.split(y, y, persons))
    return out


def _fold_job(
    name: ModelName, cfg: Settings, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray
) -> dict[str, Any]:
    model = build_calibrated_model(name, settings=cfg).fit(X.iloc[tr], y[tr])
    threshold = decision_threshold(model)
    p = mastery_proba(model, X.iloc[va])
    return {
        "selection_auc": _selection_auc(model),
        "metrics": _score(y[va], p, threshold, cfg),
        "on_track": p >= threshold,
    }


def _cross_validation(
    cfg: Settings, spec: DatasetSpec, tables: dict[str, StudentTable], names: list[ModelName]
) -> dict[str, Any]:
    from joblib import Parallel, delayed

    one = single_threaded(cfg)
    k, repeats = cfg.cv_folds, cfg.benchmark_repeats
    folds = {
        key: person_folds(
            t.y.to_numpy(int), t.frame[PERSON_COLUMN].to_numpy(), k, repeats, cfg.random_state
        )
        for key, t in tables.items()
    }
    keys = [(p, n, f) for p in tables for n in names for f in range(len(folds[p]))]
    results = Parallel(n_jobs=cfg.workers)(
        delayed(_fold_job)(n, one, tables[p].X, tables[p].y.to_numpy(int), *folds[p][f])
        for p, n, f in keys
    )
    done = dict(zip(keys, results, strict=True))
    ratio = 1.0 / (k - 1)

    points = []
    for key, table in tables.items():
        y, n_folds = table.y.to_numpy(int), len(folds[key])
        models: dict[str, Any] = {}
        for name in names:
            runs = [done[key, name, f] for f in range(n_folds)]
            stats = {
                m: corrected_resampled_test([r["metrics"][m] for r in runs], ratio, cfg.ci_level)
                for m in METRICS
            }
            on_track = np.empty(len(y), dtype=bool)
            for f in range(k):  # the first repeat predicts every student once
                on_track[folds[key][f][1]] = runs[f]["on_track"]
            models[name] = {
                "selection_auc": float(np.mean([r["selection_auc"] for r in runs])),
                "metrics": {m: s["mean"] for m, s in stats.items()},
                "confidence_intervals": {
                    m: [
                        max(0.0, s["lower"]),
                        min(1.0, s["upper"]) if m in UNIT_METRICS else s["upper"],
                    ]
                    for m, s in stats.items()
                },
                "fairness": _fairness(spec, y, on_track, table.demographics, cfg),
            }
        entry: dict[str, Any] = {
            "key": key,
            "label": table.point.label,
            "n_features": len(table.point.features),
            "n_train": round(len(y) * (1 - 1 / k)),
            "n_test": len(y),
            "n_audit": 0,
            "at_risk_rate": float(np.mean(y == 0)),
            "at_risk_rate_train": float(np.mean(y == 0)),
            "models": models,
        }
        pairs = [
            _best(names, {n: done[key, n, f]["selection_auc"] for n in names})
            for f in range(n_folds)
        ]
        found = [p for p in pairs if p is not None]
        if found:
            auc = {
                side: [done[key, pair[i], f]["metrics"]["roc_auc"] for f, pair in enumerate(found)]
                for i, side in enumerate(("glass", "black"))
            }
            t = corrected_resampled_test(
                np.subtract(auc["glass"], auc["black"]).tolist(), ratio, cfg.ci_level
            )
            picked = [Counter(p[i] for p in found) for i in (0, 1)]
            entry["glass_vs_black"] = {
                "glass_box": picked[0].most_common(1)[0][0],
                "black_box": picked[1].most_common(1)[0][0],
                "picked": [dict(sorted(c.items())) for c in picked],
                "auc_a": float(np.mean(auc["glass"])),
                "auc_b": float(np.mean(auc["black"])),
                "difference": t["mean"],
                "difference_lower": t["lower"],
                "difference_upper": t["upper"],
                "p_value": t["p_value"],
            }
        points.append(entry)
    return {
        "design": f"{k}-fold cross-validation repeated {repeats} times",
        "fairness_on": "out-of-fold predictions",
        "comparison": "corrected resampled t-test across the folds, each side's best model "
        "picked again within every fold",
        "points": points,
    }


# ── Every dataset ─────────────────────────────────────────────────────────────


def _describe(spec: DatasetSpec) -> dict[str, Any]:
    return {
        "title": spec.title,
        "summary": spec.summary,
        "at_risk": spec.at_risk,
        "url": spec.url,
        "licence": spec.licence,
        "citation": spec.citation,
        "notes": list(spec.notes),
        "demographics": {d.name: d.label for d in spec.demographics},
        "evaluation": spec.evaluation,
    }


def _run_one(cfg: Settings, adapter: DatasetAdapter, names: list[ModelName]) -> dict[str, Any]:
    spec, folder = adapter.spec, dataset_folder(cfg, adapter)
    try:
        tables = load_tables(adapter, folder)
    except FileNotFoundError:
        how = f"xai-ed fetch {spec.key}" if spec.files else f"put its files in external/{spec.key}"
        logger.info("benchmark_not_downloaded", extra={"dataset": spec.key, "hint": how})
        return {**_describe(spec), "status": "not_downloaded", "how_to_get": how}
    logger.info("benchmark_started", extra={"dataset": spec.key, "models": names})
    run = _latest_cohort if spec.evaluation == "latest_cohort" else _cross_validation
    result = run(cfg, spec, tables, names)
    tested = [p["glass_vs_black"] for p in result["points"] if "glass_vs_black" in p]
    for t, p_holm in zip(tested, holm([t["p_value"] for t in tested]), strict=True):
        t["p_holm"] = p_holm
        t["significant"] = p_holm < 1.0 - cfg.ci_level
    files = sorted(f for f in folder.iterdir() if f.is_file() and not f.name.startswith("."))
    return {
        **_describe(spec),
        "status": "evaluated",
        "files": {f.name: file_sha256(f) for f in files},
        **result,
    }


def benchmark_adapters(cfg: Settings) -> list[DatasetAdapter]:
    """The datasets to benchmark: those asked for, or all but the main pipeline's own."""
    known = adapters(cfg)
    if cfg.benchmark_datasets is None:
        return [a for a in known.values() if a.spec.evaluation != "pipeline"]
    if unknown := [k for k in cfg.benchmark_datasets if k not in known]:
        raise DatasetError(f"Unknown dataset(s) {unknown}; choose from {sorted(known)}")
    return [known[k] for k in cfg.benchmark_datasets if known[k].spec.evaluation != "pipeline"]


def run_benchmarks(cfg: Settings) -> dict[str, Any]:
    names = cast(list[ModelName], list(cfg.benchmark_models or cfg.models))
    return {
        "description": "The models trained and scored on public datasets, with the main "
        "pipeline's hyperparameters, calibration and decision policy.",
        "ci_level": cfg.ci_level,
        "decision_policy": cfg.decision_policy,
        "target_at_risk_recall": cfg.target_at_risk_recall,
        "models": list(names),
        "datasets": {a.key: _run_one(cfg, a, names) for a in benchmark_adapters(cfg)},
    }


# ── Leaderboard ───────────────────────────────────────────────────────────────


def _row(
    name: str, result: dict[str, Any], fairness: dict[str, Any], tolerances: dict[str, float]
) -> dict[str, Any]:
    ci = result.get("confidence_intervals", {})
    verdicts = Counter(verdict({**r, "tolerances": tolerances}) for r in fairness.values())
    return {
        "model": name,
        "glass_box": name in GLASS_BOX_MODELS,
        "metrics": {m: result["metrics"][m] for m in METRICS if m in result["metrics"]},
        "confidence_intervals": {m: ci[m] for m in METRICS if m in ci},
        # On how many audit axes the model passes, fails, or cannot be judged
        "fairness": {k: verdicts[k] for k in ("pass", "undecided", "fail")},
    }


def _board(
    dataset: str, info: dict[str, Any], point: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "title": info["title"],
        "at_risk": info["at_risk"],
        "point": point["key"],
        "label": point["label"],
        "n_train": point["n_train"],
        "n_test": point["n_test"],
        "at_risk_rate": point["at_risk_rate"],
        "at_risk_rate_train": point.get("at_risk_rate_train"),
        "design": info["design"],
        "comparison": info["comparison"],
        "rows": sorted(rows, key=lambda r: -r["metrics"]["roc_auc"]),
        "glass_vs_black": point.get("glass_vs_black"),
    }


def leaderboard(
    metrics: dict[str, Any], fairness: dict[str, Any], benchmarks: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    One board per dataset and prediction point, best ROC-AUC first: the simulated course
    from the main pipeline's own results, then every benchmark that has been run.
    """
    from .datasets import synthetic

    boards = []
    tolerances = fairness.get("tolerances", {})
    models = {n: r for n, r in metrics.items() if n in MODEL_LABELS and "metrics" in r}
    if models:
        audited, split = fairness.get("models", {}), metrics.get("split", {})
        week = metrics.get("evaluation", {}).get("prediction_week")
        info = {
            **_describe(synthetic.SPEC),
            "design": "Stratified split; the fairness audit has its own students",
            "comparison": "DeLong's test on the test students",
        }
        first = next(iter(models.values()))["metrics"]
        point = {
            "key": "window",
            "label": f"End of week {week}" if week else "End of the window",
            "n_train": split.get("n_train"),
            "n_test": split.get("n_test"),
            "at_risk_rate": first["at_risk_rate_test"],
            "glass_vs_black": metrics.get("glass_vs_black"),
        }
        rows = [_row(n, r, audited.get(n, {}), tolerances) for n, r in models.items()]
        boards.append(_board("synthetic", info, point, rows))
    for key, info in benchmarks.get("datasets", {}).items():
        for point in info.get("points", []):
            rows = [_row(n, r, r["fairness"], tolerances) for n, r in point["models"].items()]
            boards.append(_board(key, info, point, rows))
    return boards


def plot_leaderboard(boards: list[dict[str, Any]], path: Path) -> Path:
    """ROC-AUC with its interval for every model, one panel per dataset and point."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Dark blue and orange (Okabe–Ito) stay apart for colour-blind readers; the marker
    # shape carries the same information
    styles = {True: ("#0072B2", "o", "Glass box"), False: ("#D55E00", "s", "Black box")}
    order = [m for m in MODEL_LABELS if any(r["model"] == m for b in boards for r in b["rows"])]
    order.sort(key=lambda m: m not in GLASS_BOX_MODELS)
    width = max(5.0, 2.0 + 1.75 * len(boards))
    fig, axes = plt.subplots(
        1, len(boards), figsize=(width, 0.38 * len(order) + 1.9), sharey=True, squeeze=False
    )
    for ax, board in zip(axes[0], boards, strict=True):
        for row in board["rows"]:
            color, marker, _ = styles[row["glass_box"]]
            y = len(order) - 1 - order.index(row["model"])
            lo, hi = row["confidence_intervals"]["roc_auc"]
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(row["metrics"]["roc_auc"], y, marker, color=color, ms=6, mec="white", mew=0.8)
        ax.set_title(f"{board['title']}\n{board['label']}", fontsize=8)
        ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in reversed(order)])
        ax.tick_params(axis="both", labelsize=8, length=0)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.08)
    fig.supxlabel("ROC-AUC with its confidence interval (each panel has its own scale)", fontsize=9)
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, lw=2, mec="white", label=label)
            for c, m, label in styles.values()
        ],
        loc="upper left",
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
