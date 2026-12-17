"""
data_loader.py — Dataset loading and the single source of truth for the train/test split.

``scripts/run_all.py`` creates the split once and writes it to ``outputs/splits.json``
as lists of student IDs. The API, the dashboard, the notebooks and the helper scripts
read that file instead of re-deriving the split themselves.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    FEATURE_COLUMNS,
    ID_COLUMN,
    SPLIT_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)

SPLITS_VERSION = 1


def load_frame(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the full dataset (IDs, features, target, demographics), indexed by student_id.

    Datasets written before ``student_id`` existed get IDs derived from their row
    number, which matches what ``data_gen.make_student_ids`` would have produced.
    """
    df = pd.read_csv(csv_path)

    missing = [c for c in [*FEATURE_COLUMNS, TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    if ID_COLUMN not in df.columns:
        warnings.warn(
            f"{csv_path} has no '{ID_COLUMN}' column; deriving IDs from row order. "
            "Regenerate the dataset with `python -m xai_ed.data_gen` to store them.",
            stacklevel=2,
        )
        from .data_gen import make_student_ids

        df.insert(0, ID_COLUMN, make_student_ids(len(df)))

    df[ID_COLUMN] = df[ID_COLUMN].astype(str)
    if df[ID_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate values in '{ID_COLUMN}'.")
    out = df.set_index(ID_COLUMN, drop=False)
    out.index.name = None  # avoid "both an index level and a column label" ambiguity
    return out


def load_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target, indexed by student_id."""
    df = load_frame(csv_path)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Split:
    train_ids: list[str]
    test_ids: list[str]
    seed: int = SPLIT_SEED
    test_size: float = TEST_SIZE
    data_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": SPLITS_VERSION,
            "seed": self.seed,
            "test_size": self.test_size,
            "data_sha256": self.data_sha256,
            "n_train": len(self.train_ids),
            "n_test": len(self.test_ids),
            "train_ids": list(self.train_ids),
            "test_ids": list(self.test_ids),
        }


def make_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = SPLIT_SEED,
    data_sha256: str | None = None,
) -> Split:
    """Stratified train/test split of student IDs."""
    ids = df[ID_COLUMN].astype(str).to_numpy()
    train_ids, test_ids = train_test_split(
        ids, test_size=test_size, random_state=seed, stratify=df[TARGET_COLUMN]
    )
    return Split(
        train_ids=[str(i) for i in train_ids],
        test_ids=[str(i) for i in test_ids],
        seed=seed,
        test_size=test_size,
        data_sha256=data_sha256,
    )


def save_split(split: Split, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_dict(), indent=2), encoding="utf-8")


def load_split(path: str | Path) -> Split:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Split(
        train_ids=[str(i) for i in data["train_ids"]],
        test_ids=[str(i) for i in data["test_ids"]],
        seed=int(data.get("seed", SPLIT_SEED)),
        test_size=float(data.get("test_size", TEST_SIZE)),
        data_sha256=data.get("data_sha256"),
    )


def load_split_frames(
    csv_path: str | Path, splits_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (train_df, test_df), both indexed by student_id, using the stored split.

    Falls back to re-deriving the split (with a warning) only when the split file
    does not exist yet, so a fresh checkout still works before ``run_all.py``.
    """
    df = load_frame(csv_path)
    splits_path = Path(splits_path)

    if splits_path.exists():
        split = load_split(splits_path)
        if split.data_sha256 and split.data_sha256 != file_sha256(csv_path):
            warnings.warn(
                f"{csv_path} changed since {splits_path} was written. "
                "Re-run scripts/run_all.py so models, splits and explanations match.",
                stacklevel=2,
            )
        unknown = set(split.train_ids + split.test_ids) - set(df.index)
        if unknown:
            raise ValueError(
                f"{len(unknown)} student IDs in {splits_path} are not in {csv_path}. "
                "Re-run scripts/run_all.py."
            )
    else:
        warnings.warn(
            f"{splits_path} not found; re-deriving the split. Run scripts/run_all.py to create it.",
            stacklevel=2,
        )
        split = make_split(df)

    return df.loc[split.train_ids], df.loc[split.test_ids]
