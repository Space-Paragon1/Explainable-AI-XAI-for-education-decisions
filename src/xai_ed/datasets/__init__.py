"""
datasets — The data XAI-ED can be run on, behind one interface.

    synthetic      the simulated course of the main pipeline
    oulad          Open University Learning Analytics Dataset, weeks 2, 4 and 8
    uci_student    UCI Student Performance (Portuguese classes)

An institution adds its own by writing a ``DatasetAdapter`` (what the data contains, and a
function that reads it) and naming it in the settings:

    XAI_ED_DATASET_ADAPTERS='["my_college.records:ADAPTER"]'

See ``docs/datasets.md``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

from . import oulad, synthetic, uci_student
from .base import (
    COHORT_COLUMN,
    PERSON_COLUMN,
    DatasetAdapter,
    DatasetError,
    DatasetSpec,
    Demographic,
    Feature,
    PredictionPoint,
    SourceFile,
    StudentTable,
    check_table,
    pandera_available,
    table_schema,
)
from .sources import column, fetch, missing_files, read_source

if TYPE_CHECKING:
    from ..settings import Settings

__all__ = [
    "BUILT_IN",
    "COHORT_COLUMN",
    "PERSON_COLUMN",
    "DatasetAdapter",
    "DatasetError",
    "DatasetSpec",
    "Demographic",
    "Feature",
    "PredictionPoint",
    "SourceFile",
    "StudentTable",
    "adapters",
    "check_table",
    "column",
    "dataset_folder",
    "fetch",
    "load_tables",
    "missing_files",
    "pandera_available",
    "read_source",
    "table_schema",
]

BUILT_IN: tuple[DatasetAdapter, ...] = (synthetic.ADAPTER, oulad.ADAPTER, uci_student.ADAPTER)


def adapters(cfg: Settings) -> dict[str, DatasetAdapter]:
    """The built-in datasets and those named in ``cfg.dataset_adapters``, by key."""
    out = {a.key: a for a in BUILT_IN}
    for path in cfg.dataset_adapters:
        module, _, name = path.partition(":")
        try:
            adapter = getattr(importlib.import_module(module), name or "ADAPTER")
        except (ImportError, AttributeError) as exc:
            raise DatasetError(f"Cannot load the dataset adapter {path!r}: {exc}") from exc
        if not isinstance(adapter, DatasetAdapter):
            raise DatasetError(f"{path!r} is a {type(adapter).__name__}, not a DatasetAdapter")
        if adapter.key in out:
            raise DatasetError(f"{path!r}: there is already a dataset called {adapter.key!r}")
        out[adapter.key] = adapter
    return out


def dataset_folder(cfg: Settings, adapter: DatasetAdapter) -> Path:
    """Where the files of a dataset live: the data folder, or its place in ``external/``."""
    if adapter.spec.evaluation == "pipeline":
        return cfg.data_dir
    return cfg.external_dir / adapter.key


def load_tables(adapter: DatasetAdapter, folder: Path) -> dict[str, StudentTable]:
    """Read a dataset and check every table against its spec; keyed by prediction point."""
    spec = adapter.spec
    frames = adapter.read(folder)
    expected = [p.key for p in spec.points]
    if set(frames) != set(expected):
        raise DatasetError(
            f"{spec.title}: read() returned tables for {sorted(frames)}, "
            f"but the prediction points are {expected}"
        )
    return {p.key: check_table(spec, p, frames[p.key]) for p in spec.points}
