"""
base.py — What a dataset must declare, and the checks every dataset passes.

A dataset is an adapter: a ``DatasetSpec`` that says what it contains, and a ``read``
function that turns the source files into one table per prediction point. Everything
else (validation, splitting, training, calibration, the leaderboard, group fairness) is
shared, so a new institution writes those two things and nothing more; see
``docs/datasets.md``.

The table has one row per student and:

* ``student_id``: unique per row;
* ``mastery``: 1 = on track, 0 = at risk;
* the features known at that prediction point, all numeric, missing values as NaN where
  the feature allows them;
* the demographic columns, used to audit the models and never to train them;
* optionally ``person_id``, when one person can appear in several rows (two courses), and
  ``cohort``, when the evaluation trains on earlier cohorts and tests on the latest.

The checks are pandera schemas built from the spec. They report every problem at once,
with the column and an example, as a ``DatasetError``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..config import ID_COLUMN, TARGET_COLUMN

PERSON_COLUMN = "person_id"
COHORT_COLUMN = "cohort"

# How the leaderboard scores a dataset:
# pipeline          the main pipeline's own test set (the simulated students)
# latest_cohort     train on earlier cohorts, test on the latest one, half of it kept for
#                   the fairness audit
# cross_validation  repeated stratified folds, for datasets too small for one test set
Evaluation = Literal["pipeline", "latest_cohort", "cross_validation"]


class DatasetError(ValueError):
    """A dataset that does not match its declared format."""


@dataclass(frozen=True)
class Feature:
    """One model input: numeric, with the range it must stay in."""

    name: str
    label: str
    description: str
    minimum: float | None = None
    maximum: float | None = None
    nullable: bool = False
    # The label of the one fact that several columns spell out together, such as "Course"
    # for one yes/no column per course. Explanations are checked with them as one reason.
    part_of: str | None = None


@dataclass(frozen=True)
class Demographic:
    """One audit axis. ``values`` are its groups; None for a number, cut into thirds."""

    name: str
    label: str
    values: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PredictionPoint:
    """A moment at which a prediction is made, and the features known by then."""

    key: str
    label: str
    features: tuple[str, ...]


@dataclass(frozen=True)
class SourceFile:
    """A file ``xai-ed fetch`` downloads, checked against its SHA-256."""

    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    summary: str
    at_risk: str  # what "at risk" means here, in words
    features: tuple[Feature, ...]
    demographics: tuple[Demographic, ...]
    points: tuple[PredictionPoint, ...]
    evaluation: Evaluation
    url: str = ""
    licence: str = ""
    citation: str = ""
    files: tuple[SourceFile, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = [f.name for f in self.features]
        demographics = [d.name for d in self.demographics]
        reserved = {ID_COLUMN, TARGET_COLUMN, PERSON_COLUMN, COHORT_COLUMN}
        if len(set(names)) != len(names):
            raise DatasetError(f"{self.key}: duplicate feature names")
        if named := {f.part_of for f in self.features if f.part_of} & set(names):
            raise DatasetError(f"{self.key}: {sorted(named)} is itself a feature")
        if both := set(names) & set(demographics):
            raise DatasetError(
                f"{self.key}: {sorted(both)} declared both as features and as demographics; "
                "demographics are for auditing the models, never for training them"
            )
        if clash := reserved & {*names, *demographics}:
            raise DatasetError(f"{self.key}: {sorted(clash)} are reserved column names")
        if not self.points:
            raise DatasetError(f"{self.key}: declare at least one prediction point")
        for point in self.points:
            if unknown := set(point.features) - set(names):
                raise DatasetError(
                    f"{self.key}, {point.key}: undeclared features {sorted(unknown)}"
                )

    def joint(self, columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """The columns among ``columns`` that belong together, by what they are part of."""
        out: dict[str, tuple[str, ...]] = {}
        for f in self.features:
            if f.part_of is not None and f.name in columns:
                out[f.part_of] = (*out.get(f.part_of, ()), f.name)
        return out

    def point(self, key: str) -> PredictionPoint:
        for p in self.points:
            if p.key == key:
                return p
        raise KeyError(f"{self.key} has no prediction point {key!r}")


@dataclass(frozen=True)
class DatasetAdapter:
    """
    A dataset that can be plugged in: its spec, and ``read``, which takes the folder
    holding the source files and returns one table per prediction point, keyed by the
    point's key.
    """

    spec: DatasetSpec
    read: Callable[[Path], Mapping[str, pd.DataFrame]]

    @property
    def key(self) -> str:
        return self.spec.key


@dataclass(frozen=True)
class StudentTable:
    """A validated table at one prediction point, indexed by ``student_id``."""

    spec: DatasetSpec
    point: PredictionPoint
    frame: pd.DataFrame = field(repr=False)

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[list(self.point.features)]

    @property
    def y(self) -> pd.Series:
        return self.frame[TARGET_COLUMN].astype(int)

    @property
    def demographics(self) -> pd.DataFrame:
        return self.frame[[d.name for d in self.spec.demographics]]


# ── Schemas ───────────────────────────────────────────────────────────────────


def _pandera() -> Any:
    try:
        import pandera.pandas as pa
    except ImportError as exc:
        raise RuntimeError(
            "Checking a dataset needs pandera: pip install 'xai-ed[datasets]'"
        ) from exc
    return pa


def pandera_available() -> bool:
    try:
        _pandera()
    except RuntimeError:
        return False
    return True


def table_schema(spec: DatasetSpec, point: PredictionPoint) -> Any:
    """The pandera schema of ``spec``'s table at ``point``: exactly these columns."""
    pa = _pandera()
    by_name = {f.name: f for f in spec.features}
    columns: dict[str, Any] = {
        ID_COLUMN: pa.Column(str, unique=True),
        TARGET_COLUMN: pa.Column(int, pa.Check.isin([0, 1])),
        PERSON_COLUMN: pa.Column(str, required=False),
        COHORT_COLUMN: pa.Column(str, required=spec.evaluation == "latest_cohort"),
    }
    for name in point.features:
        f = by_name[name]
        checks = [pa.Check(lambda s: np.isfinite(s), name="finite")]
        if f.minimum is not None:
            checks.append(pa.Check.ge(f.minimum))
        if f.maximum is not None:
            checks.append(pa.Check.le(f.maximum))
        columns[name] = pa.Column(float, checks, nullable=f.nullable)
    for d in spec.demographics:
        if d.values is None:
            columns[d.name] = pa.Column(float, nullable=True)
        else:
            columns[d.name] = pa.Column(str, pa.Check.isin(d.values), nullable=True)
    return pa.DataFrameSchema(columns, strict=True, name=f"{spec.key}: {point.label}")


def validate(schema: Any, frame: pd.DataFrame, what: str) -> pd.DataFrame:
    """``schema.validate``, with every problem in one readable ``DatasetError``."""
    from pandera.errors import SchemaErrors

    try:
        checked: pd.DataFrame = schema.validate(frame, lazy=True)
        return checked
    except SchemaErrors as exc:
        cases = exc.failure_cases
        problems = []
        for (column, check), rows in cases.groupby(["column", "check"], dropna=False, sort=False):
            example = rows["failure_case"].iloc[0]
            where = f"column '{column}'" if isinstance(column, str) and column else "the table"
            times = f", {len(rows)} times" if len(rows) > 1 else ""
            problems.append(f"{where} fails {check} (for example {example!r}{times})")
        raise DatasetError(f"{what} is not in the expected format: " + "; ".join(problems)) from exc


def check_table(spec: DatasetSpec, point: PredictionPoint, frame: pd.DataFrame) -> StudentTable:
    """
    Validate one table and return it indexed by ``student_id``, with columns in the
    spec's order. Integers are accepted where a number is expected; anything else must
    already have the declared type.
    """
    df = frame.reset_index(drop=True).copy()
    numeric = [*point.features, *(d.name for d in spec.demographics if d.values is None)]
    for name in numeric:
        if name in df and pd.api.types.is_numeric_dtype(df[name]):
            df[name] = df[name].astype(float)
    if TARGET_COLUMN in df and pd.api.types.is_bool_dtype(df[TARGET_COLUMN]):
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    what = f"{spec.title}, {point.label}"
    df = validate(table_schema(spec, point), df, what)
    if df[TARGET_COLUMN].nunique() < 2:
        raise DatasetError(f"{what} needs students of both outcomes")
    if PERSON_COLUMN not in df:
        df[PERSON_COLUMN] = df[ID_COLUMN]
    front = [ID_COLUMN, PERSON_COLUMN, *([COHORT_COLUMN] if COHORT_COLUMN in df else [])]
    order = [*front, *point.features, *(d.name for d in spec.demographics), TARGET_COLUMN]
    out = df[order].set_index(ID_COLUMN, drop=False)
    out.index.name = None
    return StudentTable(spec=spec, point=point, frame=out)
