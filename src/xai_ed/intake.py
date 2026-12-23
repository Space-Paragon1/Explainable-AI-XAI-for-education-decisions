"""
intake.py — Read a class list from a CSV file, and say exactly what is wrong with it.

A row is used only when every value in it is one the models know how to read: known columns,
numbers within their range, IDs that are present and unique. Values from records that can be
missing (``MISSING_RECORDS``) may be left empty. Nothing is repaired silently: every row left
out comes back with its line number, column and reason.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import FEATURE_COLUMNS, MISSING_RECORDS
from .privacy import PUBLIC_RANGES

ID_COLUMN = "student_id"
MAX_BYTES = 10_000_000
MAX_ROWS = 50_000
MAX_PROBLEMS = 200
FORMULA = ("=", "+", "-", "@", "\t", "\r")  # what a spreadsheet would run


class IntakeError(ValueError):
    """The file as a whole cannot be used; the message says why."""


@dataclass(frozen=True)
class Intake:
    """The usable students (features indexed by ID) and the problems with the others."""

    students: pd.DataFrame
    problems: list[dict[str, Any]]
    n_rows: int
    ignored_columns: list[str]


def read_students(source: str | Path | bytes) -> Intake:
    """Check a CSV (a path or the file's bytes) row by row."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    if len(raw) > MAX_BYTES:
        raise IntakeError(f"The file is larger than {MAX_BYTES // 1_000_000} MB.")
    try:
        text = raw.decode("utf-8-sig")
        table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise IntakeError("The file is not a UTF-8 CSV table.") from e
    table.columns = [str(c).strip() for c in table.columns]
    absent = [c for c in (ID_COLUMN, *FEATURE_COLUMNS) if c not in table.columns]
    if absent:
        raise IntakeError(f"Missing columns: {', '.join(absent)}.")
    if table.columns.duplicated().any():
        raise IntakeError("Two columns have the same name.")
    if len(table) > MAX_ROWS:
        raise IntakeError(f"More than {MAX_ROWS:,} rows; please split the file.")

    problems: list[dict[str, Any]] = []
    ids = table[ID_COLUMN].str.strip()
    bad = pd.Series(False, index=table.index)

    def report(rows: pd.Series, column: str, problem: str) -> None:
        bad.loc[rows] = True
        for i in table.index[rows]:
            problems.append({"line": int(i) + 2, "column": column, "problem": problem})

    report(ids == "", ID_COLUMN, "no student ID")
    report(ids.str.startswith(FORMULA), ID_COLUMN, "starts like a spreadsheet formula")
    report(ids.duplicated(keep=False) & (ids != ""), ID_COLUMN, "this ID appears more than once")
    values = {}
    for f in FEATURE_COLUMNS:
        cells = table[f].str.strip()
        number = pd.to_numeric(cells, errors="coerce")
        empty = cells == ""
        if f not in MISSING_RECORDS:
            report(empty, f, "may not be empty")
        report(~empty & number.isna(), f, "not a number")
        low, high = PUBLIC_RANGES[f]
        report(~number.isna() & ~number.between(low, high), f, f"outside {low:g} to {high:g}")
        values[f] = number.astype(float)
    students = pd.DataFrame(values)[~bad]
    students.index = pd.Index(ids[~bad], name=ID_COLUMN)
    known = {ID_COLUMN, *FEATURE_COLUMNS}
    problems.sort(key=lambda p: (p["line"], p["column"]))
    return Intake(
        students=students,
        problems=problems[:MAX_PROBLEMS],
        n_rows=len(table),
        ignored_columns=[c for c in table.columns if c not in known],
    )


def safe_csv(df: pd.DataFrame, **kwargs: Any) -> str:
    """CSV text in which no cell can run as a formula when opened in a spreadsheet."""

    def quote(v: Any) -> Any:
        return "'" + v if isinstance(v, str) and v.startswith(FORMULA) else v

    return str(df.map(quote).to_csv(**kwargs))
