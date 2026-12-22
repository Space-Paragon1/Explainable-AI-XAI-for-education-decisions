"""
sources.py — Fetching a public dataset, and reading its files.

``fetch`` downloads the files a dataset declares, over HTTPS, and keeps a file only if its
size and SHA-256 are the declared ones. Nothing is downloaded unless a person runs
``xai-ed fetch``: tests, CI and the pipeline never do.

``read_source`` reads one CSV, loose in the dataset's folder or inside the archive as
downloaded (archives are read in place and never unpacked to disk), and checks its
columns before an adapter uses them.
"""

from __future__ import annotations

import hashlib
import io
import logging
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

import pandas as pd

from .base import DatasetError, DatasetSpec, SourceFile, _pandera, validate

logger = logging.getLogger(__name__)

CHUNK = 1 << 20
TIMEOUT_SECONDS = 60


def missing_files(spec: DatasetSpec, folder: Path) -> list[SourceFile]:
    """The declared files that are not in ``folder``."""
    return [f for f in spec.files if not (folder / f.name).is_file()]


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch(
    spec: DatasetSpec,
    folder: Path,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> list[Path]:
    """
    Download the files of ``spec`` into ``folder``. A file already there with the right
    SHA-256 is kept; one that differs is reported and never overwritten. A download is
    written next to its destination and moved into place only once it checks out.
    """
    if not spec.files:
        raise DatasetError(f"{spec.title} declares no files to download")
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in spec.files:
        path = folder / source.name
        paths.append(path)
        if path.exists():
            if _digest(path) != source.sha256:
                raise DatasetError(
                    f"{path} is not the file {spec.title} declares (its SHA-256 differs). "
                    "Move it away and fetch again."
                )
            logger.info("dataset_file_present", extra={"path": str(path)})
            continue
        _download(source, path, opener)
        logger.info("dataset_file_fetched", extra={"path": str(path), "bytes": source.size})
    return paths


def _download(source: SourceFile, path: Path, opener: Callable[..., Any]) -> None:
    if not source.url.startswith("https://"):
        raise DatasetError(f"{source.name}: only https:// sources are downloaded")
    part = path.with_name(path.name + ".part")
    h, size = hashlib.sha256(), 0
    try:
        with opener(source.url, timeout=TIMEOUT_SECONDS) as response, part.open("wb") as out:
            while chunk := response.read(CHUNK):
                size += len(chunk)
                if size > source.size:  # stop early instead of filling the disk
                    break
                h.update(chunk)
                out.write(chunk)
        if size != source.size or h.hexdigest() != source.sha256:
            raise DatasetError(
                f"{source.name} from {source.url} is not the expected file (its size or "
                "SHA-256 differs); it was not kept"
            )
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


# ── Reading ───────────────────────────────────────────────────────────────────


def _open(folder: Path, member: str, archives: tuple[str, ...]) -> IO[bytes]:
    """``member`` loose in ``folder``, or inside ``archives[0]`` (nested in the next, …)."""
    loose = folder / member
    if loose.is_file():
        return loose.open("rb")
    if not archives or not (folder / archives[0]).is_file():
        where = f" or {archives[0]}" if archives else ""
        raise FileNotFoundError(f"No {member}{where} in {folder}")
    try:
        archive = zipfile.ZipFile(folder / archives[0])
        for inner in archives[1:]:
            archive = zipfile.ZipFile(io.BytesIO(archive.read(inner)))
        return archive.open(member)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise DatasetError(f"{folder / archives[0]} does not hold {member}: {exc}") from exc


def read_source(
    folder: Path,
    member: str,
    columns: Mapping[str, Any],
    archives: tuple[str, ...] = (),
    **read_csv: Any,
) -> pd.DataFrame:
    """
    Read ``member`` and check it: ``columns`` maps each column needed to its pandera
    ``Column`` (built with ``column``). Other columns in the file are left out.
    """
    pa = _pandera()
    with _open(folder, member, archives) as handle:
        frame = pd.read_csv(handle, **read_csv)
    frame.columns = [str(c).strip() for c in frame.columns]
    schema = pa.DataFrameSchema(dict(columns), strict="filter", name=member)
    return validate(schema, frame, member)


def column(dtype: Any, *, values: Any = None, low: Any = None, high: Any = None, null=False) -> Any:
    """One column of a source file: its type, and the values or range it may hold."""
    pa = _pandera()
    checks = []
    if values is not None:
        checks.append(pa.Check.isin(list(values)))
    if low is not None:
        checks.append(pa.Check.ge(low))
    if high is not None:
        checks.append(pa.Check.le(high))
    return pa.Column(dtype, checks, nullable=null)
