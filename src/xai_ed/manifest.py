"""
manifest.py — Provenance for every saved model.

Each ``models/{name}.joblib`` gets a ``models/{name}.manifest.json`` next to it with:

* the git commit (and whether the tree had uncommitted changes),
* the SHA-256 of the training data and of the model file itself,
* the versions of the libraries that produced it,
* the configuration that was used (hyperparameters, seeds, calibration),
* the decision threshold and Platt parameters, and later the test metrics.

``verify_model_file`` recomputes the model file's hash before it is unpickled. A
joblib file can run arbitrary code when loaded, so a file whose hash does not
match its manifest is refused instead of loaded.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .data_loader import file_sha256

MANIFEST_VERSION = 1

# Distributions whose versions are recorded. Missing ones are reported as None.
TRACKED_PACKAGES = (
    "xai-ed",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "shap",
    "xgboost",
    "xgboost-cpu",
    "lightgbm",
    "joblib",
)


class ManifestMismatchError(RuntimeError):
    """A model file does not match the hash recorded in its manifest."""


def manifest_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.name.removesuffix(".joblib") + ".manifest.json")


def git_state(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Commit SHA and dirty flag.

    Without git or a repository (a Docker image, say) the commit comes from
    ``XAI_ED_GIT_COMMIT`` when set, and the dirty flag is unknown (None).
    """

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    sha = run("rev-parse", "HEAD")
    if not sha:
        return {"commit": os.environ.get("XAI_ED_GIT_COMMIT") or None, "dirty": None}
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": sha, "dirty": bool(status) if status is not None else None}


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(
    *,
    model_name: str,
    model_path: Path,
    data_sha256: str | None,
    config: dict[str, Any],
    calibration: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "model": model_name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_file": model_path.name,
        "model_sha256": file_sha256(model_path),
        "data_sha256": data_sha256,
        "git": git_state(),
        "libraries": library_versions(),
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "config": config,
        "calibration": calibration,
        "metrics": metrics,
    }


def write_manifest(manifest: dict[str, Any], model_path: Path) -> Path:
    path = manifest_path(model_path)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return path


def read_manifest(model_path: Path) -> dict[str, Any] | None:
    path = manifest_path(model_path)
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def update_manifest_metrics(model_path: Path, metrics: dict[str, Any]) -> None:
    """Attach test metrics to an existing manifest (the evaluate stage runs after training)."""
    manifest = read_manifest(model_path)
    if manifest is None:
        return
    manifest["metrics"] = metrics
    write_manifest(manifest, model_path)


def verify_model_file(model_path: Path, *, require_manifest: bool = False) -> dict[str, Any] | None:
    """
    Check a model file against its manifest before it is loaded.

    Returns the manifest, or None when there is none and ``require_manifest`` is
    False (models saved before manifests existed). Raises ``ManifestMismatchError``
    when the file's hash differs from the recorded one.
    """
    manifest = read_manifest(model_path)
    if manifest is None:
        if require_manifest:
            raise ManifestMismatchError(f"{model_path} has no manifest; re-run the training stage.")
        return None
    expected = manifest.get("model_sha256")
    actual = file_sha256(model_path)
    if expected != actual:
        raise ManifestMismatchError(
            f"{model_path} does not match its manifest (sha256 {actual[:12]}… != "
            f"{str(expected)[:12]}…). Refusing to load it; re-run the training stage."
        )
    return manifest
