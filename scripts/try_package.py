"""
try_package.py — Does the built package work for somebody who has only that?

    python scripts/try_package.py dist           # installs dist/*.whl in an empty environment

The tests run from a checkout, where a file missing from the package goes unnoticed. This runs
the example of the package's page and a small pipeline in an empty folder, outside the checkout.
Needs uv, and downloads the dependencies unless uv has them already.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [
    ["data", "--n", "300"],
    ["train", "--models", "logreg,scorecard"],
    ["fairness", "--models", "logreg,scorecard"],
]


def example() -> str:
    """The Python on the package's page."""
    page = (ROOT / "docs" / "package.md").read_text(encoding="utf-8")
    return "\n".join(re.findall(r"```python\n(.*?)```", page, flags=re.S))


def attempt(python: Path, folder: Path) -> None:
    """Everything a new user would do first. Raises when a step fails."""

    def run(*args: str) -> str:
        done = subprocess.run([str(python), *args], cwd=folder, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"{' '.join(args)[:200]}\n{done.stdout}\n{done.stderr}")
        return done.stdout

    where = run("-c", "import xai_ed; print(xai_ed.__file__)").strip()
    if Path(where).is_relative_to(ROOT):
        raise SystemExit(f"This tried the checkout ({where}), not the package.")
    print(f"Example of the page:\n{run('-c', example()).strip()}")
    for command in COMMANDS:
        run("-m", "xai_ed.cli", "--log-level", "WARNING", *command)
        print(f"xai-ed {' '.join(command)}: fine")
    if not (folder / "outputs" / "metrics" / "fairness.json").exists():
        raise SystemExit("The pipeline wrote its results somewhere else.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the built package in an empty environment.")
    parser.add_argument("dist", type=Path, help="The folder with the wheel")
    parser.add_argument("--python", default=f"{sys.version_info[0]}.{sys.version_info[1]}")
    args = parser.parse_args()
    wheels = sorted(args.dist.resolve().glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"{args.dist} should hold one wheel, not {len(wheels)}.")
    with tempfile.TemporaryDirectory() as tmp:
        folder, env = Path(tmp).resolve(), Path(tmp).resolve() / "env"
        subprocess.run(["uv", "venv", "-q", "--python", args.python, str(env)], check=True)
        python = env / "bin" / "python"
        install = ["uv", "pip", "install", "-q", "--python", str(python), str(wheels[0])]
        subprocess.run(install, check=True)
        attempt(python, folder)


if __name__ == "__main__":
    main()
