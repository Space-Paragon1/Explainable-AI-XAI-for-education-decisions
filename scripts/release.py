"""
release.py — Everything that names the version agrees, or there is no release.

    python scripts/release.py prepare 1.0.0      # write the version everywhere, date the changes
    python scripts/release.py check              # do they all agree?
    python scripts/release.py notes              # the changes of this version, for the release page

``prepare`` only edits files. What to do next is in docs/releasing.md.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"\d+\.\d+\.\d+")
UNRELEASED = "## Unreleased"


class ReleaseError(SystemExit):
    """Why there can be no release."""


def _find(root: Path, name: str, pattern: str) -> str | None:
    found = re.search(pattern, (root / name).read_text(encoding="utf-8"), flags=re.M)
    return found.group(1) if found else None


def versions(root: Path = ROOT) -> dict[str, str | None]:
    """The version each file names; None where there is none."""
    return {
        "pyproject.toml": _find(root, "pyproject.toml", r'^version = "(.+)"$'),
        "uv.lock": _find(root, "uv.lock", r'^name = "xai-ed"\nversion = "(.+)"$'),
        "CITATION.cff": _find(root, "CITATION.cff", r"^version: (.+)$"),
        "CHANGELOG.md": _find(root, "CHANGELOG.md", r"^## (\d+\.\d+\.\d+)"),
    }


def section(root: Path, heading: str) -> str:
    """The text under a heading of the changelog that starts with ``heading``."""
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    found = re.search(rf"^{re.escape(heading)}\b.*?\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    return found.group(1).strip() if found else ""


def check(root: Path = ROOT) -> str:
    """The version, when every file names the same one and nothing unreleased is left over."""
    named = versions(root)
    if len(set(named.values())) != 1 or None in named.values():
        listed = ", ".join(f"{k}: {v or 'none'}" for k, v in named.items())
        raise ReleaseError(f"These do not agree: {listed}. Run `release.py prepare VERSION`.")
    if section(root, UNRELEASED):
        raise ReleaseError("CHANGELOG.md has changes under “Unreleased”.")
    version = str(named["pyproject.toml"])
    if not section(root, f"## {version}"):
        raise ReleaseError(f"CHANGELOG.md says nothing about {version}.")
    return version


def _number(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in version.split("."))


def prepare(new: str, root: Path = ROOT, today: date | None = None) -> None:
    """Write the version into every file, and give the unreleased changes that heading."""
    if not VERSION.fullmatch(new):
        raise ReleaseError(f"{new!r} is not a version like 1.0.0.")
    old = str(versions(root)["pyproject.toml"])
    if _number(new) <= _number(old):
        raise ReleaseError(f"{new} is not after {old}.")
    if not section(root, UNRELEASED):
        raise ReleaseError("CHANGELOG.md has nothing under “Unreleased” to release.")
    day = (today or date.today()).isoformat()

    def write(name: str, pattern: str, text: str) -> None:
        path = root / name
        changed, n = re.subn(
            pattern, lambda _: text, path.read_text(encoding="utf-8"), count=1, flags=re.M
        )
        if not n:
            raise ReleaseError(f"{name} is not as expected: nothing was found to change.")
        path.write_text(changed, encoding="utf-8")

    write("pyproject.toml", r'^version = ".+"$', f'version = "{new}"')
    write("uv.lock", r'^name = "xai-ed"\nversion = ".+"$', f'name = "xai-ed"\nversion = "{new}"')
    write("CHANGELOG.md", rf"^{UNRELEASED}$", f"{UNRELEASED}\n\n## {new} ({day})")
    cited = root / "CITATION.cff"
    rest = re.sub(r"^(version|date-released): .*\n", "", cited.read_text("utf-8"), flags=re.M)
    cited.write_text(
        re.sub(r"^(type: .*\n)", rf"\g<1>version: {new}\ndate-released: {day}\n", rest, flags=re.M),
        encoding="utf-8",
    )
    check(root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a release, or check that one is ready.")
    parser.add_argument("action", choices=("prepare", "check", "notes"))
    parser.add_argument("version", nargs="?", help="prepare: the new version")
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.version:
            raise ReleaseError("Which version? For example: release.py prepare 1.0.0")
        prepare(args.version)
        print(f"Ready to be read over: git diff. Next: docs/releasing.md, {args.version}.")
    elif args.action == "check":
        print(check())
    else:
        print(section(ROOT, f"## {check()}"))


if __name__ == "__main__":
    sys.exit(main())
