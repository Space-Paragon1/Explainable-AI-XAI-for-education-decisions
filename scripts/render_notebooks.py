"""
render_notebooks.py — Execute the notebooks and save rendered copies for GitHub.

    python scripts/render_notebooks.py                 # notebooks/*.ipynb -> docs/notebooks/
    python scripts/render_notebooks.py --check         # execute only, write nothing

The source notebooks in notebooks/ are committed without outputs (nbstripout);
docs/notebooks/ holds the executed versions, so readers see tables and figures
without running anything. Artifacts come from the settings (XAI_ED_DATA_DIR /
XAI_ED_OUTPUTS_DIR), so run `make all` first.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

# Noise from an optional Jupyter widget package, printed when shap imports tqdm.
_TQDM_WARNING = "TqdmWarning: IProgress not found"


def _local_paths() -> list[tuple[str, str]]:
    """Machine-specific prefixes and what replaces them, most specific first."""
    pairs = [(f"{ROOT}/", ""), (str(ROOT), "."), (f"{sys.prefix}/", "<venv>/")]
    pairs.append((str(Path.home()), "~"))
    return pairs


def _scrub_text(text: str) -> str:
    for local, public in _local_paths():
        text = text.replace(local, public)
    return text


def scrub(nb: nbformat.NotebookNode) -> None:
    """Make outputs publishable: relative paths, no home directory, no widget noise."""
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for out in cell.outputs:
            if out.output_type == "stream":
                lines = out.text.splitlines(keepends=True)
                if out.name == "stderr" and any(_TQDM_WARNING in line for line in lines):
                    # The warning line and the import line Python prints after it
                    i = next(i for i, line in enumerate(lines) if _TQDM_WARNING in line)
                    del lines[i : i + 2]
                out.text = _scrub_text("".join(lines))
                if not out.text:
                    continue
            elif out.output_type in ("execute_result", "display_data"):
                for mime, value in out.data.items():
                    if mime.startswith("text/"):
                        out.data[mime] = _scrub_text(value)
            elif out.output_type == "error":
                out.traceback = [_scrub_text(line) for line in out.traceback]
            kept.append(out)
        cell.outputs = kept


def leaks(nb: nbformat.NotebookNode) -> list[str]:
    """Machine-specific paths still present after scrubbing (should be none)."""
    text = nbformat.writes(nb)
    return [local for local, _ in _local_paths() if local in text]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("notebooks", nargs="*", type=Path, help="Default: notebooks/*.ipynb")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "notebooks")
    parser.add_argument("--check", action="store_true", help="Execute without saving")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per cell")
    args = parser.parse_args(argv)

    paths = args.notebooks or sorted((ROOT / "notebooks").glob("*.ipynb"))
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)

    failures = 0
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        start = time.perf_counter()
        try:
            NotebookClient(
                nb,
                timeout=args.timeout,
                kernel_name="python3",
                resources={"metadata": {"path": str(path.parent)}},
            ).execute()
        except Exception as exc:
            failures += 1
            print(f"FAIL {path.name}: {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - start
        if not args.check:
            # Drop volatile metadata so re-rendering unchanged notebooks gives small diffs
            for cell in nb.cells:
                cell.metadata.pop("execution", None)
            scrub(nb)
            if found := leaks(nb):
                failures += 1
                print(f"FAIL {path.name}: local paths left in outputs: {found}", file=sys.stderr)
                continue
            nbformat.write(nb, args.out / path.name)
        print(f"ok   {path.name} ({elapsed:.0f}s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
