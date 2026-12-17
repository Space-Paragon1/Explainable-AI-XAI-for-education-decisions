"""
run_all.py — Run the whole XAI-ED pipeline (kept for compatibility).

Equivalent to ``xai-ed run``; see ``xai-ed run --help`` for the options and
``src/xai_ed/pipeline.py`` for the artifacts it writes. ``make all`` runs the same
stages with caching.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from xai_ed.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))
