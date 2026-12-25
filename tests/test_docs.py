"""test_docs.py — The documentation points at things that exist, and the paper at real results."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    *ROOT.glob("*.md"),
    *(p for p in (ROOT / "docs").rglob("*.md") if "notebooks" not in p.parts),
]
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _anchors(page: Path) -> set[str]:
    """The addresses GitHub gives a page's headings."""
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    heads = re.findall(r"^#+ (.+)$", text, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in heads}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    for link in LINK.findall(text):
        if re.match(r"[a-z]+:", link):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), f"{link} does not exist"
        if anchor and target.suffix == ".md":
            assert anchor in _anchors(target), f"{link}: no such heading"


def test_the_site_lists_pages_that_exist():
    listed = re.findall(r": (\S+\.md)$", (ROOT / "mkdocs.yml").read_text(), flags=re.M)
    assert len(listed) > 10
    for page in listed:
        assert (ROOT / "docs" / page).exists(), page


def test_the_reference_is_up_to_date():
    sys.path.insert(0, str(ROOT / "scripts"))
    from reference import PAGES as FOLDER
    from reference import WRITERS

    for name, write in WRITERS.items():
        page = (FOLDER / name).read_text(encoding="utf-8")
        assert page == write(), f"{name} is out of date: run `make reference`"
        assert str(ROOT) not in page


def test_the_paper_has_no_number_without_a_source():
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper import render

    with pytest.raises(KeyError):
        render("{{made_up}}", {})
    assert render("{{a}} of {{b}}", {"a": "1", "b": "2"}) == "1 of 2"
    paper = (ROOT / "docs/paper/paper.md").read_text(encoding="utf-8")
    assert "{{" not in paper and "nan" not in paper.lower().split()


def test_the_paper_says_what_the_results_say(request):
    outputs = request.config.getoption("--artifacts")
    if not outputs:
        pytest.skip("needs a full run: pytest --artifacts outputs")
    done = subprocess.run(
        [sys.executable, "scripts/paper.py", "--check", "--outputs", str(Path(outputs).resolve())],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_power_simulation_keeps_its_promises():
    sys.path.insert(0, str(ROOT / "scripts"))
    from study_power import ALPHA, power

    assert power(60, 0.0, studies=1000) < 2.5 * ALPHA  # no effect: hardly ever "found"
    assert power(60, 0.15, studies=300) > power(60, 0.05, studies=300)
