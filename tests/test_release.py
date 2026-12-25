"""test_release.py — No release while the files disagree about the version."""

import re
import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from release import ReleaseError, check, prepare, section, versions  # noqa: E402

FILES = ("pyproject.toml", "uv.lock", "CITATION.cff", "CHANGELOG.md")


@pytest.fixture()
def copy(tmp_path):
    """The real files, with changes that wait for a release."""
    for name in FILES:
        shutil.copy(ROOT / name, tmp_path / name)
    log = tmp_path / "CHANGELOG.md"
    head = "# Changes\n\n## Unreleased\n\n**Added**\n- Something new.\n\n"
    log.write_text(head + "## 0.2.0\n\n- The first.\n", encoding="utf-8")
    text = re.sub(r'^version = ".+"$', 'version = "0.2.0"', (tmp_path / FILES[0]).read_text(), flags=re.M)  # fmt: skip
    (tmp_path / FILES[0]).write_text(text)
    return tmp_path


def test_the_version_is_written_everywhere(copy):
    with pytest.raises(ReleaseError, match="do not agree"):
        check(copy)
    before = {name: (copy / name).read_text() for name in FILES}
    prepare("0.3.0", copy, date(2027, 1, 5))
    assert check(copy) == "0.3.0" and set(versions(copy).values()) == {"0.3.0"}
    assert "date-released: 2027-01-05\n" in (copy / "CITATION.cff").read_text()
    assert section(copy, "## 0.3.0") == "**Added**\n- Something new."
    assert "## 0.3.0 (2027-01-05)" in (copy / "CHANGELOG.md").read_text()
    # One line of each file, and no dependency's version by mistake
    for name in ("pyproject.toml", "uv.lock"):
        old, new = before[name].splitlines(), (copy / name).read_text().splitlines()
        assert sum(a != b for a, b in zip(old, new, strict=True)) == 1
    # A second release replaces the date instead of adding one
    log = copy / "CHANGELOG.md"
    log.write_text(log.read_text().replace("## Unreleased\n", "## Unreleased\n\n- More.\n"))
    with pytest.raises(ReleaseError, match="Unreleased"):
        check(copy)
    prepare("1.0.0", copy, date(2027, 6, 1))
    cited = (copy / "CITATION.cff").read_text()
    assert cited.count("version: ") == 2 and cited.count("date-released") == 1  # cff-version, too
    assert cited.startswith("cff-version: 1.2.0") and "1.0.0" in cited and "0.3.0" not in cited


@pytest.mark.parametrize(
    "new,why", [("1.0", "not a version"), ("v1.0.0", "not a version"), ("0.2.0", "not after"), ("0.1.9", "not after")]
)  # fmt: skip
def test_a_version_that_cannot_be(copy, new, why):
    before = {name: (copy / name).read_text() for name in FILES}
    with pytest.raises(ReleaseError, match=why):
        prepare(new, copy)
    assert before == {name: (copy / name).read_text() for name in FILES}


def test_nothing_new_is_no_release(copy):
    log = copy / "CHANGELOG.md"
    log.write_text(log.read_text().replace("**Added**\n- Something new.\n\n", ""))
    with pytest.raises(ReleaseError, match="nothing under"):
        prepare("0.3.0", copy)


def test_the_package_page_works_on_its_own():
    """It is shown on another site: no link into this repository's folders, and code that runs."""
    page = (ROOT / "docs" / "package.md").read_text(encoding="utf-8")
    assert all(link.startswith("https://") for link in re.findall(r"\]\(([^)]+)\)", page))
    from try_package import example

    exec(compile(example(), "docs/package.md", "exec"), {})
