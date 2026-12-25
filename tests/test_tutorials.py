"""test_tutorials.py — Whoever follows a tutorial gets what it says."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "tutorials"


def blocks(page: str, language: str) -> list[str]:
    text = (FOLDER / page).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.M | re.S)


@pytest.fixture()
def trained(quality_run, tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_ED_DATA_DIR", str(quality_run.settings.data_dir))
    monkeypatch.setenv("XAI_ED_OUTPUTS_DIR", str(quality_run.settings.outputs_dir))
    monkeypatch.chdir(tmp_path)


def run(page: str) -> None:
    exec(compile("\n".join(blocks(page, "python")), page, "exec"), {"__name__": page})


def test_your_class_list(trained, capsys):
    Path("class.csv").write_text(blocks("your-class-list.md", "csv")[0], encoding="utf-8")
    run("your-class-list.md")
    said = capsys.readouterr().out
    assert said.startswith(blocks("your-class-list.md", "text")[0])
    assert [line[:4] for line in said.splitlines()[2:]] == ["A01:", "A02:", "A03:"]


def test_from_python(trained, capsys):
    run("from-python.md")
    said = capsys.readouterr().out
    assert said.count("lowers the estimate by") == 3
    assert "For the advisor:" in said and "For the student:" in said and "estimated 0." in said


def test_the_commands_exist():
    """Every make target and every xai-ed command that a tutorial tells you to type."""
    from xai_ed.cli import build_parser

    targets = set(re.findall(r"^([a-z-]+):", (ROOT / "Makefile").read_text(), flags=re.M))
    commands = build_parser()._subparsers._group_actions[0].choices
    for page in FOLDER.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        assert set(re.findall(r"\bmake ([a-z-]+)", text)) <= targets, page.name
        assert set(re.findall(r"\bxai-ed ([a-z]+)", "\n".join(blocks(page.name, "bash")))) <= set(
            commands
        ), page.name
