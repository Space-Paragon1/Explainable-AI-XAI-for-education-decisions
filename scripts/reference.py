"""
reference.py — The reference pages, written from the code so that they cannot disagree with it.

    python scripts/reference.py           # write docs/reference/*.md
    python scripts/reference.py --check   # fail when a page is out of date (a test does this)
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

from fastapi.routing import APIRoute
from pydantic import BaseModel
from pydantic.fields import FieldInfo

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "docs" / "reference"
NOTE = (
    "<!-- Written by scripts/reference.py from the code: change that, then run make reference -->"
)
# What somebody would import, and in which order they would want to read it
MODULES = [
    "groundtruth", "service", "intake", "casework", "narrative", "writer", "counterfactual",
    "conformal", "fairness", "explanation_checks", "datasets", "monitoring", "oversight", "access",
]  # fmt: skip


def _cell(text: Any) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _joined(parts: list[str]) -> str:
    """Notes as sentences, one after the other."""
    said = [p.strip() for p in parts if p.strip()]
    return " ".join(p if p[-1] in ".?!…" or p is said[-1] else f"{p}." for p in said)


# ── The API ───────────────────────────────────────────────────────────────────


def _type(schema: dict[str, Any]) -> str:
    """A JSON schema in a few words."""
    if ref := schema.get("$ref"):
        return str(ref).rsplit("/", 1)[-1]
    if options := schema.get("anyOf"):
        return " or ".join(_type(o) for o in options)
    if values := schema.get("enum"):
        return ", ".join(f"`{v}`" for v in values)
    if "const" in schema:
        return f"`{schema['const']}`"
    kind = str(schema.get("type", "any"))
    if kind == "array":
        return f"list of {_type(schema.get('items', {}))}"
    limits = [
        f"{word} {schema[key]:g}"
        for key, word in (
            ("minimum", "≥"),
            ("exclusiveMinimum", ">"),
            ("maximum", "≤"),
            ("exclusiveMaximum", "<"),
        )
        if key in schema
    ]
    return " ".join([kind, *limits])


def _roles(route: Any) -> str:
    """Who may call it, from the check it depends on."""

    def walk(dependant: Any) -> Iterator[Any]:
        for d in dependant.dependencies:
            yield d.call
            yield from walk(d)

    for call in walk(route.dependant):
        if getattr(call, "__qualname__", "") == "allow.<locals>.check":
            return ", ".join(inspect.getclosurevars(call).nonlocals["roles"])
    return "anybody, without a key"


def _fields(schema: dict[str, Any]) -> list[str]:
    lines = ["| Field | Type | |", "|---|---|---|"]
    needed = schema.get("required", [])
    for name, field in schema.get("properties", {}).items():
        said = [field.get("description", "")]
        if name not in needed and field.get("default") is not None:
            said.append(f"Default `{json.dumps(field['default'])}`.")
        elif name not in needed:
            said.append("Optional.")
        lines.append(f"| `{name}` | {_cell(_type(field))} | {_cell(_joined(said))} |")
    return lines


def api_page() -> str:
    """Every address under /v1, who may call it, and what goes in and comes out."""
    sys.path.insert(0, str(ROOT))
    import app as api

    schema = api.app.openapi()
    parts = [("", api.app), ("", api.v1), ("/v1", api.results), ("/v1", api.students)]
    routes = {
        (prefix + r.path, m): r
        for prefix, router in parts
        for r in router.routes
        if isinstance(r, APIRoute)
        for m in r.methods
    }
    groups: dict[str, list[str]] = {}
    used: set[str] = set()
    for path, methods in schema["paths"].items():
        if path == "/" or not path.startswith(("/v1/", "/healthz", "/readyz", "/metrics")):
            continue
        for method, op in methods.items():
            out = groups.setdefault((op.get("tags") or ["other"])[0], [])
            out += [
                f"### {method.upper()} `{path}`",
                "",
                f"**{op['summary']}.**".replace("?.", "?"),
            ]
            if op.get("description"):
                out += ["", inspect.cleandoc(op["description"])]
            out += ["", f"Who: {_roles(routes[path, method.upper()])}.", ""]
            if op.get("parameters"):
                out += ["| Parameter | Where | Type | |", "|---|---|---|---|"]
                for p in op["parameters"]:
                    s = p.get("schema", {})
                    said = [p.get("description") or s.get("description") or ""]
                    if s.get("default") is not None:
                        said.append(f"Default `{s['default']}`.")
                    what = f"{_cell(_type(s))} | {_cell(_joined(said))}"
                    out.append(f"| `{p['name']}` | {p['in']} | {what} |")
                out.append("")
            for content in op.get("requestBody", {}).get("content", {}).values():
                name = _type(content["schema"])
                used.add(name)
                out += [f"Send: [{name}](#{name.lower()})", ""]
            for status, answer in op["responses"].items():
                for content in answer.get("content", {}).values():
                    name = _type(content.get("schema", {})).removeprefix("list of ")
                    if status.startswith("2") and name in schema["components"]["schemas"]:
                        used.add(name)
                        out += [f"Answer ({status}): [{name}](#{name.lower()})", ""]
    lines = [
        "# API",
        "",
        NOTE,
        "",
        "Send your key as `Authorization: Bearer xai_…`. A key with the role `admin` may call everything. "
        "[Operations](../operations.md#the-api) has the short version, and a running server shows "
        "this list at `/docs`, where you can try it.",
        "",
        "| Status | Meaning |",
        "|---|---|",
        "| 401, 403 | No valid key; a key that does not allow this |",
        "| 404 | No such student, model or result |",
        "| 409 | Somebody was faster, or this has been answered |",
        "| 413, 422 | Too large; a value that cannot be used, and why |",
        "| 429 | Too many requests: wait as long as `Retry-After` says |",
        "",
    ]
    for tag, out in groups.items():
        lines += [f"## {tag.capitalize()}", "", *out]
    lines += ["## What is sent and answered", ""]
    todo, done = sorted(used), set()
    while todo:
        name = todo.pop(0)
        found = schema["components"]["schemas"].get(name)
        if name in done or found is None:
            continue
        done.add(name)
        lines += [f"### {name}", ""]
        if found.get("description"):
            lines += [inspect.cleandoc(found["description"]), ""]
        lines += [*_fields(found), ""]
        text = json.dumps(found)
        todo += [n for n in schema["components"]["schemas"] if f'schemas/{n}"' in text]
    return "\n".join(lines).rstrip() + "\n"


# ── The settings ──────────────────────────────────────────────────────────────


def _value(value: Any) -> str:
    if isinstance(value, Path):
        inside = value.is_relative_to(ROOT)
        return f"`{value.relative_to(ROOT)}` in the project" if inside else f"`{value}`"
    if value is None:
        return "not set"
    if isinstance(value, bool | list | dict | tuple):
        return f"`{json.dumps(value)}`"
    return f"`{value}`"


def _choices(annotation: Any) -> str | None:
    """The words a setting may be, when only some are allowed."""
    for a in (annotation, *get_args(annotation)):
        if get_origin(a) is Literal and all(isinstance(x, str) for x in get_args(a)):
            return ", ".join(f"`{x}`" for x in get_args(a))
    return None


def _rows(name: str, field: FieldInfo, note: str = "", prefix: str = "XAI_ED_") -> Iterator[str]:
    """A setting, or every setting inside it."""
    inner = field.annotation
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        for key, f in inner.model_fields.items():
            yield from _rows(key, f, prefix=f"{prefix}{name.upper()}__")
        return
    said = [note or field.description or ""]
    if words := _choices(inner):
        listed = get_origin(inner) is list or "list[" in str(inner)
        said.append(f"{'Any' if listed else 'One'} of {words}.")
    shown = _value(field.get_default(call_default_factory=True))
    yield f"| `{prefix}{name.upper()}` | {_cell(shown)} | {_cell(_joined(said))} |"


def settings_page() -> str:
    """Every setting with its default, under the comment that explains it in the code."""
    from xai_ed.settings import Settings

    source = (ROOT / "src/xai_ed/settings.py").read_text(encoding="utf-8")
    text = source.splitlines()
    cls = next(
        n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Settings"
    )
    lines = [
        "# Settings",
        "",
        NOTE,
        "",
        "Set them as environment variables, or in a file `.env` in the folder where you start the software; "
        "[`.env.example`](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/"
        'blob/master/.env.example) is a start. Lists are JSON: `XAI_ED_MODELS=\'["logreg", "ebm"]\'`. '
        "`xai-ed config` prints the values in force. The commands take the most used ones as options.",
        "",
    ]
    table = ["| Variable | Default | |", "|---|---|---|"]
    end, open_table = cls.body[0].end_lineno or 0, False
    for node in cls.body[1:]:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            above = [x.strip() for x in text[end : node.lineno - 1] if x.strip()]
            said = " ".join(x.lstrip("# ") for x in above)
            if said:
                heading = len(above) == 1 and len(said) < 45 and said[-1] not in ".?)"
                lines += [""] * bool(lines[-1])
                lines += [f"## {said}" if heading else said, ""]
                open_table = False
            if not open_table:
                lines += table
                open_table = True
            _, _, beside = text[(node.end_lineno or 0) - 1].partition("  # ")
            lines += _rows(node.target.id, Settings.model_fields[node.target.id], beside)
        end = node.end_lineno or 0
    return "\n".join(lines).rstrip() + "\n"


# ── The commands ──────────────────────────────────────────────────────────────


def commands_page() -> str:
    """``xai-ed --help``, for every command at once."""
    from xai_ed.cli import build_parser

    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    common = {o for a in parser._actions for o in a.option_strings}

    def options(p: argparse.ArgumentParser, skip: set[str]) -> list[str]:
        out = []
        for a in p._actions:
            if isinstance(a, argparse._SubParsersAction) or skip & set(a.option_strings):
                continue
            name = ", ".join(a.option_strings) or str(a.metavar or a.dest)
            said = [a.help or ""]
            if a.choices:
                said.append(f"One of {', '.join(f'`{c}`' for c in a.choices)}.")
            if a.default not in (None, argparse.SUPPRESS, False) and "efault" not in (a.help or ""):
                shown = a.default if not isinstance(a.default, list) else ",".join(a.default)
                said.append(f"Default `{shown}`.")
            out.append(f"| `{name}` | {_cell(_joined(said))} |")
        return ["| Option | |", "|---|---|", *out, ""] if out else []

    lines = [
        "# Commands",
        "",
        NOTE,
        "",
        "`xai-ed run` does everything in order; `make all` does the same and skips what is up to date. "
        "These options work with every command:",
        "",
        *options(parser, {"-h"}),
    ]
    helps = {a.dest: a.help for a in commands._choices_actions}
    for name, p in commands.choices.items():
        lines += [f"## xai-ed {name}", "", f"{helps[name]}.".replace("?.", "?"), ""]
        lines += options(p, common | {"-h"})
    return "\n".join(lines).rstrip() + "\n"


# ── The Python package ────────────────────────────────────────────────────────


def python_page() -> str:
    """The functions and classes of the modules somebody would import."""
    lines = [
        "# Python",
        "",
        NOTE,
        "",
        "The modules you are most likely to import. The [tutorial](../tutorials/from-python.md) shows how they "
        "fit together. Before version 1.0, names may still change; the changelog says so when they do.",
        "",
    ]
    for name in MODULES:
        module = importlib.import_module(f"xai_ed.{name}")
        head, _, rest = inspect.cleandoc(module.__doc__ or "").partition("\n\n")
        lines += [f"## xai_ed.{name}", "", _plain(head.partition(" — ")[2] or head), ""]
        for part in rest.split("\n\n")[:1]:
            if part and not part.startswith(" "):
                lines += [_plain(part), ""]
        for key, thing in vars(module).items():
            here = getattr(thing, "__module__", "").startswith(module.__name__)
            if key.startswith("_") or not here or not (doc := inspect.getdoc(thing)):
                continue
            if inspect.isfunction(thing):
                lines += [*_signature(key, thing), "", _first(doc), ""]
            elif inspect.isclass(thing) and not doc.startswith(f"{key}("):
                lines += [f"### {key}", "", _first(doc), ""]
                for m, method in vars(thing).items():
                    if m.startswith("_") or not inspect.isfunction(method):
                        continue
                    if said := inspect.getdoc(method):
                        lines.append(f"- `{m}{_short(method)}`: {_first(said)}")
                if lines[-1]:
                    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _plain(text: str) -> str:
    text = " ".join(text.split()).replace("``", "`")
    return f"{text[:-2]}." if text.endswith("::") else text  # an example followed


def _first(doc: str) -> str:
    return _plain(doc.partition("\n\n")[0])


def _short(f: Any) -> str:
    names = [p for p in inspect.signature(f).parameters if p not in ("self", "cls")]
    return f"({', '.join(names)})"


def _signature(name: str, f: Any) -> list[str]:
    s = inspect.signature(f)
    params = []
    for p in s.parameters.values():
        text = p.name if p.annotation is p.empty else f"{p.name}: {p.annotation}"
        if p.default is not p.empty:
            shown = repr(p.default)
            text += f" = {shown if len(shown) < 40 and ' at 0x' not in shown else '…'}"
        params.append({p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + text)
        if p.kind is p.KEYWORD_ONLY and "*" not in params and not any(x[0] == "*" for x in params):
            params.insert(-1, "*")
    back = "" if s.return_annotation is s.empty else f" -> {s.return_annotation}"
    line = f"{name}({', '.join(params)}){back}"
    if len(line) > 88:
        line = f"{name}(\n" + "".join(f"    {p},\n" for p in params) + f"){back}"
    return [f"### {name}", "", "```python", line, "```"]


WRITERS = {
    "api.md": api_page,
    "settings.md": settings_page,
    "commands.md": commands_page,
    "python.md": python_page,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the reference pages from the code.")
    parser.add_argument("--check", action="store_true", help="Only say whether they are up to date")
    args = parser.parse_args()
    old = []
    for name, write in WRITERS.items():
        path, text = PAGES / name, write()
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        old.append(name)
        if not args.check:
            PAGES.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if args.check and old:
        raise SystemExit(f"Out of date: {', '.join(old)}. Run `make reference`.")
    print(f"{'Written' if old else 'Up to date'}: {', '.join(old or WRITERS)}")


if __name__ == "__main__":
    main()
