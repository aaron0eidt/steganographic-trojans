"""The package's parts and who may import whom. ``workflows`` may import any part and no part imports it; a package's
``__init__`` imports nothing; a script imports what the part of its folder (``scripts/<part>/``) may, and a diagnostic
(``scripts/checks/``) may import any part. Every import counts, also inside functions and under ``TYPE_CHECKING``. The
files are parsed, never imported."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from conftest import ROOT

PARTS = ("core", "data", "training", "attack", "probing", "utility", "defense", "evaluation", "analysis", "workflows")
ALLOWED: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "data": frozenset({"core", "data"}),
    "training": frozenset({"core", "training"}),
    "attack": frozenset({"core", "data", "training", "attack"}),
    "probing": frozenset({"core", "data", "probing"}),
    "utility": frozenset({"core", "data", "utility"}),
    "defense": frozenset({"core", "data", "training", "probing", "utility", "defense"}),
    "evaluation": frozenset({"core", "data", "attack", "probing", "utility", "defense", "evaluation"}),
    "analysis": frozenset({"core", "data", "attack", "evaluation", "analysis"}),
    "workflows": frozenset(PARTS),
}
"""Part -> the parts it may import."""
FOLDERS: dict[str, frozenset[str]] = {**ALLOWED, "checks": frozenset(PARTS)}
"""``scripts/<folder>/`` -> the parts its scripts may import."""

SOURCES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "stegleak").rglob("*.py"))
SCRIPTS = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").rglob("*.py"))


def imported_parts(path: Path) -> set[str]:
    """The parts of ``stegleak`` that ``path`` imports (``stegleak`` itself: ``core``)."""
    parts = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        else:
            continue
        for name in names:
            if name == "stegleak":
                parts.add("core")
            elif name.startswith("stegleak."):
                parts.add(name.split(".")[1])
    return parts


def part_of(source: str) -> str:
    """``src/stegleak/<part>/...`` -> part; the package's own ``__init__`` and top-level modules count as ``core``."""
    rel = Path(source).relative_to("src/stegleak").parts
    return rel[0] if len(rel) > 1 else "core"


@pytest.mark.parametrize("source", SOURCES)
def test_modules_import_only_what_their_part_may(source):
    part = part_of(source)
    assert part in ALLOWED, f"{source}: not in a part ({', '.join(PARTS)})"
    bad = imported_parts(ROOT / source) - ALLOWED[part]
    assert not bad, f"{source} ({part}) imports {sorted(bad)}"


@pytest.mark.parametrize("source", [s for s in SOURCES if s.endswith("__init__.py")])
def test_package_inits_import_nothing(source):
    tree = ast.parse((ROOT / source).read_text())
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))], source


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_import_only_what_their_folder_may(script):
    folder = Path(script).parts[1]
    assert folder in FOLDERS, f"{script}: scripts live in a part's folder or in checks ({', '.join(FOLDERS)})"
    bad = imported_parts(ROOT / script) - FOLDERS[folder]
    assert not bad, f"{script} ({folder}) imports {sorted(bad)}"


def test_nothing_but_workflows_imports_workflows():
    users = [p for p in SOURCES + SCRIPTS if "workflows" in imported_parts(ROOT / p)
             and not p.startswith(("src/stegleak/workflows/", "scripts/workflows/", "scripts/checks/"))]
    assert not users, users
