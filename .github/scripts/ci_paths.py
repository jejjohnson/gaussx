"""Sort repository paths into change classes, and packages into their consumers.

The classes decide what a pull request runs (rules R2 and R3 of the stack's
testing strategy). Standard library only: ``ci.py`` runs it in its own
environment and ``ci_tiers.py`` inside pytest.

Synced from pypackage_template; change it there.
"""

from __future__ import annotations

import re
import tomllib
from fnmatch import fnmatch
from pathlib import Path
from typing import Any


CLASSES = ("meta", "docs", "source", "everything")

EVERYTHING = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "conftest.py",
    "tests/conftest.py",
    ".gitmodules",
    ".github/actions/*",
    ".github/scripts/ci*.py",
    ".github/workflows/ci.yml",
    ".github/workflows/environments.yml",
    ".github/workflows/full-tests.yml",
    ".github/workflows/stack-top.yml",
)
META = (
    ".github/*",
    ".claude-plugin/*",
    "LICENSE*",
    ".gitignore",
    ".gitattributes",
    ".env.example",
    ".pre-commit-config.yaml",
    ".release-please-manifest.json",
    "release-please-config.json",
)
DOCS = (
    ".github/instructions/*",
    ".github/copilot-instructions.md",
    "docs/*",
    "notebooks/*",
    "plugins/*",
    ".claude/*",
    "*.md",
    "*.ipynb",
    "*.bib",
    "myst.yml",
    "mkdocs.yml",
    "CITATION.cff",
)
SOURCE = ("src/*", "tests/*", "scripts/*", "examples/*", "benchmarks/*", "packages/*")


def load_pyproject(root: Path) -> dict[str, Any]:
    """Parse ``pyproject.toml`` under ``root``."""
    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))


def ci_table(pyproject: dict[str, Any]) -> dict[str, Any]:
    """The repository's declared differences, ``[tool.geostack.ci]`` (rule C5)."""
    return pyproject.get("tool", {}).get("geostack", {}).get("ci", {})


def _match(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    return any(fnmatch(path, pattern) for pattern in patterns)


def classify(path: str, table: dict[str, Any] | None = None) -> str:
    """The change class of one repo-relative path.

    ``[tool.geostack.ci.paths]`` may list extra patterns per class; they win
    over the defaults. A path that nothing matches is ``everything``, so a new
    kind of file runs too many tests and never too few.
    """
    declared = (table or {}).get("paths", {})
    for name in CLASSES:
        if _match(path, declared.get(name, [])):
            return name
    if _match(path, EVERYTHING):
        return "everything"
    if path.startswith(".github/") and _match(path, DOCS[:2]):
        return "docs"
    if _match(path, META):
        return "meta"
    # a README inside a test or source tree is an input of that code
    if re.match(r"(packages/[^/]+/)?(src|tests)/", path):
        return "source"
    if re.match(r"packages/[^/]+/(docs|notebooks)/", path) or _match(path, DOCS):
        return "docs"
    if _match(path, SOURCE):
        return "source"
    return "everything"


def package_of(path: str) -> str | None:
    """``p`` for a path under ``packages/p/``, else None."""
    match = re.match(r"packages/([^/]+)/", path)
    return match.group(1) if match else None


def _normalise(requirement: str) -> str:
    name = re.match(r"[A-Za-z0-9._-]+", requirement)
    return re.sub(r"[-_.]+", "-", name.group(0)).lower() if name else ""


def consumers(root: Path) -> dict[str, set[str]]:
    """Each workspace package with itself and every package that depends on it."""
    needs: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    for file in sorted(root.glob("packages/*/pyproject.toml")):
        data = tomllib.loads(file.read_text(encoding="utf-8"))
        project = data.get("project", {})
        folder = file.parent.name
        names[_normalise(project.get("name", folder))] = folder
        groups = [
            project.get("dependencies", []),
            *project.get("optional-dependencies", {}).values(),
            *data.get("dependency-groups", {}).values(),
        ]
        needs[folder] = {
            _normalise(item)
            for group in groups
            for item in group
            if isinstance(item, str)
        }
    direct = {
        folder: {
            other for other in needs if folder in {names.get(n) for n in needs[other]}
        }
        for folder in needs
    }
    closure: dict[str, set[str]] = {}
    for folder in needs:
        reached, queue = {folder}, [folder]
        while queue:
            for other in direct[queue.pop()] - reached:
                reached.add(other)
                queue.append(other)
        closure[folder] = reached
    return closure
