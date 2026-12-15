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
# The scripts that build the docs, with the docs-tier tests that import them.
DOCS_CODE = (
    "scripts/build_docs.py",
    "scripts/capabilities.py",
    "scripts/check_docs.py",
    "scripts/review_guidelines.py",
    "scripts/skill_shelf.py",
    "tests/*test_build_docs.py",
    "tests/*test_capabilities.py",
    "tests/*test_review_guidelines.py",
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

# What no test can see in a pyproject.toml or a lock file: the groups (or
# extras) of the other jobs, the developers' tools, and their settings.
OTHER_GROUPS = {"docs", "lint", "typecheck"}
OTHER_TOOLS = {"nbstripout", "poethepoet", "pre-commit", "ruff", "ty"}
OTHER_TABLES = {"importlinter", "poe", "ruff", "ty"}
VERSION_LINE = r"""^(__version__(?:: str)? = )(["'])[^"'\n]*\2"""
VERSION_FILES = {"__init__.py", "_version.py"}
PROJECT_TABLE = ("name", "requires-python", "scripts", "gui-scripts", "entry-points")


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
    if _match(path, DOCS_CODE):
        return "docs"
    # a README inside a test or source tree is an input of that code
    if re.match(r"(packages/[^/]+/)?(src|tests)/", path):
        return "source"
    if re.match(r"packages/[^/]+/(docs|notebooks)/", path) or _match(path, DOCS):
        return "docs"
    if _match(path, SOURCE):
        return "source"
    return "everything"


def _requirements(groups: dict[str, Any], name: str) -> set[str]:
    """What one dependency group installs, the groups it includes counted in."""
    needs: set[str] = set()
    for item in groups.get(name, []):
        if not isinstance(item, str):
            needs |= _requirements(groups, item.get("include-group", ""))
        elif _normalise(item) not in OTHER_TOOLS:
            needs.add(item)
    return needs


def _untested_groups(table: dict[str, Any]) -> set[str]:
    """The groups of the other jobs, less those that a test lane also installs."""
    asked = [
        option
        for lane in (table, *table.get("lanes", []))
        for option in lane.get("sync", [])
    ]
    if "--all-groups" in asked:
        return set()
    return OTHER_GROUPS - {option.removeprefix("--group=") for option in asked}


def _tested_settings(pyproject: dict[str, Any], skip: set[str]) -> dict[str, Any]:
    """The part of a ``pyproject.toml`` that can change a test's result."""
    project = pyproject.get("project", {})
    groups = pyproject.get("dependency-groups", {})
    kept = {k: v for k, v in pyproject.items() if k not in {"project", "tool"}}
    kept.pop("dependency-groups", None)
    return kept | {
        "project": {key: project.get(key) for key in PROJECT_TABLE},
        "needs": set(project.get("dependencies", [])),
        "extras": project.get("optional-dependencies", {}),
        "groups": {name: _requirements(groups, name) for name in groups.keys() - skip},
        "tool": {
            name: table
            for name, table in pyproject.get("tool", {}).items()
            if name not in OTHER_TABLES
        },
    }


def _tested_needs(
    package: dict[str, Any], skip: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """What a locked package needs, by the list that asks for it."""
    lists = {"": package.get("dependencies", [])}
    for extra, items in package.get("optional-dependencies", {}).items():
        lists[f"extra {extra}"] = items
    for group, items in package.get("dev-dependencies", {}).items():
        if group not in skip:
            kept = [item for item in items if item["name"] not in OTHER_TOOLS]
            lists[f"group {group}"] = kept
    return lists


def _tested_packages(lock: dict[str, Any], skip: set[str]) -> dict[str, Any]:
    """The part of a ``uv.lock`` that can change what the tests install.

    Each package that the tests reach, with its version, its source and what it
    needs. The version of the repository's own packages is left out, so that a
    release changes nothing.
    """
    found: dict[str, list[dict[str, Any]]] = {}
    for package in lock.get("package", []):
        found.setdefault(package["name"], []).append(package)
    ours = {
        name
        for name, versions in found.items()
        if any({"editable", "virtual"} & p.get("source", {}).keys() for p in versions)
    }
    seen, queue = set(ours), sorted(ours)
    while queue:
        for package in found.get(queue.pop(), []):
            for items in _tested_needs(package, skip).values():
                new = {item["name"] for item in items} - seen
                seen |= new
                queue += sorted(new)
    return {
        "python": lock.get("requires-python"),
        "markers": lock.get("resolution-markers"),
        "packages": [
            {
                "name": name,
                "version": None if name in ours else package.get("version"),
                "source": package.get("source"),
                "needs": _tested_needs(package, skip),
            }
            for name in sorted(seen)
            for package in found.get(name, [])
        ],
    }


def _without_version(text: str) -> str:
    """A module's text with the string that a release writes left blank."""
    return re.sub(VERSION_LINE, r"\1", text, flags=re.MULTILINE)


def classify_change(
    path: str, table: dict[str, Any] | None, before: str | None, after: str | None
) -> str:
    """The change class of one path, given its text on both sides (None: absent).

    Two files hold settings for every job, and their content decides. A
    ``pyproject.toml`` or ``uv.lock`` that changed only what no test can see is
    ``docs``, whose job builds the site and reads the packaging. So is a module
    in which a release rewrote ``__version__`` and nothing else.
    """
    name = classify(path, table)
    if name == "source" and Path(path).name in VERSION_FILES and before and after:
        same = _without_version(before) == _without_version(after)
        return "docs" if same else name
    reader = {"pyproject.toml": _tested_settings, "uv.lock": _tested_packages}.get(
        Path(path).name
    )
    if name not in {"source", "everything"} or reader is None:
        return name
    if before is None or after is None:
        return name
    skip = _untested_groups(table or {})
    same = reader(tomllib.loads(before), skip) == reader(tomllib.loads(after), skip)
    return "docs" if same else name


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
