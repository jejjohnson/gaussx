"""``_sketching`` and ``_randomized`` import no other gaussx module (gh-923).

The two folders are to become the package ``gaussx-sketch``, the lowest of the
three packages gaussx is split into, so they may import third-party libraries,
``gaussx._einx`` and each other, and nothing else of gaussx. The folders that
compute with a probability law (``INFER_FOLDERS``) become ``gaussx-infer``, the
highest package, and everything else becomes ``gaussx-linalg``, which may not
import them (gh-925). The checks cover imports at module scope and inside
functions.

matfree stays out as well: ``import gaussx._randomized`` runs
``gaussx/__init__.py``, which loads everything, so the import statements are
checked here instead of ``sys.modules``.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[1] / "src" / "gaussx"
if not SRC.is_dir():
    pytest.skip("src/ is not present", allow_module_level=True)

SKETCH_FOLDERS = ("_sketching", "_randomized")
# Folders that compute with a probability law; they become ``gaussx-infer``.
INFER_FOLDERS = (
    "_approximate",
    "_ensemble",
    "_gaussians",
    "_gp",
    "_quadrature",
    "_ssm",
)
# The Gaussian folders each one may import: the edges point one way (gh-926).
INFER_EDGES = {
    "_gaussians": set(),
    "_quadrature": {"_gaussians"},
    "_gp": {"_gaussians"},
    "_ssm": {"_gaussians", "_quadrature"},
    "_ensemble": set(),
    "_approximate": {"_gaussians", "_quadrature", "_gp"},
}
ALLOWED = ("gaussx._einx", "gaussx._sketching", "gaussx._randomized")
THIRD_PARTY = {"einx", "equinox", "jax", "jaxtyping", "lineax"}


def _gaussx_imports(path: Path) -> list[tuple[int, str]]:
    """``(line, module)`` for each import of a gaussx module in ``path``."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                found.append((node.lineno, "." * node.level + (node.module or "")))
                continue
            modules = [node.module or ""]
            if node.module == "gaussx":
                modules = [f"gaussx.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        for module in modules:
            if module == "gaussx" or module.startswith("gaussx."):
                found.append((node.lineno, module))
    return found


def _top_level_imports(path: Path) -> set[str]:
    """Top-level name of every absolute import in ``path``."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and not node.level:
            names.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
    return names


def _allowed(module: str) -> bool:
    return any(module == name or module.startswith(name + ".") for name in ALLOWED)


@pytest.mark.parametrize("folder", SKETCH_FOLDERS)
def test_the_sketch_folders_import_no_other_gaussx_module(folder: str) -> None:
    offenders = [
        f"{path.relative_to(SRC)}:{line} imports {module}"
        for path in sorted((SRC / folder).rglob("*.py"))
        for line, module in _gaussx_imports(path)
        if not _allowed(module)
    ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("folder", SKETCH_FOLDERS)
def test_the_sketch_folders_import_only_their_declared_libraries(folder: str) -> None:
    permitted = THIRD_PARTY | set(sys.stdlib_module_names) | {"gaussx"}
    offenders = {
        f"{path.relative_to(SRC)} imports {name}"
        for path in sorted((SRC / folder).rglob("*.py"))
        for name in _top_level_imports(path) - permitted
    }
    assert not offenders, "\n".join(sorted(offenders))


def _package(module: str) -> str:
    """The package a ``gaussx.`` module goes to: sketch, infer or linalg."""
    folder = module.split(".")[1] if "." in module else ""
    if folder in SKETCH_FOLDERS:
        return "sketch"
    if folder in INFER_FOLDERS:
        return "infer"
    return "linalg"


def test_the_linear_algebra_imports_no_gaussian_module() -> None:
    """Everything outside the sketch and Gaussian folders becomes ``gaussx-linalg``."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC)
        if relative.as_posix() == "__init__.py":
            # The re-export list of the whole package.
            continue
        if _package(f"gaussx.{relative.parts[0]}") != "linalg":
            continue
        offenders += [
            f"{relative}:{line} imports {module}"
            for line, module in _gaussx_imports(path)
            if _package(module) == "infer"
        ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("folder", INFER_FOLDERS)
def test_the_gaussian_folders_import_each_other_one_way(folder: str) -> None:
    permitted = INFER_EDGES[folder] | {folder}
    offenders = [
        f"{path.relative_to(SRC)}:{line} imports {module}"
        for path in sorted((SRC / folder).rglob("*.py"))
        for line, module in _gaussx_imports(path)
        if _package(module) == "infer" and module.split(".")[1] not in permitted
    ]
    assert not offenders, "\n".join(offenders)


def test_the_check_sees_an_import_inside_a_function(tmp_path: Path) -> None:
    source = "def f():\n    from gaussx._linalg._symmetrize import symmetrize\n"
    path = tmp_path / "module.py"
    path.write_text(source)
    assert _gaussx_imports(path) == [(2, "gaussx._linalg._symmetrize")]
    assert not _allowed("gaussx._linalg._symmetrize")
    assert not _allowed("gaussx._einx_extra")
    assert _allowed("gaussx._randomized._svd")
