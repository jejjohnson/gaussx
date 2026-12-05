"""The cut between ``gaussx-sketch``, ``gaussx-linalg`` and ``gaussx-infer`` (gh-927).

The three packages import one way: ``gaussx_sketch`` imports neither of the
others, ``gaussx_linalg`` imports ``gaussx_sketch`` only, and ``gaussx_infer``
may import both. None of them imports the re-export ``gaussx``. The checks read
the import statements, at module scope and inside functions, of the sources and
of each package's tests, so they hold in an environment that has every package
installed; CI also runs the sketch and the linear-algebra tests without the
packages above them.

The public names follow the same cut: ``gaussx.__all__`` is the union of the
three packages' ``__all__``, no name is in two of them, and every name before
the split is still there.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages"
if not PACKAGES.is_dir():
    pytest.skip("packages/ is not present", allow_module_level=True)

#: import name -> the gaussx packages it may import (itself included)
MAY_IMPORT = {
    "gaussx_sketch": {"gaussx_sketch"},
    "gaussx_linalg": {"gaussx_sketch", "gaussx_linalg"},
    "gaussx_infer": {"gaussx_sketch", "gaussx_linalg", "gaussx_infer"},
}
OURS = {"gaussx", *MAY_IMPORT}
# The Gaussian folders each one may import: the edges point one way (gh-926).
INFER_EDGES = {
    "_gaussians": set(),
    "_quadrature": {"_gaussians"},
    "_gp": {"_gaussians"},
    "_ssm": {"_gaussians", "_quadrature"},
    "_ensemble": set(),
    "_approximate": {"_gaussians", "_quadrature", "_gp"},
}
#: import name -> distribution, where the two differ
DISTRIBUTION = {"sksparse": "scikit-sparse"}
#: optional backends a package imports inside a guarded function
OPTIONAL = {"gaussx_linalg": {"sksparse"}}


def _folder(name: str) -> Path:
    return PACKAGES / name.replace("_", "-")


def _imports(path: Path) -> list[tuple[int, str]]:
    """``(line, module)`` for each absolute import in ``path``."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and not node.level:
            modules = [node.module or ""]
            if node.module in OURS:
                modules = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        found += [(node.lineno, module) for module in modules]
    return found


def _offenders(name: str, part: str) -> list[str]:
    """Imports in ``packages/<name>/<part>`` of a gaussx package above ``name``."""
    folder = _folder(name)
    return [
        f"{path.relative_to(PACKAGES)}:{line} imports {module}"
        for path in sorted((folder / part).rglob("*.py"))
        for line, module in _imports(path)
        if module.split(".")[0] in OURS - MAY_IMPORT[name]
    ]


@pytest.mark.parametrize("name", MAY_IMPORT)
def test_a_package_imports_no_package_above_it(name: str) -> None:
    offenders = _offenders(name, "src")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("name", MAY_IMPORT)
def test_the_tests_of_a_package_import_no_package_above_it(name: str) -> None:
    offenders = _offenders(name, "tests")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("name", MAY_IMPORT)
def test_a_package_declares_every_library_it_imports(name: str) -> None:
    folder = _folder(name)
    meta = tomllib.loads((folder / "pyproject.toml").read_text())
    declared = {
        requirement.split(">")[0].split("=")[0].split("[")[0].strip().replace("-", "_")
        for requirement in meta["project"]["dependencies"]
    }
    # jaxlib is the binary half of jax and is never imported by name.
    permitted = declared | set(sys.stdlib_module_names) | {name}
    permitted |= OPTIONAL.get(name, set())
    offenders = {
        f"{path.relative_to(PACKAGES)} imports {module.split('.')[0]}"
        for path in sorted((folder / "src").rglob("*.py"))
        for _, module in _imports(path)
        if module.split(".")[0] not in permitted
    }
    assert not offenders, "\n".join(sorted(offenders))
    unused = (
        declared
        - {"jaxlib"}
        - {
            module.split(".")[0]
            for path in (folder / "src").rglob("*.py")
            for _, module in _imports(path)
        }
    )
    assert not unused, f"{name} declares {sorted(unused)} and imports none of them"


@pytest.mark.parametrize("folder", INFER_EDGES)
def test_the_gaussian_folders_import_each_other_one_way(folder: str) -> None:
    source = _folder("gaussx_infer") / "src" / "gaussx_infer"
    permitted = INFER_EDGES[folder] | {folder, "_einx"}
    offenders = [
        f"{path.relative_to(source)}:{line} imports {module}"
        for path in sorted((source / folder).rglob("*.py"))
        for line, module in _imports(path)
        if module.startswith("gaussx_infer.") and module.split(".")[1] not in permitted
    ]
    assert not offenders, "\n".join(offenders)


def test_the_check_sees_an_import_inside_a_function(tmp_path: Path) -> None:
    source = "def f():\n    from gaussx_linalg._linalg._symmetrize import symmetrize\n"
    path = tmp_path / "module.py"
    path.write_text(source)
    assert _imports(path) == [(2, "gaussx_linalg._linalg._symmetrize")]


def test_the_einx_wrappers_are_one_file_copied_three_times() -> None:
    copies = [
        (_folder(name) / "src" / name / "_einx.py").read_text() for name in MAY_IMPORT
    ]
    assert copies[0] == copies[1] == copies[2]


@pytest.mark.parametrize("name", ["gaussx_sketch", "gaussx_linalg"])
def test_importing_a_package_loads_no_package_above_it(name: str) -> None:
    above = sorted(OURS - MAY_IMPORT[name])
    code = (
        f"import sys, {name}\n"
        f"loaded = [m for m in sys.modules if m.split('.')[0] in {above!r}]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_importing_the_sketch_package_loads_no_krylov_library() -> None:
    code = (
        "import sys, gaussx_sketch\n"
        "loaded = [m for m in ('matfree', 'optimistix') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_the_public_names_are_the_union_of_the_three_packages() -> None:
    import gaussx
    import gaussx_infer
    import gaussx_linalg
    import gaussx_sketch

    shares = [gaussx_sketch, gaussx_linalg, gaussx_infer]
    names = [name for module in shares for name in module.__all__]
    twice = sorted({name for name in names if names.count(name) > 1})
    assert not twice, f"names in two packages: {twice}"
    assert set(gaussx.__all__) == set(names)
    assert len(gaussx.__all__) == len(names)
    for module in shares:
        for name in module.__all__:
            assert getattr(gaussx, name) is getattr(module, name), name


def test_every_name_before_the_split_is_still_public() -> None:
    """The snapshot is ``gaussx.__all__`` at 0.9.0, the last single package."""
    import gaussx

    before = json.loads((Path(__file__).parent / "all_names_0_9_0.json").read_text())
    missing = sorted(set(before) - set(gaussx.__all__))
    assert not missing, f"removed without editing the snapshot: {missing}"
