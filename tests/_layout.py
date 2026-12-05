"""Where the sources of the workspace live, for the repository-wide tests.

gaussx is four packages under ``packages/`` (gh-927): ``gaussx_sketch``,
``gaussx_linalg``, ``gaussx_infer`` and the re-export ``gaussx``. A check that
reads source files walks all of them through this module, and names a file by
its path below its own package (``_linalg/_schur.py``), which is unique because
no folder name is in two packages.
"""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages"

#: import name -> the folder of its source
SOURCES: dict[str, Path] = {
    name: PACKAGES / name.replace("_", "-") / "src" / name
    for name in ("gaussx_sketch", "gaussx_linalg", "gaussx_infer", "gaussx")
}
#: the three packages that hold code; ``gaussx`` only re-exports them
CODE_PACKAGES = ("gaussx_sketch", "gaussx_linalg", "gaussx_infer")


def present() -> bool:
    """Whether the sources are on disk (they are not in an installed wheel)."""
    return all(path.is_dir() for path in SOURCES.values())


def source_files() -> list[Path]:
    """Every Python file of the four packages."""
    return sorted(file for path in SOURCES.values() for file in path.rglob("*.py"))


def package_of(path: Path) -> str:
    """The import name of the package ``path`` belongs to."""
    for name, source in SOURCES.items():
        if path.is_relative_to(source):
            return name
    raise ValueError(f"{path} is in no package")


def relative(path: Path) -> str:
    """``path`` below its package's source folder, e.g. ``_linalg/_schur.py``."""
    return path.relative_to(SOURCES[package_of(path)]).as_posix()


def module_file(module: str) -> Path:
    """The file of a private module given without its package: ``_linalg/_schur.py``."""
    for name in CODE_PACKAGES:
        candidate = SOURCES[name] / module
        if candidate.exists():
            return candidate
    raise FileNotFoundError(module)
