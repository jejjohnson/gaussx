"""Keep the READMEs (and the docs home page that includes the root one) honest.

``docs/index.md`` includes the root README's sections with MyST ``{include}``
directives (gh-399), so the README is the single copy. These tests check that
every name in its core-idea table ("One density, three packages") is public in
the package its row names, and run the quickstart of the root README, of each
package README and of ``docs/quickstart.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gaussx_infer
import gaussx_linalg
import gaussx_sketch
from gaussx_linalg._testing import default_tolerances


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
if not README.is_file():
    pytest.skip("README.md is not present", allow_module_level=True)

TEXT = README.read_text()
PACKAGES = {
    "gaussx-sketch": gaussx_sketch,
    "gaussx-linalg": gaussx_linalg,
    "gaussx-infer": gaussx_infer,
}
PACKAGE_READMES = sorted((ROOT / "packages").glob("gaussx-*/README.md"))


def _section(name: str) -> str:
    start = TEXT.index(f"<!-- --8<-- [start:{name}] -->")
    end = TEXT.index(f"<!-- --8<-- [end:{name}] -->")
    return TEXT[start:end]


def _first_python_block(text: str, where: str) -> str:
    block = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    assert block is not None, f"no python block in {where}"
    return block.group(1)


def _quickstart(path: Path) -> str:
    """The first python block under the ``## … Quickstart`` heading of a README."""
    text = path.read_text()
    heading = re.search(r"^## .*Quickstart.*$", text, re.MULTILINE)
    assert heading is not None, f"{path} has no Quickstart heading"
    return _first_python_block(text[heading.end() :], str(path))


def _table_rows() -> list[tuple[str, set[str]]]:
    """(package, backticked names) for each row of the core-idea table."""
    rows = []
    for line in _section("inside").splitlines():
        package = re.search(r"`(gaussx-(?:sketch|linalg|infer))`", line)
        if line.startswith("|") and package:
            names = set(re.findall(r"`([A-Za-z_]\w*)`", line))
            rows.append((package.group(1), names))
    return rows


@pytest.mark.docs
def test_core_idea_table_has_every_package():
    assert {package for package, _ in _table_rows()} == set(PACKAGES)


@pytest.mark.docs
@pytest.mark.parametrize(("package", "names"), _table_rows())
def test_core_idea_names_belong_to_their_package(package, names):
    """A name in a row is public in the package that row names."""
    missing = names - set(PACKAGES[package].__all__)
    assert not missing, f"README lists {missing} under {package}, which lacks them"


@pytest.mark.slow
def test_quickstart_runs():
    block = _first_python_block(_section("quickstart"), "README.md:quickstart")
    ns: dict = {}
    exec(compile(block, "README.md:quickstart", "exec"), ns)
    rtol, _ = default_tolerances(ns["log_p_dense"])
    assert abs(ns["log_p"] - ns["log_p_dense"]) <= 1e2 * rtol * abs(ns["log_p_dense"])


@pytest.mark.slow
@pytest.mark.parametrize("path", PACKAGE_READMES, ids=lambda p: p.parent.name)
def test_package_quickstart_runs(path):
    block = _quickstart(path)
    exec(compile(block, f"{path.parent.name}/README.md:quickstart", "exec"), {})


@pytest.mark.slow
def test_docs_quickstart_runs():
    """The five-ways GP example runs, and its exact and Kronecker likelihoods agree."""
    page = ROOT / "docs" / "quickstart.md"
    block = _first_python_block(page.read_text(), "docs/quickstart.md")
    ns: dict = {}
    exec(compile(block, "docs/quickstart.md", "exec"), ns)
    rtol, _ = default_tolerances(ns["mll_exact"])
    assert abs(ns["mll_grid"] - ns["mll_exact"]) <= 1e2 * rtol * abs(ns["mll_exact"])
    assert ns["elbo"] <= ns["mll_exact"]
