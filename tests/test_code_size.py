"""Size limits for functions and modules in ``a package`` (gh-415).

A function over 150 lines or a module over 800 lines is hard to review and
leaves its logic untestable except through the whole body. Only code lines
count: docstrings, comment-only lines and blank lines are excluded, so the
equation comments and docstrings the house style asks for never push a
function over the limit. Existing exceptions are listed below with their
current size as a ceiling: they may shrink, not grow, and an entry is
deleted once it is under the limit. The one exception is ``__init__.py``: it
is the public re-export list, so its ceiling rises by the lines each new
export needs and for no other reason.
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

import _layout
import pytest


if not _layout.present():
    pytest.skip("packages/ is not present", allow_module_level=True)

MAX_FUNCTION_LINES = 150
MAX_MODULE_LINES = 800

# "<path relative to a package>::<function>": ceiling. Reasons:
FUNCTION_ALLOWLIST: dict[str, int] = {}

# "<path relative to a package>": ceiling.
MODULE_ALLOWLIST = {}


def _non_code_lines(source: str) -> set[int]:
    """Line numbers holding only a docstring, a comment or whitespace."""
    lines = source.splitlines()
    skip = {i for i, line in enumerate(lines, start=1) if not line.strip()}
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    skip |= {
        tok.start[0]
        for tok in tokens
        if tok.type == tokenize.COMMENT
        and lines[tok.start[0] - 1].lstrip().startswith("#")
    }
    for node in ast.walk(ast.parse(source)):
        if not isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            continue
        doc = node.body[0] if node.body else None
        if (
            isinstance(doc, ast.Expr)
            and isinstance(doc.value, ast.Constant)
            and isinstance(doc.value.value, str)
        ):
            skip |= set(range(doc.lineno, doc.end_lineno + 1))
    return skip


def _code_lines(source: str, start: int, end: int) -> int:
    skip = _non_code_lines(source)
    return sum(1 for line in range(start, end + 1) if line not in skip)


def _exists(rel: str) -> bool:
    try:
        return _layout.module_file(rel).is_file()
    except FileNotFoundError:
        return False


def _line_count(path: Path) -> int:
    source = path.read_text()
    return _code_lines(source, 1, len(source.splitlines()))


def _modules() -> list[Path]:
    return _layout.source_files()


def _functions() -> list[tuple[str, int]]:
    found = []
    for path in _modules():
        rel = _layout.relative(path)
        source = path.read_text()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                size = _code_lines(source, node.lineno, node.end_lineno)
                found.append((f"{rel}::{node.name}", size))
    return found


@pytest.mark.slow
def test_function_sizes():
    too_long = {
        key: lines
        for key, lines in _functions()
        if lines > FUNCTION_ALLOWLIST.get(key, MAX_FUNCTION_LINES)
    }
    assert not too_long, (
        f"functions over {MAX_FUNCTION_LINES} lines (or over their allow-list "
        f"ceiling): {too_long}. Extract helpers."
    )


def test_module_sizes():
    too_long = {
        _layout.relative(path): _line_count(path)
        for path in _modules()
        if _line_count(path)
        > MODULE_ALLOWLIST.get(_layout.relative(path), MAX_MODULE_LINES)
    }
    assert not too_long, (
        f"modules over {MAX_MODULE_LINES} lines (or over their allow-list "
        f"ceiling): {too_long}. Split the module."
    )


@pytest.mark.slow
def test_allowlists_are_current():
    """Entries that no longer exist or are back under the limit are removed."""
    sizes = dict(_functions())
    stale = [
        key for key in FUNCTION_ALLOWLIST if sizes.get(key, 0) <= MAX_FUNCTION_LINES
    ]
    stale += [
        rel
        for rel in MODULE_ALLOWLIST
        if not _exists(rel) or _line_count(_layout.module_file(rel)) <= MAX_MODULE_LINES
    ]
    assert not stale, f"remove these allow-list entries: {stale}"
