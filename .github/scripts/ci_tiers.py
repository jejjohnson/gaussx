"""Pytest plugin for the test tiers: the unit budget, shards and the CI report.

``ci.py run`` loads it with ``-p ci_tiers``; a plain ``pytest`` does not need
it. Every part is switched by an environment variable, and all are off without
one:

- ``CI_TIER``: the tier that runs (``unit``, ``docs``, ``extended``, ``validation``).
- ``CI_BUDGET``: seconds a unit test's call may take (rule T3). The report lists
  every test over it. A test fails only at twice the budget, and only if its
  file is in ``CI_CHANGED_TESTS``: a runner can be half as fast as the last one,
  and the first test to need a compiled JAX function pays for it, so a change to
  one test can push an untouched one over.
- ``CI_CHANGED_TESTS``: the test files the pull request changes, space-separated.
- ``CI_INPUTS``: ``1`` fails a test that reads a file whose change would not
  run it, such as a unit test that reads a docs page (rule R2).
- ``CI_SHARD``: ``i/n`` keeps the test modules of shard ``i`` of ``n``.
- ``CI_REPORT``: a JSON file for the failed tests and every test's duration.

Synced from pypackage_template; change it there.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from ci_paths import ci_table, classify, load_pyproject


ROOT = Path(__file__).resolve().parents[2]
TIER = os.environ.get("CI_TIER", "")
BUDGET = float(os.environ.get("CI_BUDGET") or 0.0)
CHANGED = set(os.environ.get("CI_CHANGED_TESTS", "").split())
CHECK_INPUTS = os.environ.get("CI_INPUTS") == "1"
SHARD = os.environ.get("CI_SHARD", "")
REPORT = os.environ.get("CI_REPORT", "")

# folders that hold generated files
CACHES = {".venv", ".git", ".jax-cache", ".pytest_cache", ".hypothesis"}
CACHES |= {"__pycache__", "ci-reports"}
# the change classes that run each tier on a pull request
RUN_BY = {"unit": {"source", "everything"}, "docs": {"docs", "source", "everything"}}

_table = ci_table(load_pyproject(ROOT)) if CHECK_INPUTS else {}
_reads: set[str] | None = None
_module_reads: dict[str, set[str]] = {}
_fixture_reads: dict[int, set[str]] = {}
_failed: list[str] = []
_durations: dict[str, float] = {}
_wrong_tier: dict[str, str] = {}
_over_budget: dict[str, float] = {}


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """Record the files opened while a test, a fixture or a module import runs."""
    if event != "open" or _reads is None or not isinstance(args[0], str | os.PathLike):
        return
    _reads.add(os.fspath(args[0]) if isinstance(args[0], os.PathLike) else args[0])


if CHECK_INPUTS and TIER in RUN_BY:
    sys.addaudithook(_audit)


def _unselected_inputs(paths: set[str]) -> dict[str, str]:
    """The files among ``paths`` whose change would not run this tier."""
    found = {}
    for raw in paths:
        path = os.path.normpath(os.path.join(ROOT, raw))
        if not path.startswith(f"{ROOT}{os.sep}") or not os.path.isfile(path):
            continue
        relative = os.path.relpath(path, ROOT).replace(os.sep, "/")
        if CACHES & set(relative.split("/")):
            continue
        if (name := classify(relative, _table)) not in RUN_BY[TIER]:
            found[relative] = name
    return found


@contextmanager
def _recording() -> Iterator[set[str]]:
    """Collect the files opened inside the block, and pass them to the one around it."""
    global _reads
    outer, inner = _reads, set()
    _reads = inner
    try:
        yield inner
    finally:
        _reads = outer
        if outer is not None:
            outer |= inner


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[Any]:
    """What a test module reads when it is imported, its tests depend on."""
    with _recording() as reads:
        result = yield
    if isinstance(collector, pytest.Module):
        _module_reads[str(collector.path)] = reads
    return result


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef: pytest.FixtureDef[Any]) -> Iterator[Any]:
    """A shared fixture reads its files once, for every test that uses it."""
    with _recording() as reads:
        result = yield
    _fixture_reads[id(fixturedef)] = reads
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Add up what the test's module, its fixtures and its call open."""
    with _recording() as reads:
        try:
            return (yield)
        finally:
            reads |= _module_reads.get(str(item.path), set())
            info = getattr(item, "_fixtureinfo", None)
            for definitions in info.name2fixturedefs.values() if info else ():
                for definition in definitions:
                    reads |= _fixture_reads.get(id(definition), set())
            item.stash[_READS] = reads


_READS = pytest.StashKey[set[str]]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Iterator[pytest.TestReport]:
    """Fail a passing test that is over budget or in the wrong tier."""
    report = yield
    if report.when != "call" or not report.passed or hasattr(report, "wasxfail"):
        return report
    over = call.duration / BUDGET if BUDGET and TIER == "unit" else 0.0
    if over > 1:
        report.user_properties.append(("ci_over_budget", "1"))
    changed = os.path.relpath(item.path, ROOT).replace(os.sep, "/") in CHANGED
    if over > 2 and changed:
        report.outcome = "failed"
        report.user_properties.append(("ci_wrong_tier", "slow"))
        report.longrepr = (
            f"took {call.duration:.1f} s, and a unit test may take {BUDGET:g} s. "
            "Make the problem smaller, or mark it @pytest.mark.slow so that it runs "
            "at the merge."
        )
    elif CHECK_INPUTS and TIER in RUN_BY:
        found = _unselected_inputs(item.stash.get(_READS, set()))
        if found:
            files = [f"{path} ({name})" for path, name in sorted(found.items())]
            more = f" and {len(files) - 5} more" if len(files) > 5 else ""
            report.outcome = "failed"
            report.user_properties.append(("ci_wrong_tier", "docs"))
            report.longrepr = (
                f"reads {', '.join(files[:5])}{more}, and a pull request that changes "
                f"only such a file does not run the {TIER} tier. Mark the test "
                "@pytest.mark.docs, or declare the path under "
                "[tool.geostack.ci.paths] in pyproject.toml."
            )
    return report


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep one shard: whole modules, spread so that the shards are even."""
    if not SHARD:
        return
    index, count = (int(part) for part in SHARD.split("/"))
    sizes: dict[str, int] = {}
    for item in items:
        module = item.nodeid.split("::")[0]
        sizes[module] = sizes.get(module, 0) + 1
    loads, shard_of = [0] * count, {}
    for module in sorted(sizes, key=lambda name: (-sizes[name], name)):
        lightest = loads.index(min(loads))
        loads[lightest] += sizes[module]
        shard_of[module] = lightest + 1
    dropped = [i for i in items if shard_of[i.nodeid.split("::")[0]] != index]
    config.hook.pytest_deselected(items=dropped)
    items[:] = [i for i in items if shard_of[i.nodeid.split("::")[0]] == index]


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Remember failures and call durations for the report file."""
    if report.failed:
        _failed.append(report.nodeid)
    if report.when == "call":
        _durations[report.nodeid] = round(report.duration, 2)
        properties = dict(report.user_properties)
        if tier := properties.get("ci_wrong_tier"):
            _wrong_tier[report.nodeid] = str(tier)
        if "ci_over_budget" in properties:
            _over_budget[report.nodeid] = round(report.duration, 2)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """A module that does not import is a failure too."""
    if report.failed:
        _failed.append(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write the report, from the controller when xdist runs the tests."""
    if not REPORT or hasattr(session.config, "workerinput"):
        return
    data = {
        "failed": sorted(set(_failed)),
        "wrong_tier": _wrong_tier,
        "over_budget": _over_budget,
        "durations": _durations,
    }
    Path(REPORT).write_text(json.dumps(data), encoding="utf-8")
