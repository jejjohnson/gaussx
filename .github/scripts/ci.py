# /// script
# requires-python = ">=3.12"
# dependencies = ["cyclopts>=4", "loguru>=0.7"]
# ///
"""Run the test tiers, and plan and report their CI runs.

The same file, with the same ``ci.yml``, is in every repository of the stack.
What differs between repositories is declared in ``[tool.geostack.ci]``::

    [tool.geostack.ci]
    sync = ["--group", "dev"]        # arguments that install the tests (default)
    pytest = ["-n", "auto"]          # extra pytest arguments for every lane
    macos = true                     # the weekly run adds macOS
    newest = "3.13"                  # caps the newest Python of the weekly run
    jax-cache = true                 # keep JAX's compilation cache between runs

    [tool.geostack.ci.paths]         # extra patterns for a change class
    docs = ["gallery/*"]

    [[tool.geostack.ci.lanes]]       # default: one lane with pytest's testpaths
    name = "float32"
    paths = ["tests"]               # relative to `directory`, if one is given
    tiers = ["unit"]
    env = { CORE_TEST_X64 = "0" }
    shards = 2                       # splits the unit and extended tiers
    coverage = false
    directory = "packages/core"      # run from here, with the pytest config here

Developers and CI call the same command::

    uv run --script .github/scripts/ci.py run unit
    uv run --script .github/scripts/ci.py run docs
    uv run --script .github/scripts/ci.py run extended
    uv run --script .github/scripts/ci.py run unit tests/test_x.py -k name

Synced from pypackage_template; change it there.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import cyclopts
from ci_paths import (
    VERSION_FILES,
    ci_table,
    classify_change,
    consumers,
    load_pyproject,
    package_of,
)
from loguru import logger


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "ci-reports"
NEWEST = "3.14"
BUDGET = "5"
LABEL_FULL = "ci:full"
LABEL_ISSUE = "ci-failure"

Tier = Literal["unit", "docs", "extended", "validation"]
TIERS: tuple[Tier, ...] = ("unit", "docs", "extended", "validation")
# Every test is in exactly one tier, whatever markers a module and a test add up to.
SELECT: dict[Tier, str] = {
    "unit": "not docs and not slow and not integration and not validation",
    "docs": "docs and not slow and not integration and not validation",
    "extended": "(slow or integration) and not validation",
    "validation": "validation",
}

app = cyclopts.App(help="The stack's test tiers, locally and in CI.")


@dataclass(frozen=True)
class Lane:
    """One way of running the tests: where, with what installed, in how many shards."""

    name: str = "tests"
    paths: tuple[str, ...] = ()
    tiers: tuple[str, ...] = TIERS
    sync: tuple[str, ...] = ("--group", "dev")
    pytest: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    shards: int = 1
    coverage: bool = True
    directory: str = "."


def _lanes(pyproject: dict[str, Any]) -> list[Lane]:
    """The declared lanes, or one lane that runs pytest's ``testpaths``."""
    table = ci_table(pyproject)
    options = pyproject.get("tool", {}).get("pytest", {}).get("ini_options", {})
    shared = {
        "paths": options.get("testpaths", ["tests"]),
        "sync": table.get("sync", ["--group", "dev"]),
        "pytest": table.get("pytest", []),
    }
    lanes = []
    for raw in table.get("lanes", [{}]):
        values = {**shared, **raw}
        if "directory" in raw and "paths" not in raw:
            values["paths"] = []
        lanes.append(
            Lane(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
            )
        )
    return lanes


# --- What changed ------------------------------------------------------------


def _out(*command: str) -> str:
    return subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _api(path: str, query: str) -> str:
    return _out("gh", "api", path, "--jq", query)


def _contains(repo: str, commit: str, head: str) -> bool:
    """Whether ``head`` already has ``commit`` in its history."""
    status = _api(f"repos/{repo}/compare/{commit}...{head}", ".status")
    return status in {"ahead", "identical"}


def _open_pulls(repo: str, query: str) -> list[dict[str, Any]]:
    """Open pull requests of the repository itself, never a fork's."""
    found = _api(
        f"repos/{repo}/pulls?state=open&per_page=100&{query}",
        "[.[] | select(.head.repo.full_name == .base.repo.full_name)"
        " | {number, head: .head.sha, base: .base.ref}]",
    )
    return json.loads(found)


def _covering(repo: str, pull: dict[str, Any]) -> int | None:
    """The open pull request stacked on this one that already holds its head (S2)."""
    if pull["head"]["repo"]["full_name"] != repo:
        return None  # a fork's branch name says nothing about this repository
    for child in _open_pulls(repo, f"base={pull['head']['ref']}"):
        if _contains(repo, pull["head"]["sha"], child["head"]):
            return child["number"]
    return None


def _lowest_base(repo: str, base: str, head: str) -> str:
    """The base of the lowest pull request that this head runs for (S2)."""
    seen = {base}
    while True:
        below = _open_pulls(repo, f"head={repo.split('/')[0]}:{base}")
        if len(below) != 1 or not _contains(repo, below[0]["head"], head):
            return base
        base = below[0]["base"]
        if base in seen:
            return base
        seen.add(base)


def _text(commit: str, path: str) -> str | None:
    """The file at ``commit``, or None if it is not there."""
    shown = subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True
    )
    return shown.stdout if shown.returncode == 0 else None


def _changed(base: str, head: str, table: dict[str, Any]) -> dict[str, str]:
    """The class of each path that ``head`` changed since it left ``base``."""
    fork = _out("git", "merge-base", base, head)
    paths = _out("git", "diff", "--name-only", "--no-renames", fork, head)
    classes = {}
    for path in paths.splitlines():
        read = Path(path).name in {"pyproject.toml", "uv.lock", *VERSION_FILES}
        texts = [_text(commit, path) if read else None for commit in (fork, head)]
        classes[path] = classify_change(path, table, *texts)
    return classes


# --- What runs ---------------------------------------------------------------


def _selected(lane: Lane, packages: set[str] | None) -> tuple[str, ...] | None:
    """The lane's paths that a change to ``packages`` can break; None to skip it.

    ``None`` for ``packages`` selects everything. Tests outside ``packages/``
    use the whole workspace, so any source change runs them.
    """
    if packages is None:
        return lane.paths
    if lane.directory != ".":
        return lane.paths if package_of(f"{lane.directory}/") in packages else None
    kept = tuple(
        path
        for path in lane.paths
        if (package := package_of(f"{path}/")) is None or package in packages
    )
    return kept or None


def _pythons(pyproject: dict[str, Any], *, weekly: bool) -> list[str]:
    """The floor, read from ``requires-python``, and weekly the newest (V1, V2, C3)."""
    spec = (
        pyproject["project"]["requires-python"] if "project" in pyproject else ">=3.12"
    )
    floor = re.search(r">=\s*(\d+\.\d+)", spec)
    below = re.search(r"<\s*3\.(\d+)", spec)
    first = floor.group(1) if floor else "3.12"
    if not weekly:
        return [first]
    minor = int(ci_table(pyproject).get("newest", NEWEST).split(".")[1])
    if below:
        minor = min(minor, int(below.group(1)) - 1)
    return sorted({first, f"3.{minor}"}, key=lambda v: int(v.split(".")[1]))


def _matrix(
    tier: Tier,
    lanes: list[Lane],
    packages: set[str] | None,
    pythons: list[str],
    systems: list[str],
) -> list[dict[str, Any]]:
    """One entry per job of ``tier``. The docs tier is one job for every lane."""
    jobs: list[dict[str, Any]] = []
    for lane in [Lane(name="all")] if tier == "docs" else lanes:
        if tier not in lane.tiers:
            continue
        if tier != "docs" and _selected(lane, packages) is None:
            continue
        shards = lane.shards if tier in {"unit", "extended"} else 1
        for shard in range(1, shards + 1):
            for python in pythons:
                for system in systems:
                    label = lane.name + (f" {shard}/{shards}" if shards > 1 else "")
                    key = f"{tier}-{lane.name}-{shard}-{python}-{system}"
                    jobs.append(
                        {
                            "label": label,
                            "key": key,
                            "lane": lane.name,
                            "shard": f"{shard}/{shards}",
                            "python": python,
                            "os": system,
                        }
                    )
    return jobs


def _emit(name: str, value: Any) -> None:
    """Write one step output, and show it in the log."""
    text = value if isinstance(value, str) else json.dumps(value)
    logger.info("{} = {}", name, text)
    if target := os.environ.get("GITHUB_OUTPUT"):
        with open(target, "a", encoding="utf-8") as file:
            file.write(f"{name}={text}\n")


@app.command
def plan(base: str | None = None, *, weekly: bool = False) -> None:
    """Decide what this event runs and write it to the step outputs.

    Args:
        base: Without a GitHub event, the ref to compare the checkout with.
        weekly: Every tier, on every Python and operating system of the repository.
    """
    pyproject = load_pyproject(ROOT)
    table = ci_table(pyproject)
    lanes = _lanes(pyproject)
    event = os.environ.get("GITHUB_EVENT_NAME", "pull_request")
    classes, packages = {"everything"}, None
    changed: dict[str, str] = {}
    is_top = True
    tiers: set[str] = {"unit", "docs", "extended"}
    if weekly:
        tiers = set(TIERS)
    elif event == "pull_request":
        tiers = {"unit", "docs"}
        head = "HEAD"
        if path := os.environ.get("GITHUB_EVENT_PATH"):
            pull = json.loads(Path(path).read_text(encoding="utf-8"))["pull_request"]
            repo = os.environ["GITHUB_REPOSITORY"]
            head = pull["head"]["sha"]
            if covering := _covering(repo, pull):
                logger.info("#{} holds this head and runs for it", covering)
                is_top = False
            base = f"origin/{_lowest_base(repo, pull['base']['ref'], head)}"
            labels = _api(f"repos/{repo}/issues/{pull['number']}/labels", "[.[].name]")
            if LABEL_FULL in json.loads(labels):
                tiers.add("extended")
        changed = _changed(base or "origin/main", head, table)
        classes = set(changed.values())
        logger.info("{} changed paths are {}", len(changed), sorted(classes))
        if "everything" not in classes:
            graph = consumers(ROOT)
            packages = set()
            for path, kind in changed.items():
                if kind == "source" and (name := package_of(path)):
                    packages |= graph.get(name, {name})
    code = bool(classes & {"source", "everything"})
    if not is_top:
        tiers = set()
    if not code:
        tiers &= {"docs"} if "docs" in classes else set()
    pythons = _pythons(pyproject, weekly=weekly)
    systems = ["ubuntu-latest"]
    if weekly and table.get("macos", False):
        systems.append("macos-latest")
    for tier in TIERS:
        jobs = _matrix(tier, lanes, packages, pythons, systems) if tier in tiers else []
        _emit(tier, jobs)
    whole = packages is None or packages >= set(consumers(ROOT))
    _emit("packages", "*" if packages is None else " ".join(sorted(packages)))
    tests = [path for path in changed if Path(path).name.startswith("test_")]
    _emit("changed-tests", " ".join(sorted(tests)))
    _emit("python", pythons[0])
    _emit("coverage", "unit" in tiers and whole and not weekly)
    _emit("code", is_top and code)
    _emit("docs-build", is_top and (code or "docs" in classes))


# --- Running the tests -------------------------------------------------------


def _pytest(
    lane: Lane, tier: Tier, shard: str, paths: tuple[str, ...], extra: tuple[str, ...]
) -> int:
    """Run one lane of one tier; return pytest's exit code, with 5 (no tests) as 0."""
    in_ci = os.environ.get("CI") == "true"
    env = {**os.environ, **lane.env, "CI_TIER": tier}
    env.pop("VIRTUAL_ENV", None)
    scripts = str(Path(__file__).parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [scripts, env.get("PYTHONPATH")]))
    if shard != "1/1":
        env["CI_SHARD"] = shard
    if ci_table(load_pyproject(ROOT)).get("jax-cache", False) and in_ci:
        env["JAX_COMPILATION_CACHE_DIR"] = str(ROOT / ".jax-cache")
        env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
        env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    command = ["uv", "run", *lane.sync]
    if os.environ.get("CI_NO_SYNC") == "1":
        command = ["uv", "run", "--no-sync"]
    elif in_ci and (ROOT / "uv.lock").exists():
        command.insert(2, "--frozen")
    command += ["pytest", "-p", "ci_tiers", *lane.pytest, "-m", SELECT[tier]]
    if in_ci:
        REPORTS.mkdir(exist_ok=True)
        name = f"{lane.name}-{shard.replace('/', '-')}"
        env["CI_REPORT"] = str(REPORTS / f"pytest-{tier}-{name}.json")
        env["CI_BUDGET"] = os.environ.get("CI_BUDGET", BUDGET)
        env["CI_INPUTS"] = "1"
        command += ["--durations=15"]
        if tier == "unit" and lane.coverage:
            env["COVERAGE_FILE"] = str(REPORTS / f"coverage.{name}")
            command += ["--cov", "--cov-report=", "--cov-fail-under=0"]
        else:
            command.append("--no-cov")
    else:
        command.append("--no-cov")
    command += [*paths, *extra]
    logger.info("{}", " ".join(command))
    code = subprocess.run(command, cwd=ROOT / lane.directory, env=env).returncode
    return 0 if code == 5 else code


@app.command
def run(
    tier: Literal["unit", "docs", "extended", "validation", "all"],
    *extra: Annotated[str, cyclopts.Parameter(allow_leading_hyphen=True)],
    lane: str | None = None,
    shard: str = "1/1",
    key: str | None = None,
) -> None:
    """Run one tier, or all of them.

    Args:
        tier: The tier to run.
        extra: Passed to pytest. A path replaces the lane's own test paths.
        lane: Only this lane; every lane of the tier without it.
        shard: ``i/n``, one shard of the lane.
        key: The CI job's name in the plan; writes its result to ``ci-reports``.
    """
    pyproject = load_pyproject(ROOT)
    packages: set[str] | None = None
    if (names := os.environ.get("CI_PACKAGES", "*")) != "*":
        packages = set(names.split())
    named = any((ROOT / word.split("::")[0]).exists() for word in extra)
    worst = 0
    for one in TIERS if tier == "all" else (tier,):
        for item in _lanes(pyproject):
            if one not in item.tiers or (lane not in {None, "all", item.name}):
                continue
            paths = (
                () if named else _selected(item, None if one == "docs" else packages)
            )
            if paths is None:
                continue
            worst = max(worst, abs(_pytest(item, one, shard, paths, extra)))
    _summarise_slow_tests()
    if key:
        _write_result(key, tier, worst)
    sys.exit(worst)


def _summarise_slow_tests() -> None:
    """List the unit tests over the budget, most of which do not fail (T3)."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    over: dict[str, float] = {}
    for file in sorted(REPORTS.glob("pytest-unit-*.json")):
        over |= json.loads(file.read_text(encoding="utf-8"))["over_budget"]
    if not summary or not over:
        return
    lines = [f"### Unit tests over the budget of {BUDGET} s", ""]
    for name, seconds in sorted(over.items(), key=lambda pair: -pair[1]):
        lines.append(f"- {seconds:.1f} s `{name}`")
    with open(summary, "a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def _write_result(key: str, tier: str, code: int) -> None:
    """Save what the issue and the coverage jobs need to know about this job."""
    failed: list[str] = []
    durations: dict[str, float] = {}
    for file in sorted(REPORTS.glob(f"pytest-{tier}-*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        failed += data["failed"]
        durations |= data["durations"]
    result = {
        "key": key,
        "tier": tier,
        "python": platform.python_version(),
        "ok": code == 0,
        "failed": failed,
        "durations": durations,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"result-{key}.json").write_text(json.dumps(result), encoding="utf-8")


@app.command
def coverage() -> None:
    """Combine the unit tier's coverage and hold it to ``fail_under`` (R7)."""
    files = [str(path) for path in sorted(REPORTS.rglob("coverage.*"))]
    if not files:
        logger.error("no coverage data in {}", REPORTS)
        sys.exit(1)
    sync = _lanes(load_pyproject(ROOT))[0].sync
    tool = ["uv", "run", "--frozen", *sync, "coverage"]
    env = {**os.environ, "COVERAGE_FILE": str(REPORTS / "combined")}
    subprocess.run([*tool, "combine", *files], cwd=ROOT, env=env, check=True)
    xml = [*tool, "xml", "-o", "coverage.xml", "--fail-under=0"]
    subprocess.run(xml, cwd=ROOT, env=env, check=True)
    sys.exit(subprocess.run([*tool, "report"], cwd=ROOT, env=env).returncode)


# --- A failure on main files an issue (R9) -----------------------------------


def _groups(jobs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The planned jobs per tier, Python and operating system."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        tier = job["key"].split("-")[0]
        system = "macOS" if job["os"].startswith("macos") else "Ubuntu"
        groups.setdefault(f"{tier} tests, Python {job['python']}, {system}", []).append(
            job
        )
    return groups


@app.command
def issue(jobs: str, *, dry_run: bool = False) -> None:
    """File, update or close the ``ci-failure`` issues of this run on main.

    There is one issue per tier, Python and operating system, and only a run of
    the same three closes it. A planned job without a result counts as failed.

    Args:
        jobs: The planned jobs of every tier, as JSON lists separated by lines.
        dry_run: Log what would change and leave GitHub alone.
    """
    repo, commit = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"]
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    url = f"{server}/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    planned = [
        job for line in jobs.splitlines() if line.strip() for job in json.loads(line)
    ]
    results = {
        data["key"]: data
        for file in REPORTS.rglob("result-*.json")
        if (data := json.loads(file.read_text(encoding="utf-8")))
    }
    listed = _out(
        "gh", "issue", "list", "--label", LABEL_ISSUE, "--state", "open",
        "--limit", "100", "--json", "number,title,body",
    )  # fmt: skip
    open_issues = {item["title"]: item for item in json.loads(listed)}

    def github(*command: str) -> None:
        logger.info("gh {}", " ".join(command))
        if not dry_run:
            subprocess.run(["gh", *command], cwd=ROOT, check=True)

    for environment, group in _groups(planned).items():
        title = f"CI failure on main: {environment}"
        known = open_issues.get(title)
        broken = [j for j in group if not results.get(j["key"], {}).get("ok", False)]
        if not broken:
            # an older run that finishes late must not close a newer failure
            if known and _is_newer(repo, known["body"], commit):
                body = f"Passed at {commit}: {url}"
                github("issue", "close", str(known["number"]), "--comment", body)
            continue
        body = _issue_body(repo, commit, url, environment, broken, results)
        if known:
            github("issue", "comment", str(known["number"]), "--body", body)
            # the body keeps the newest failure, which a pass has to come after
            if _is_newer(repo, known["body"], commit):
                github("issue", "edit", str(known["number"]), "--body", body)
        else:
            colour = ["--color", "b60205", "--description", "A CI run on main failed"]
            github("label", "create", LABEL_ISSUE, "--force", *colour)
            github(
                "issue",
                "create",
                "--title",
                title,
                "--label",
                LABEL_ISSUE,
                "--body",
                body,
            )


def _is_newer(repo: str, body: str, commit: str) -> bool:
    """Whether ``commit`` holds the commit that the issue says failed."""
    failed = re.search(r"Commit: ([0-9a-f]{40})", body)
    return failed is None or _contains(repo, failed.group(1), commit)


def _issue_body(
    repo: str,
    commit: str,
    url: str,
    environment: str,
    broken: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
) -> str:
    """Name the failing tests, the run, the commit and the pull request behind it."""
    pulls = _api(
        f"repos/{repo}/commits/{commit}/pulls", '[.[] | "#\\(.number)"] | join(", ")'
    )
    lines = [
        f"The {environment}, failed on main.",
        "",
        f"- Commit: {commit}",
        f"- Pull request: {pulls or 'none'}",
        f"- Run: {url}",
        "",
    ]
    for job in broken:
        result = results.get(job["key"])
        if result is None:
            lines.append(f"- Job `{job['key']}` ended before its tests reported.")
            continue
        tests = result["failed"]
        lines += [f"- `{name}`" for name in tests[:30]]
        if len(tests) > 30:
            lines.append(f"- and {len(tests) - 30} more in `{job['key']}`")
        if not tests:
            lines.append(f"- Job `{job['key']}` failed with no failing test.")
    lines += [
        "",
        "Slow and integration tests run only after the merge, so the pull request "
        "passed without them. A run on main that passes the same tests in the same "
        "environment closes this issue.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    app()
