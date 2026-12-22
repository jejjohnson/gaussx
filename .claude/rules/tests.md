---
paths:
  - "tests/**"
  - "packages/*/tests/**"
  - "conftest.py"
---

# Tests

## What enforces them

Most rules here are tests in the unit tier, so CI tells you when one breaks.
Read the test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/operators/test_conformance.py` (+ `_zoo.py`) | Every operator × every primitive vs a dense reference; promised fast paths never densify |
| `tests/operators/test_lineax_interop.py` | Every operator works with lineax's own solvers and predicates |
| `tests/strategies/test_strategy_contract.py` | grad / vmap / float32 / `max_steps` for every strategy; preconditioner efficacy (all but a few representative cases are `slow`) |
| `tests/test_docs_dispatch_table.py` | The dispatch table in `docs/architecture.md` matches the `isinstance` chains |
| `tests/test_docs_api_coverage.py` | `__all__` ↔ `dir(gaussx)` ↔ `docs/api/*.md`, each name on its layer's page |
| `tests/test_capabilities.py` | `docs/capabilities.md` is current; no gaussx name shadows a lineax / optimistix one |
| `tests/test_plugin_skill.py` | Every public name belongs to one entry of the plugin's shelf; its generated parts are current; its examples run (slow) |
| `tests/test_docstring_signatures.py`, `tests/test_doctests.py`, `tests/test_docstrings.py` | Docstrings match signatures; examples run in both lanes; no Sphinx / RST markup |
| `tests/test_naming.py`, `tests/test_deprecations.py` | CamelCase-is-a-class and US spelling; every deprecation names a removal version and is removed on time |
| `tests/test_dtype_preservation.py` | float32 stays float32 under x64 |
| `tests/test_einx_convention.py` + ruff `TID251` | The einx convention |
| `tests/test_lazy_imports.py` | In-function imports only on the import-cycle edges in `ALLOWED_LAZY_IMPORTS`, each with a `# lazy import, cycle: …` comment |
| `tests/test_code_size.py` | Functions ≤ 150 lines, modules ≤ 800 (listed exceptions may only shrink, except `__init__.py`, the re-export list, whose ceiling rises only with new exports) |
| `tests/test_readme.py`, `tests/test_notebooks_in_sync.py` | README examples run; notebook `.py` / `.ipynb` pairs agree |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (heavy numerics, `jit`+`grad`+`vmap` sweeps, long scans). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional external backend (such as CHOLMOD), or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed; the unit tests run again in float32 |
| Pull request with the `ci:full` label (add it when the SSM filters, the distributions or a strategy's contract cases change) | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`, a ratchet that is never lowered to make a PR pass. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The weekly "Latest Dependencies" workflow re-resolves at the newest versions and at the declared floors, and opens a `ci-failure` issue of its own.

Most runtime is XLA compiling each eagerly run operation, so a test's cost is
the number of distinct programs it compiles. `conftest.py` turns on
JAX's persistent compilation cache; judge a test's tier with a cold cache
(`--durations`), since a lock update starts CI from one. `pytest-timeout` fails any test after 120 s; raise it for
one test with `@pytest.mark.timeout(...)`.

### The float32 lane

`conftest.py` enables x64 for the suite, so CI also runs the
paths of the `float32` lane (`[tool.geostack.ci]` in `pyproject.toml`) with `GAUSSX_TEST_X64=0`, where float64 does
not exist.

- Build test inputs in the active default float: the `gaussx_linalg._testing`
  `random_*` helpers do when `dtype` is `None`.
- Parametrise dtypes as `[jnp.float32, pytest.param(jnp.float64,
  marks=pytest.mark.x64_only(reason="float64 case"))]`.
- A test that genuinely needs float64 takes
  `@pytest.mark.x64_only(reason="...")`; the reason is required.

### Tests that assert on random draws

The `getkey` fixture is an `equinox.internal.GetKey` seeded per test from a
CRC of its node id, so a failure reproduces by rerunning it;
`EQX_GETKEY_SEED=<n>` overrides the seed, and a failing test prints a
copy-pasteable rerun line. `scripts/find_getkey_tests.py --dead` lists tests
that take `getkey` without using it (keep it empty).

- **Incidental randomness** (any model would do): `getkey` or `jr.key(0)`;
  a tolerance tuned on one draw must survive a short `EQX_GETKEY_SEED` sweep.
- **Sampling behaviour under test:** bound the estimator by its own sampling
  distribution (`gaussx_linalg._testing.assert_sample_moments`, 7σ by default), not
  a flat `atol` (gh-220).

Either way, say in a comment where the bound came from.
