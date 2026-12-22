# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

`gaussx` is structured linear algebra, Gaussian distributions and
exponential-family primitives for JAX, built on lineax, equinox and matfree.
Its thesis: a covariance or precision matrix has structure (Kronecker, block,
low-rank, banded, Toeplitz, sparse), and every solve, log-determinant,
Cholesky and sample should exploit it instead of calling dense LAPACK.

pyrox (`pyrox-gp`, `pyrox-lgm`), finitevolX and spectraldiffx build on it, so
**gaussx is a library of primitives**: new code composes what is here, and
anything genuinely new lands where the next person will find and reuse it.

It is a uv workspace of three packages under `packages/`, each importing only
the ones before it: `gaussx-sketch` (import `gaussx_sketch`: `_sketching/`,
`_randomized/`), `gaussx-linalg` (`gaussx_linalg`: Layers 0 to 1.5) and
`gaussx-infer` (`gaussx_infer`: Layers 2 and 3). A module belongs to
`gaussx-infer` if it computes with a probability law, to `gaussx-sketch` if it
is randomized and reaches a matrix only through products with it, and to
`gaussx-linalg` otherwise; `tests/test_package_cut.py` checks the imports. A
fourth package, `gaussx`, holds no code: it re-exports the three, so
`import gaussx` gives every name. Every subpackage is private; the public API
of a package is its `__all__`, in `packages/<package>/src/<import name>/__init__.py`. Tests
follow the module they test (`packages/<package>/tests/`); the checks on the
whole repository stay in `tests/`. The
layers ([`docs/architecture.md`](docs/architecture.md) has the long form):

| Layer | Subpackages | Owns |
|---|---|---|
| 0 · Primitives | `_primitives/`, `_linalg/` | `solve`, `logdet`, `cholesky`, `diag`, `trace`, `sqrt`, `inv`, `eig`, `svd`, root decompositions; Woodbury, Schur, `safe_cholesky`, tridiagonal and Lyapunov solves |
| 1 · Operators | `_operators/`, `_tags.py`, `_sparse/`, `_builders/` | `Kronecker`, `BlockDiag`, `LowRankUpdate`, `KroneckerSum`, `SumOfKroneckers`, `BlockTriDiag`, `Toeplitz`, interpolated / masked operators, structural tags; `SparseOperator` + sparse Cholesky; GMRF precision builders |
| 1.5 · Strategies | `_strategies/`, `_preconditioners/`, `_solve_frontend.py` | *How* a solve / logdet is computed: `DenseSolver`, `CGSolver`, `BBMMSolver`, `MINRESSolver`, SLQ logdets, preconditioners, the `linear_solve` front door |
| 2 · Gaussians | `_gaussians/` | GMRFs; log-prob / entropy / KL sugar, conditioning, sampling; natural ↔ expectation parameters |
| 3 · Recipes | `_gp/`, `_ssm/`, `_quadrature/`, `_approximate/`, `_ensemble/` | GP conditioning, ELBOs, LOVE; SDE kernels, Kalman / RTS (sequential, parallel, infinite-horizon); quadrature and moment matching; BLR, natural gradients, ensemble Kalman |
| Outside the stack | `_sketching/`, `_randomized/` | Subspace embeddings, randomized SVD / eigh / Nyström factors, RP-Cholesky; these two import no other gaussx module (`tests/test_package_cut.py`) |

Recipes build on the layers below them. Layers 0, 1 and 1.5 form one dispatch core with import
cycles. Import gaussx modules at module scope; an in-function import is
allowed only on an import-cycle edge listed in `ALLOWED_LAZY_IMPORTS`
(`tests/test_lazy_imports.py`), with a `# lazy import, cycle: …` comment
(lazy `__getattr__` hooks are exempt).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What gaussx is built on, Reuse before you write, The three contracts, Python |
| `tests/**`, `packages/*/tests/**`, `conftest.py` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, The float32 lane, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a helper, a factorisation, an operator or a solver, find out
whether it exists:

1. **Search the capability index.** [`docs/capabilities.md`](docs/capabilities.md)
   lists every public gaussx name, grouped like the API reference, with a
   one-line summary; then the public API of lineax, matfree and optimistix;
   then the private toolkits below. It is generated (`uv run poe capabilities`) and
   checked in the unit tier, so it is current.
2. **Search the private toolkits** for plumbing gaussx's own modules share.
3. **If it is missing, add it at its layer**, in the subpackage that owns
   the concept, and export it; a helper two modules need goes into the
   owning toolkit, not inline in the one caller you have today.
4. **One object, one name.** Renames go through the deprecation policy
   (an alias that warns, a removal version), never a silent second name.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

A direct `jnp.linalg` call is fine on a small dense matrix that has no
structure to exploit (a dense fallback, a per-block factor); it is a defect
on an operator that has structure.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

Downstream users get gaussx's guidance through the Claude Code plugin in
`plugins/gaussx/` (published by `.claude-plugin/marketplace.json`) and
`docs/llms.txt`; see `docs/agents.md`. The plugin is a shelf:
`plugins/gaussx/tree/shelf.toml` lists three listed skills, seven units and
one entry per job, and every public name belongs to exactly one entry. When
you add, rename or remove a public name, put it in an entry of `shelf.toml`,
name it in that entry's file (`plugins/gaussx/skills/<skill>/shelf/<entry>.md`)
and run `uv run poe skill-shelf`. `tests/test_plugin_skill.py` checks the shelf in
the unit tier (every name covered, the generated parts current, every
`gaussx.X` the plugin names still public) and runs every `python` block of
the plugin in the slow lane. `scripts/skill_shelf.py` is the copy of the
shelf check that every GeoStack library carries: geostack owns it
(`scripts/templates/skill_shelf.py` there) and rewrites it here with
`python scripts/skill_tree.py --shelf-check gaussx`, so never edit it in
this repository. The "Builds on" block at the end of each
`SKILL.md` is generated by geostack's `scripts/skill_tree.py`; don't edit it.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier, x64 on (no coverage)
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-no-x64          # the float32 lane: part of the unit tier with x64 off
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier
uv run poe lint                 # ruff check .   (entire repo)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check packages/*/src
uv run poe capabilities         # regenerate docs/capabilities.md
uv run poe skill-shelf          # regenerate the generated parts of the plugin's skills
uv run poe docs                 # build the docs site into public/ and check every link
uv run poe docs-serve           # build, then serve the docs at http://127.0.0.1:8000
```

Run one test with `uv run pytest tests/operators/test_kronecker.py::test_name -v`.

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test`, `uv run poe test-docs` and `uv run poe test-no-x64`: zero failures (plus
   `uv run poe test-extended` on what you touched if it has slow tests).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes
   `tests/`, `scripts/` and `docs/notebooks/*.py`. Never lint a subdirectory.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck`
5. After changing a dependency or the version: `uv lock`, and commit
   `uv.lock` (CI runs `uv lock --check`; release PRs bump the lockfile's
   own gaussx version through release-please's `extra-files`). Runtime
   dependencies take `>=` floors and no upper bounds.
6. After changing a public API: `uv run poe capabilities`, then add the name to
   `plugins/gaussx/tree/shelf.toml` and run `uv run poe skill-shelf`.
7. After changing docstrings, `docs/`, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (needs mystmd: `npm install -g mystmd`).

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- Never push to or merge into `main` unless explicitly told to ("push to
  main", "merge to main"). Work on a feature branch, commit locally, and push
  only when asked. "Merge the branch" means push the feature branch, not
  merge into `main`.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(ssm): add …`); CI validates PR titles. Types:
  `feat`, `fix`, `deprecate`, `docs`, `style`, `refactor`, `perf`, `test`,
  `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a
  `BREAKING CHANGE:` footer.
- Releases are cut by release-please; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** Read the
  existing description first and only append checklist items or update
  their status. Change the title only to fix a Conventional Commits
  violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues. Committed design references live in
`docs/design/`. One planning page is published on purpose: the contents of the tutorial
series in `docs/notebooks/tutorials.md` lists notebooks before they are written,
and gives every row its status (exists or new).
