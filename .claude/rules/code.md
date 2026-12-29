---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## What gaussx is built on

Each foundation brings a rule. Breaking one runs fine eagerly and fails
under `jit`, `grad` or `vmap`, or in someone else's pipeline.

| Library | gaussx uses it for | The rule it brings |
|---|---|---|
| **lineax** | `AbstractLinearOperator`, property tags, `is_*` predicates, solvers | Every structured matrix is a lineax operator. Register lineax's predicates and structure functions for it. Tag PSD operators (an untagged PSD matrix gets LU, a tagged one Cholesky). Don't re-wrap a lineax operator or solver that already does the job. |
| **equinox** | Immutable `eqx.Module` pytrees, `eqx.error_if`, `filter_*` transforms | Operators, strategies, states and results are `eqx.Module`s, never dataclasses (a dataclass is not a pytree). Hashable metadata is a static field. Runtime failures under `jit` go through `eqx.error_if`. |
| **matfree** | Lanczos, Arnoldi, SLQ, Hutchinson, matrix functions | Never hand-roll a Krylov decomposition or stochastic trace / diagonal estimator. One exception: the partial eigendecomposition of `eig` / `eigvals` / `eigh_generalized`, the partial `svd` and the matvec of `KrylovFunction` (`matrix_function`) run their own Lanczos loop in `_primitives/_lanczos.py`, because matfree's `tridiag_sym` normalises a residual that has broken down and returns wrong Ritz pairs near full rank (gh-649), or NaN when the start vector spans an invariant subspace; it restarts from a fresh orthogonal vector instead and is differentiated by ordinary autodiff. The nonsymmetric forms (`KrylovFunction` with `dense_fn`, `expm_multiply`, `eig(rank=)`) use the Arnoldi version of the same loop, since matfree's `hessenberg` breaks down the same way, and have their own derivatives (`_arnoldi.py`, `_eig_arnoldi.py`). Everything else uses `matfree.decomp`. |
| **optimistix** | Fixed points and roots with implicit-differentiation adjoints (`dare`) | Use it instead of a hand-written `while_loop` when gradients must flow through an iteration. |
| **einx** | Every array operation that names axes | Contractions, transposes, reshapes, axis reductions and inserted-axis broadcasts go through `gaussx_linalg._einx` (rules below). |
| **jaxtyping** | Shape annotations (`Float[Array, "n n"]`) | Annotate every public array argument and return. |
| **jax** | `jit`, `grad`, `vmap`, x64, PRNG | Pure functions, explicit keys, the input dtype preserved, no Python control flow on traced values. |

gaussx imports no NumPyro. The NumPyro distribution classes built on it (`MultivariateNormal`, `MultivariateNormalPrecision`, `MarkovGaussian`, the `LGSSM` family, `GMRFDistribution`) live in [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss); `tests/test_lazy_imports.py` checks that `import gaussx` loads no numpyro module.

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| `jnp.linalg.solve` / `cho_solve` / `solve_triangular` on a covariance | `gaussx.solve(A, b)` on a PSD-tagged operator (`lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)`) |
| `jnp.linalg.slogdet`, `2 * sum(log(diag(L)))` | `gaussx.logdet(A)`; from an existing factor, `cholesky_logdet` |
| `jnp.linalg.cholesky` + jitter retries | `gaussx.cholesky` (lazy, structure-preserving); `safe_cholesky` / `add_jitter` for ill-conditioned dense input |
| `jnp.linalg.inv(A) @ B`, explicit inverses | `gaussx.inv` (lazy), `solve_matrix` / `solve_columns` / `solve_rows` |
| Woodbury / matrix-determinant-lemma code, `K + U Uᵀ` | `LowRankUpdate`, `low_rank_plus_diag`, `woodbury_solve` |
| `jnp.kron(A, B)` then a solve | `Kronecker`; `A ⊗ I + I ⊗ B` is `KroneckerSum`; `Σᵢ Aᵢ ⊗ Bᵢ` is `SumOfKroneckers` |
| A block-diagonal or block-tridiagonal (state-space) solve | `BlockDiag`, `BlockTriDiag`, `tridiagonal_solve` |
| A Toeplitz / circulant matvec with FFTs | `Toeplitz`, `circulant`, `DiagonalizedOperator` |
| A CG loop, a preconditioner, a matrix-free solve | `CGSolver`, `PreconditionedCGSolver`, `*Preconditioner`, `linear_solve` / `as_linear_operator` for a bare `matvec` |
| Stochastic logdet / trace / diagonal | `SLQLogdet`, `BBMMSolver`, `inv_quad_logdet`, `trace_and_diag`; below them, `matfree.stochtrace` / `matfree.funm` |
| Lanczos, Arnoldi, bidiagonalisation | `matfree.decomp` (`tridiag_sym`, `hessenberg`, `bidiag`) |
| Gaussian log-density, entropy, KL, conditioning, sampling | `gaussian_log_prob`, `gaussian_entropy`, `gaussian_kl`, `conditional`, `sample_mvn`; for a structured precision, `GaussianMRF` |
| Natural ↔ mean / expectation parameter conversions | `gaussx_infer._gaussians` conversions (`mean_cov_to_natural`, `natural_to_mean_cov`, …) |
| A Kalman filter / RTS smoother, SDE → state space | `kalman_filter`, `rts_smoother`, `parallel_kalman_filter`, `MaternSDE` and the other `SDEKernel`s, `discretize_mfd` |
| Gauss-Hermite / unscented / cubature expectations | `GaussHermiteIntegrator`, `UnscentedIntegrator`, `CubatureIntegrator`, `expected_log_likelihood` |
| GP predictive mean / variance, ELBOs, whitening | `predict_mean`, `predict_variance`, `collapsed_elbo`, `variational_elbo_gaussian`, `whiten_covariance`, `love_cache` |
| EnKF / ETKF / localisation / inflation | `enkf_analysis`, `etkf_analysis`, `etkf_transform`, `localized_kalman_gain`, `inflate_*` (the tapers themselves are kernellib's) |
| A Newton / fixed-point iteration you need gradients through | `optimistix.root_find` / `fixed_point` |
| `jnp.einsum`, `.reshape`, `.T` on arrays, `x[:, None]`, `axis=` reductions | `gaussx_linalg._einx` (`einsum`, `rearrange`, `reduce`, `repeat`) and `einx.add` / `einx.multiply` / … |
| Random PD test matrices, dense references, moment checks (tests) | `gaussx_linalg._testing` (`random_pd_operator`, `random_kronecker_pd`, `dense_solve`, `assert_sample_moments`, …) |
| A deprecation warning | `gaussx_linalg._deprecation.warn_deprecated` |
| Default iterative tolerances | `gaussx_linalg._strategies._tolerances` (`resolve_tolerance`) |
| Routing a `solver=` argument | `gaussx_linalg._strategies._dispatch` (`dispatch_solve`, `dispatch_logdet`) |
| Registering a new operator with lineax | `gaussx_linalg._operators._utils.register_lineax_structure_functions` |

## The three contracts

Everything composes because it keeps three contracts. The long form is
[`docs/architecture.md`](../../docs/architecture.md) and the conventions in
[`docs/api/index.md`](../../docs/api/index.md); each rule below names the test
that enforces it.

### 1. Operators: lineax operators that dispatch

- **Subclass `lx.AbstractLinearOperator`** (an `eqx.Module`) and implement
  `mv`, `as_matrix`, `transpose`, `in_structure`, `out_structure`. Hold
  arrays and child operators as fields; hashable metadata (shapes, sparsity
  patterns) as static fields. Never mutate.
- **Register its properties.** Every lineax predicate (`is_symmetric`,
  `is_diagonal`, `is_positive_semidefinite`, `is_negative_semidefinite`,
  `is_tridiagonal`, `is_lower_triangular`, `is_upper_triangular`,
  `has_unit_diagonal`), the matching gaussx `is_*` predicate for its
  structure tag (`gaussx_linalg._tags`), and the structure functions via
  `register_lineax_structure_functions` (gh-410); most operators register
  in `_operators/__init__.py` (adding a class to `_ALL_TRIDIAG_DEFAULTS`
  there also registers its structure functions), a few in their own module
  (`ToeplitzCholesky`, `SparseOperator`, `SpectralFunction`). A missing
  registration surfaces as
  `NotImplementedError` deep inside a lineax solver.
- **Dispatch, don't densify.** A fast path is an `isinstance` branch in the
  primitive (`_primitives/_solve.py`, `_logdet.py`, …), before the dense
  fallback. A structured path never calls `as_matrix()` on the structured
  operator. When a structured operator must be densified anyway, warn with
  `DenseFallbackWarning` and name the matrix-free alternative.
- **Lazy over dense.** `cholesky`, `sqrt` and `inv` return operators where
  structure allows.
- **Document the dispatch.** Every branch has its row and cell in the
  dispatch table in `docs/architecture.md`
  (`tests/test_docs_dispatch_table.py`).
- **Join the zoo.** Every exported operator class has a case in
  `tests/operators/_zoo.py` and `tests/operators/test_conformance.py`
  (`ZOO`), which checks `mv` / transpose against `as_matrix`, every primitive
  against a dense reference, and, for promised fast paths, that `as_matrix`
  is never called. Known gaps are `xfail(strict=True)` with their issue.

### 2. Solver strategies: interchangeable numerics

- **Subclass `AbstractSolveStrategy`, `AbstractLogdetStrategy` or
  `AbstractSolverStrategy`** (`_strategies/_base.py`). A strategy changes
  *how* a solve or logdet is computed, never *what*; math code takes
  `solver: AbstractSolverStrategy | None = None`, where `None` means
  structural dispatch, and routes it with `dispatch_solve` /
  `dispatch_logdet`.
- **Keep the strategy contract** (`tests/strategies/test_strategy_contract.py`):
  `jax.grad` with respect to the operator and the right-hand side matches the
  dense gradient; `vmap` over right-hand sides matches a loop; a
  default-constructed strategy solves a float32 system of condition number
  1e3; an iterative strategy that runs out of `max_steps` **raises**
  (lineax's `throw=True`, or `eqx.error_if`) instead of returning an
  unconverged iterate.
- **Tolerances default to `None`** and resolve per dtype
  (`_strategies/_tolerances.py`).
- **A preconditioner earns its place**: at rank `k < n` it at least halves
  the CG steps (same suite).

### 3. JAX numerics: safe under every transform

- **Pure functions.** Arrays and operators in, arrays and operators out. No
  global state, no in-place updates, no printing.
- **Explicit randomness.** Every stochastic routine takes a `key`; split it,
  never reuse it.
- **Preserve the dtype.** float32 in gives float32 out, even with x64 on
  (`tests/test_dtype_preservation.py`, gh-408). Build constants with the
  input's dtype; don't let a Python float or `jnp.float64` promote.
- **Traceable control flow.** No Python `if` / `while` on traced values; use
  `jnp.where`, `lax.cond`, `lax.scan`, `lax.while_loop`. Shapes and
  structure are static; values are traced.
- **Differentiable.** A routine on the gradient path differentiates
  correctly through `jit` and `vmap`; a custom rule (`jax.custom_vjp`, as in
  `_sparse/_vjp.py`) is tested against finite differences or a dense
  gradient.
- **The einx convention.** Contractions and matrix products of arrays
  (`gaussx_linalg._einx.einsum`), transposes, permutations, flatten / unflatten
  (`rearrange`), axis reductions (`reduce`, not `jnp.sum(x, axis=...)`), and
  broadcasts that insert an axis (`einx.add` / `subtract` / `multiply` /
  `divide`, or `repeat`, not `x[:, None]`). Exempt: lineax operator methods
  (`op.T`, `op.mv`, `op @ other`), plain `L @ z` matrix–vector products, full
  reductions with no axis, elementwise ops on same-shaped arrays, and
  constructors (`jnp.diag`, `jnp.eye`, `jnp.kron`). ruff `TID251` bans
  `jnp.einsum` / `transpose` / `moveaxis` / `reshape`;
  `tests/test_einx_convention.py` caps the legacy constructs at their current
  counts, so new code adds none (lower a ceiling when you convert old sites).

### The public API

- **Export** a new public name from `packages/<package>/src/<import name>/__init__.py` (`import X as X`
  and an entry in `__all__`), list it in the `members:` block of its layer's
  page in `docs/api/` (`tests/test_docs_api_coverage.py`), and run
  `uv run poe capabilities`.
- **Name it by the rules** in [`docs/api/index.md`](../../docs/api/index.md#naming):
  US spelling, CamelCase only for classes, `*Result` / `*State` / `*Cache` /
  `*Decomposition` / `*Params` containers, `solve_<rhs-shape>` vs
  `<structure>_solve`, KL(first ‖ second). `tests/test_naming.py` checks
  only the mechanical parts (CamelCase is a class, US spelling); the rest is
  for review.
- **Deprecate, don't break.** Renames and removals follow the
  [deprecation policy](../../docs/api/index.md#deprecation-policy): a
  `GaussxDeprecationWarning` naming the replacement and the removal version
  (`tests/test_deprecations.py`).
- **Docstrings.** Google style; jaxtyping shapes; the equation in Unicode or
  MathJax `$…$` (no Sphinx / RST markup such as `:math:` or `.. math::`,
  `tests/test_docstrings.py`); `Args:` matching the signature and a `Returns:`
  (`tests/test_docstring_signatures.py`); and a runnable `>>>` example under
  `Examples:` for every new public name. Doctests run in both the x64 and the
  float32 lane, so print rounded floats, shapes or type names, not raw arrays
  (`tests/test_doctests.py`; the headline API is in `_MUST_HAVE_EXAMPLES`).

## Python

`from __future__ import annotations` in every module, type hints on
every public function, Google-style docstrings, pure functions with side
effects isolated and explicit.
