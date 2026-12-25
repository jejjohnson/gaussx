<div align="center">

<img alt="gaussx-linalg" src="../../docs/assets/icon-linalg.svg" width="96">

# gaussx-linalg

**Structured linear algebra for JAX: lineax operators that know their structure, the primitives that dispatch on it, and solver and log-determinant strategies for when no structure helps, on lineax, equinox, matfree and gaussx-sketch.**

[![Tests](https://github.com/jejjohnson/gaussx/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/gaussx/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/gaussx/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/gaussx/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/gaussx/)
[![codecov](https://codecov.io/gh/jejjohnson/gaussx/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/gaussx)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../../LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

📖 [Documentation](https://jejjohnson.github.io/gaussx/) ·
🧱 [Operators API](https://jejjohnson.github.io/gaussx/reference/operators/) ·
⚙️ [Primitives API](https://jejjohnson.github.io/gaussx/reference/primitives/) ·
🎚️ [Solvers API](https://jejjohnson.github.io/gaussx/reference/solvers/) ·
🏛️ [Architecture](https://jejjohnson.github.io/gaussx/architecture/)

</div>

---

A covariance on a grid is a Kronecker product, a state-space prior is block-tridiagonal, an inducing-point approximation is low rank plus a diagonal, and a stationary kernel on a regular grid is Toeplitz. Hand any of them to `jnp.linalg.solve` and the structure is gone: the solve costs $`O(N^3)`$ and the matrix has to fit in memory. gaussx-linalg keeps each matrix as a lineax operator whose type is its structure, and computes

```math
\mathbf{x} = \mathbf{A}^{-1} \mathbf{b}
```

where $`\mathbf{A} \in \mathbb{R}^{N \times N}`$ is the operator and $`\mathbf{b}, \mathbf{x} \in \mathbb{R}^{N}`$ the right-hand side and the solution, by the cheapest route the type allows: per factor for a Kronecker product, by Woodbury for a low-rank update, by block Cholesky for a block-tridiagonal matrix. The log-determinant $`\log \lvert \det \mathbf{A} \rvert`$, the Cholesky factor, the diagonal, the trace, the square root and the inverse dispatch the same way. When the structure gives no fast path, a solver strategy says how to compute them instead (densely, by conjugate gradients, by stochastic Lanczos quadrature), without changing the code that asked.

```python
# Shapes: N rows; k, the rank of the update
# (d, U and b as in the quickstart)

# today (gaussx-linalg)
# A = diag(d) + U Uᵀ, held as its factors
# (N,), (N, k) → (N, N)
A = gl.low_rank_plus_diag(d, U, psd=True)
# today (gaussx-linalg)
# x = A⁻¹ b by Woodbury, O(N k²)
# (N, N), (N,) → (N,)
x = gl.solve(A, b)
# today (gaussx-linalg)
# the same solve by conjugate gradients, from products with A only
# (N, N), (N,) → (N,)
x_cg = gl.solve(A, b, solver=gl.CGSolver())
```

None of it is a new framework. Every operator subclasses [lineax](https://github.com/patrick-kidger/lineax)'s `AbstractLinearOperator` and registers lineax's predicates, so lineax's own solvers accept it, and every operator and strategy is an [equinox](https://github.com/patrick-kidger/equinox) module, so it passes through `jit`, `grad` and `vmap`. The stochastic trace and diagonal estimates, the Lanczos and Golub–Kahan decompositions behind the SLQ log-determinants, the matrix functions behind `sqrt` and LSMR come from [matfree](https://github.com/pnkraemer/matfree). The partial eigendecomposition of `eig` and the Krylov route of `matrix_function` run their own Lanczos loop instead, which restarts from a fresh orthogonal vector where matfree's breaks down near full rank. The Nyström and partial-Cholesky preconditioners, sketch-and-precondition least squares and the randomized routes of `eig`, `svd` and `root_decomposition` take their factors from [gaussx-sketch](../gaussx-sketch/README.md).

gaussx-linalg is one package of the gaussx workspace; the [workspace README](../../README.md) introduces the others, [gaussx-sketch](../gaussx-sketch/README.md) below it and [gaussx-infer](../gaussx-infer/README.md), which builds Gaussian inference on it.

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_linalg_overview/gaussx_linalg_overview.png" alt="gaussx-linalg's overview: one operator whose type is its structure, and the five operations that take the cheapest route its type allows" width="100%"></p>

## 🌟 Highlights

- 🧱 **Structure is a type**: `Kronecker`, `KroneckerSum`, `SumOfKroneckers`, `BlockDiag`, `BlockTriDiag`, `LowRankUpdate`, `DiagonalizedOperator`, `Toeplitz`, `InterpolatedOperator`, `MaskedOperator` and `SparseOperator`, with lazy sums, scalings and products.
- 🔀 **One verb per operation**: `solve`, `logdet`, `cholesky`, `diag`, `trace`, `sqrt`, `inv`, `eig` and `svd` look at the operator's type first and fall back to a dense computation only when no structure applies, warning with `DenseFallbackWarning` when they densify a structured operator.
- 🔭 **Matrix-free spectral and curvature tools**: `matrix_function(fn, A)` returns $`f(\mathbf{A})`$ as an operator (per block, through a factored eigenbasis, or by Lanczos as a `KrylovFunction`), `hessian_operator(f, θ)` is $`\nabla^2 f`$ applied by Hessian-vector products, `eig` finds the largest or the smallest eigenpairs, and `eig_with_info`, `diag_with_info`, `diag_inv_with_info` and `trace_with_info` return the residuals or the standard error with the answer.
- 💤 **Lazy where it can be**: `cholesky`, `sqrt` and `inv` return operators (the Cholesky of a Kronecker product is the Kronecker product of the factors' Choleskys), so a chain of them never forms a dense matrix.
- 🎚️ **Numerics as an argument**: `solver=` takes `DenseSolver`, `CGSolver`, `PreconditionedCGSolver`, `MINRESSolver`, `LSMRSolver`, `BBMMSolver`, `MultigridSolver` or `SparseCholeskySolver`, and `ComposedSolver` pairs any solve strategy with any log-determinant strategy (`SLQLogdet`, `NystromLogdet`, `DenseLogdet`).
- 🧮 **Sparse matrices**: `SparseOperator` on a static pattern, with a symbolic and a numeric sparse Cholesky and a solve with its own gradient rule.
- 🏗️ **Builders of precisions**: random-walk, Besag, BYM2, AR(1) and Matérn SPDE precision matrices for GMRFs, as block-tridiagonal or sparse operators.

## 📐 What structure buys you

Every primitive dispatches on the operator it is given. A dense matrix costs $`O(n^3)`$ to solve or factor; these do not:

| Operator | Represents | `solve` | `logdet` |
|---|---|---|---|
| `Kronecker` | $`\mathbf{A}_1 \otimes \ldots \otimes \mathbf{A}_k`$, $`N = \prod_i n_i`$ | $`O(\sum_i n_i^3 + N \sum_i n_i)`$, per factor | $`O(\sum_i n_i^3)`$, scaled sum |
| `KroneckerSum` | $`\mathbf{A}_1 \oplus \mathbf{A}_2 = \mathbf{A}_1 \otimes \mathbf{I} + \mathbf{I} \otimes \mathbf{A}_2`$ | joint eigenbasis, $`O(n_A^3 + n_B^3 + N(n_A + n_B))`$ | $`\sum_{ij} \log(\gamma_{1,i} + \gamma_{2,j})`$ |
| `SumOfKroneckers` | $`\mathbf{A}_1 \otimes \mathbf{B}_1 + \mathbf{A}_2 \otimes \mathbf{B}_2`$ | whiten, then per-factor `eigh` | eigenvalue sum |
| `BlockDiag` | $`\mathrm{blockdiag}(\mathbf{A}_1, \ldots, \mathbf{A}_k)`$ | $`O(\sum_i b_i^3)`$, per block | $`O(\sum_i b_i^3)`$, per block |
| `BlockTriDiag` | symmetric block-tridiagonal, $`T`$ blocks of size $`d`$ | $`O(T d^3)`$, block Cholesky | $`O(T d^3)`$ |
| `LowRankUpdate` | $`\mathbf{A}_0 + \mathbf{U} \mathrm{diag}(\mathbf{d}) \mathbf{V}^\top`$, rank $`k`$ | $`O(n k^2 + k^3)`$, Woodbury | $`O(n k^2 + k^3)`$, determinant lemma |
| `DiagonalizedOperator` | $`\mathbf{W}^{-1} \mathrm{diag}(\boldsymbol{\gamma}) \mathbf{W}`$ (FFT, DCT, `circulant`) | $`O(n \log n)`$, transform pair | $`O(n)`$, $`\sum_i \log \lvert \gamma_i \rvert`$ |
| `SparseOperator` | a sparse matrix on a static pattern | sparse Cholesky, or CG when large and PSD | sparse Cholesky, or an SLQ estimate |
| `MaskedOperator` | rows and columns of a base operator | capacitance solve | dense |
| `Toeplitz`, `InterpolatedOperator` | stationary kernels on grids, KISS-GP | $`O(n \log n)`$ products for CG | SLQ through a strategy |
| `c * A`, `-A`, `A @ B`, a tagged `A` | wrappers | unwrap and recurse | unwrap and recurse |

Everything else falls back to an exact dense solve, or to the strategy you pass. The [architecture page](https://jejjohnson.github.io/gaussx/architecture/) has the full operator × primitive table, and a test checks it against the dispatch code.

## 📥 Install

gaussx-linalg is not on PyPI yet; install it from GitHub with Python 3.12 or later, together with gaussx-sketch, which it imports. It brings in JAX, lineax, equinox, matfree, einx, jaxtyping, NumPy and SciPy, and has no extras.

```bash
pip install \
  "gaussx-sketch @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-sketch" \
  "gaussx-linalg @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-linalg"
```

In a uv project, name the same tag for both, as the [workspace README](../../README.md#-install) shows, so that uv resolves them from one checkout.

## 🧪 Quickstart: one solve, three routes

Take $`\mathbf{A} = \mathrm{diag}(\mathbf{d}) + \mathbf{U} \mathbf{U}^\top`$ with $`N = 2000`$ rows and an update of rank $`k = 20`$, where $`\mathbf{d} \in \mathbb{R}^{N}`$ is a positive diagonal and $`\mathbf{U} \in \mathbb{R}^{N \times k}`$ the low-rank factor. Held as a `LowRankUpdate`, its solve is one $`k \times k`$ solve by the Woodbury identity and its log-determinant comes from the determinant lemma, both $`O(N k^2)`$. We compare that route with conjugate gradients, which only multiplies by $`\mathbf{A}`$, and with a dense Cholesky of the $`2000 \times 2000`$ matrix.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_linalg as gl


jax.config.update("jax_enable_x64", True)

# Shapes: N = 2,000 rows; k = 20, the rank of the update

key_d, key_U, key_b = jr.split(jr.key(0), 3)
# d, a positive diagonal
# → (N,)
d = 1.0 + jr.uniform(key_d, (2000,))
# U, the low-rank factor
# → (N, k)
U = jr.normal(key_U, (2000, 20)) / jnp.sqrt(20.0)
# → (N,)
b = jr.normal(key_b, (2000,))

# today (gaussx-linalg)
# A = diag(d) + U Uᵀ, held as its factors
# (N,), (N, k) → (N, N)
A = gl.low_rank_plus_diag(d, U, psd=True)
# today (gaussx-linalg)
# x = A⁻¹ b by Woodbury: one (k, k) solve, O(N k²)
# (N, N), (N,) → (N,)
x = gl.solve(A, b)
# today (gaussx-linalg)
# log det A by the determinant lemma, O(N k²)
# (N, N) → ()
ld = gl.logdet(A)

# today (gaussx-linalg)
# the same solve by conjugate gradients, from products with A only
# (N, N), (N,) → (N,)
x_cg = gl.solve(A, b, solver=gl.CGSolver(rtol=1e-10, atol=1e-10))
# the dense reference, an O(N³) factorisation
# (N, N) → (N, N)
A_dense = lx.MatrixLinearOperator(A.as_matrix(), lx.positive_semidefinite_tag)
x_dense = gl.solve(A_dense, b, solver=gl.DenseSolver())
ld_dense = gl.logdet(A_dense)

err = jnp.max(jnp.abs(x - x_dense))
err_cg = jnp.max(jnp.abs(x_cg - x_dense))
print(f"{ld:.6f} {abs(ld - ld_dense):.1e} {err:.1e} {err_cg:.1e}")
```

This prints `863.343968 2.3e-13 1.7e-14 8.6e-11`: the log-determinant from the determinant lemma, which is $`2 \times 10^{-13}`$ from the dense one; the Woodbury solve, which matches the dense solution to $`2 \times 10^{-14}`$; and conjugate gradients, run to a tolerance of $`10^{-10}`$, which land $`9 \times 10^{-11}`$ away. Swap `low_rank_plus_diag` for a `Kronecker` product or a `BlockTriDiag` and the same two calls take that operator's route instead. The [solver strategies notebook](https://jejjohnson.github.io/gaussx/solver-strategies/) compares the iterative strategies and their preconditioners.

## 🔬 What else is in the box

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_linalg_roles/gaussx_linalg_roles-dark.svg">
    <img alt="gaussx-linalg's main names on the role ladder: structures, primitives and strategies, with matfree and gaussx-sketch, lineax's solvers and the setup functions beside them" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_linalg_roles/gaussx_linalg_roles-light.svg" width="100%">
  </picture>
</p>

gaussx-linalg has one public namespace, `gaussx_linalg`, with 182 names:

| Area | Symbols | Notes |
|---|---|---|
| Operators | `Kronecker`, `KroneckerSum`, `SumOfKroneckers`, `BlockDiag`, `BlockTriDiag`, `LowRankUpdate`, `DiagonalizedOperator`, `Toeplitz`, `InterpolatedOperator`, `MaskedOperator`, `SparseOperator`, `KrylovFunction`, `circulant`, `low_rank_plus_diag`, `sum_operator`, `product_operator` | 41 names; every one is a lineax operator with its predicates registered |
| Tags | `kronecker_tag`, `low_rank_tag`, `block_diagonal_tag`, `is_kronecker`, `is_low_rank`, `is_block_tridiagonal` | gaussx's structure tags and predicates, beside the lineax ones it re-exports |
| Primitives | `solve`, `logdet`, `cholesky`, `diag`, `trace`, `sqrt`, `inv`, `eig`, `svd`, `matrix_function`, `inv_quad_logdet`, `trace_and_diag`, `root_decomposition` | structural dispatch, then a dense fallback |
| Estimates with their error | `eig_with_info`, `diag_with_info`, `diag_inv_with_info`, `trace_with_info`, `EigInfo`, `EstimateInfo` | the answer with Ritz residuals or a standard error, and whether a tolerance was met |
| Dense and small helpers | `woodbury_solve`, `schur_complement`, `safe_cholesky`, `add_jitter`, `tridiagonal_solve`, `discrete_lyapunov_solve`, `selected_inverse`, `solve_matrix`, `quadratic_form`, `gauss_newton_precision`, `hessian_operator` | for the per-block and per-factor work the operators delegate, and curvature operators of a scalar function |
| Strategies | `DenseSolver`, `AutoSolver`, `CGSolver`, `PreconditionedCGSolver`, `MINRESSolver`, `LSMRSolver`, `BBMMSolver`, `MultigridSolver`, `StochasticDualDescentSolver`, `SparseCholeskySolver`, `SLQLogdet`, `NystromLogdet`, `ComposedSolver` | how a solve or log-determinant is computed, decoupled from what |
| Preconditioners | `JacobiPreconditioner`, `NystromPreconditioner`, `PartialCholeskyPreconditioner`, `FITCPreconditioner` | for the conjugate-gradient family |
| Front door | `linear_solve`, `linear_solve_with_info`, `as_linear_operator` | one entry for an operator or a bare `(matvec, shape)` pair |
| Sparse Cholesky | `symbolic_cholesky`, `sparse_cholesky`, `SparseCholeskyFactor`, `SymbolicCholesky` | a static pattern, then numeric factorisations under `jit` |
| Builders | `rw1_structure`, `rw2_structure`, `besag_structure`, `bym2_precision`, `ar1_precision`, `spde_precision` | GMRF precision matrices as block-tridiagonal or sparse operators |

## 📖 Documentation

- **[Architecture](https://jejjohnson.github.io/gaussx/architecture/)**: the layers and the operator × primitive dispatch table.
- **[Operators](https://jejjohnson.github.io/gaussx/reference/operators/)**, **[primitives](https://jejjohnson.github.io/gaussx/reference/primitives/)**, **[linear-algebra helpers](https://jejjohnson.github.io/gaussx/reference/linalg/)**, **[solvers](https://jejjohnson.github.io/gaussx/reference/solvers/)** and **[sparse matrices](https://jejjohnson.github.io/gaussx/reference/sparse/)**: the API reference of this package.
- **[Capability index](https://jejjohnson.github.io/gaussx/capabilities/)**: every public name with its package, generated from the code.

## 🧩 Ecosystem

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_linalg_ecosystem/gaussx_linalg_ecosystem-dark.svg">
    <img alt="Who imports gaussx-linalg: the stack repositories in their layers, each with the areas of gaussx-linalg it uses" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_linalg_ecosystem/gaussx_linalg_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| the operator interface, its tags and lineax's own solvers | [lineax](https://github.com/patrick-kidger/lineax) |
| modules as pytrees | [equinox](https://github.com/patrick-kidger/equinox) |
| stochastic trace estimates, Lanczos and Golub–Kahan, matrix functions, LSMR | [matfree](https://github.com/pnkraemer/matfree) |
| the randomized factors behind the Nyström and partial-Cholesky preconditioners | [gaussx-sketch](../gaussx-sketch/README.md) |
| kernel matrices as operators | [kernellib](https://github.com/jejjohnson/kernellib) |
| the P1 finite-element matrices behind SPDE precisions | [functax](https://github.com/jejjohnson/functax), wrapped by kernellib |

gaussx-infer builds on gaussx-linalg, and so does most of the stack directly: [kernellib](https://github.com/jejjohnson/kernellib), [argminax](https://github.com/jejjohnson/argminax), [filterax](https://github.com/jejjohnson/filterax), [vardax](https://github.com/jejjohnson/vardax), [manipy](https://github.com/jejjohnson/manipy), [spectraldiffx](https://github.com/jejjohnson/spectraldiffx), [gridax](https://github.com/jejjohnson/gridax), the pyrox packages ([pyrox-gauss, pyrox-gp, pyrox-lgm, pyrox-nn and pyrox-ssm](https://github.com/jejjohnson/pyrox)), gauss-flows-models in [gauss_flows](https://github.com/jejjohnson/gauss_flows), the sesmax packages ([sesmax-core, sesmax-ocean and sesmax-param](https://github.com/jejjohnson/sesmax)), [plumax](https://github.com/jejjohnson/plumax) and [radtrax](https://github.com/jejjohnson/radtrax).

## 🌳 Package layout

```text
packages/gaussx-linalg/
├── src/gaussx_linalg/
│   ├── _operators/        ← structured operators and their lazy algebra
│   ├── _tags.py           ← structure tags and predicates
│   ├── _primitives/       ← solve, logdet, cholesky, … with dispatch
│   ├── _linalg/           ← Woodbury, Schur, tridiagonal and Lyapunov solves
│   ├── _strategies/       ← solve and log-determinant strategies
│   ├── _preconditioners/  ← preconditioners for the CG family
│   ├── _sparse/           ← sparse Cholesky and its gradient
│   ├── _builders/         ← GMRF precision matrices
│   └── _testing.py        ← random operators and dense references for tests
└── tests/
```

## ⚙️ Development

The package is developed in the gaussx workspace; run every command from the repository root, as the [workspace README](../../README.md#%EF%B8%8F-development) and [`AGENTS.md`](../../AGENTS.md) describe.

## 🎓 References

- Gardner, J. R., Pleiss, G., Weinberger, K. Q., Bindel, D. and Wilson, A. G. (2018). GPyTorch: Blackbox matrix-matrix Gaussian process inference with GPU acceleration. *NeurIPS*.
- Fong, D. C.-L. and Saunders, M. A. (2011). LSMR: An iterative algorithm for sparse least-squares problems. *SIAM Journal on Scientific Computing*, 33(5), 2950–2971.
- Wenger, J., Pleiss, G., Hennig, P., Cunningham, J. P. and Gardner, J. R. (2022). Preconditioning for scalable Gaussian process hyperparameter optimization. *ICML*, PMLR 162, 23751–23780.
- Frangella, Z., Tropp, J. A. and Udell, M. (2023). Randomized Nyström preconditioning. *SIAM Journal on Matrix Analysis and Applications*, 44(2), 718–752.
- Rue, H. and Held, L. (2005). *Gaussian Markov Random Fields: Theory and Applications*. Chapman & Hall/CRC.

## 📄 License

MIT, see [LICENSE](../../LICENSE).
