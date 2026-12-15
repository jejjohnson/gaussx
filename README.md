<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="gaussx" src="docs/assets/logo-light.svg" width="340">
</picture>

**Structured linear algebra and Gaussian inference for JAX, in three packages (random sketches, structured operators with their solvers, and the Gaussian computations built on them), on lineax, equinox, matfree and optimistix.**

[![Tests](https://github.com/jejjohnson/gaussx/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/gaussx/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/gaussx/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/gaussx/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/gaussx/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/gaussx/)
[![codecov](https://codecov.io/gh/jejjohnson/gaussx/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/gaussx)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

📖 [Documentation](https://jejjohnson.github.io/gaussx/) ·
🚀 [Quickstart](https://jejjohnson.github.io/gaussx/quickstart/) ·
📚 [API reference](https://jejjohnson.github.io/gaussx/reference/) ·
🗂️ [Capability index](https://jejjohnson.github.io/gaussx/capabilities/) ·
🧭 [Design](https://github.com/jejjohnson/geostack/blob/main/docs/design/gaussx_layout.md)

</div>

---

<!-- --8<-- [start:intro] -->
A Gaussian process marginal likelihood, a Kalman update, an ensemble analysis and a Laplace approximation spend almost all their time in two operations on one covariance: a solve and a log-determinant. Written with dense matrices, each costs $`O(N^3)`$, and the structure that made the problem cheap (a grid, a low rank, a Markov chain, a sparse precision) is thrown away before the first flop. gaussx keeps the covariance as an operator that knows its structure, and evaluates

```math
\log \mathcal{N}(\mathbf{y}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = -\frac{1}{2} (\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu}) - \frac{1}{2} \log \det \boldsymbol{\Sigma} - \frac{N}{2} \log 2\pi
```

where $`\mathbf{y} \in \mathbb{R}^{N}`$ is the observation, $`\boldsymbol{\mu} \in \mathbb{R}^{N}`$ the mean and $`\boldsymbol{\Sigma} \in \mathbb{R}^{N \times N}`$ the covariance, held as a lineax operator whose type says its structure. The two costly terms, $`\boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})`$ and $`\log \det \boldsymbol{\Sigma}`$, are dispatched on that type, and the Gaussian computations above them (conditioning, KL divergences, GP and state-space recipes, quadrature, ensemble updates) inherit whichever path the structure allows.

```python
# Shapes: N observations; n₁ × n₂ = N
# (K1, K2, noise and y as in the quickstart)

# today (gaussx-linalg)
# Σ = K₁ ⊗ K₂ + σ² I₁ ⊗ I₂, held as its factors
# (n₁, n₁), (n₂, n₂) → (N, N)
Sigma = gl.SumOfKroneckers(gl.Kronecker(K1, K2), gl.Kronecker(noise, eye))
# today (gaussx-linalg)
# log det Σ from the factors' eigendecompositions
# (N, N) → ()
ld = gl.logdet(Sigma)
# today (gaussx-infer)
# log 𝒩(y; 0, Σ)
# (N,), (N, N), (N,) → ()
log_p = gi.gaussian_log_prob(jnp.zeros(N), Sigma, y)
```

None of it is a new framework. Every operator is a [lineax](https://github.com/patrick-kidger/lineax) `AbstractLinearOperator` and every object an [equinox](https://github.com/patrick-kidger/equinox) module, so they pass through `jit`, `grad` and `vmap` and work with lineax's own solvers. The stochastic trace and log-determinant estimates, the Lanczos and Golub–Kahan decompositions, matrix functions and LSMR come from [matfree](https://github.com/pnkraemer/matfree), and the discrete algebraic Riccati equation is an [optimistix](https://github.com/patrick-kidger/optimistix) fixed point differentiated by its implicit adjoint.
<!-- --8<-- [end:intro] -->

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_workspace_overview/gaussx_workspace_overview.png" alt="The gaussx workspace: the solve and log-determinant of a Gaussian log-density are dispatched on the covariance's structure (gaussx-linalg), a sketch stands in when only products are cheap (gaussx-sketch), and the Gaussian recipes inherit that path (gaussx-infer)" width="100%"></p>

## 🌟 Highlights

- 🧱 **Structure is a type**: `Kronecker`, `KroneckerSum`, `BlockDiag`, `BlockTriDiag`, `LowRankUpdate`, `Toeplitz`, `SparseOperator` and a dozen more each carry their own `solve`, `logdet`, `cholesky`, `diag` and `trace`.
- 🔁 **One call, many paths**: `gaussian_log_prob(mu, Sigma, y)` runs a dense Cholesky, a per-factor eigendecomposition, a Woodbury solve or an iterative solve depending on what `Sigma` is.
- 🎚️ **Numerics as an argument**: `solver=` takes `DenseSolver`, `CGSolver`, `PreconditionedCGSolver`, `BBMMSolver` or a `ComposedSolver` of a solve strategy and a log-determinant strategy, without changing the model code.
- 🔭 **Questions about one operator, matrix-free**: `matrix_function` applies $`f(\mathbf{A})`$ to vectors, `hessian_operator` turns a scalar function into its Hessian as an operator, `eig` finds the largest or the smallest eigenpairs, and the `*_with_info` forms of `eig`, `diag`, `diag_inv` and `trace` report residuals or a standard error with the answer.
- 🎲 **Products only**: `gaussx-sketch` builds range finders, Nyström factors and randomized SVDs from products with a matrix, and pivoted Cholesky factors from its diagonal and single columns, so the matrix need never be stored.
- 📈 **Gaussian recipes**: sparse and Kronecker GPs with LOVE variances, Kalman filters and RTS smoothers (sequential, square-root and parallel-in-time), sigma-point and Gauss–Hermite quadrature, ensemble Kalman analyses, natural-gradient updates, and BayesCG, which returns a Gaussian over the error of a solve stopped early.
- 🧩 **Install what you use**: three packages, each importing only the ones before it, so a library that needs the solvers does not pull in the Gaussian recipes.

<!-- --8<-- [start:inside] -->
## 📐 One density, three packages

Each piece of the equation above has one home:

| Piece of the equation | Package | Start from |
|---|---|---|
| $`\boldsymbol{\Sigma}`$ and its structure: a grid, a low rank, blocks, a sparse precision, a stationary kernel | `gaussx-linalg`, operators | `Kronecker`, `LowRankUpdate`, `BlockTriDiag`, `SparseOperator`, `Toeplitz` |
| $`\boldsymbol{\Sigma}^{-1} \mathbf{r}`$ and $`\log \det \boldsymbol{\Sigma}`$ by structure | `gaussx-linalg`, primitives | `solve`, `logdet`, `cholesky`, `inv_quad_logdet` |
| the same by iteration, when no structure helps | `gaussx-linalg`, strategies | `CGSolver`, `BBMMSolver`, `SLQLogdet`, `NystromPreconditioner` |
| a low-rank stand-in for $`\boldsymbol{\Sigma}`$ from products $`\boldsymbol{\Sigma} \mathbf{V}`$, without storing it | `gaussx-sketch` | `range_finder`, `nystrom_factors`, `randomized_svd`, `rp_cholesky` |
| $`\mathcal{N}(\mathbf{y}; \boldsymbol{\mu}, \boldsymbol{\Sigma})`$ and what follows from it | `gaussx-infer`, Gaussians | `gaussian_log_prob`, `conditional`, `condition_linear`, `gaussian_kl`, `GaussianMRF` |
| the models built on the density | `gaussx-infer`, recipes | `collapsed_elbo`, `kalman_filter`, `GaussHermiteIntegrator`, `enkf_analysis` |

The packages form a chain: `gaussx-sketch` imports neither of the others, `gaussx-linalg` imports `gaussx-sketch` (for its preconditioners and randomized decompositions), and `gaussx-infer` imports `gaussx-linalg`. A fourth package, `gaussx`, re-exports every name of the three under `import gaussx`. Each package README has its own quickstart: [gaussx-sketch](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-sketch), [gaussx-linalg](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-linalg) and [gaussx-infer](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-infer).
<!-- --8<-- [end:inside] -->

<!-- --8<-- [start:install] -->
## 📥 Install

None of the four packages is on PyPI yet; install them from GitHub with Python 3.12 or later, naming each package you need and the ones it imports:

| Package | Import name | Holds | Imports |
|---|---|---|---|
| `gaussx-sketch` | `gaussx_sketch` | random sketches, randomized factorisations | none of the others |
| `gaussx-linalg` | `gaussx_linalg` | operators, primitives, solver strategies | `gaussx-sketch` |
| `gaussx-infer` | `gaussx_infer` | Gaussians, GP and state-space recipes, quadrature, ensembles | `gaussx-linalg` |
| `gaussx` | `gaussx` | every name of the three | all three |

```bash
pip install \
  "gaussx-sketch @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-sketch" \
  "gaussx-linalg @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-linalg" \
  "gaussx-infer @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-infer"
```

A library that needs only the solvers installs the first two, and one that needs only the sketches installs the first. The packages have no extras. In a uv project, name one tag for every gaussx package, so that uv resolves them from one checkout. Every tag of the repository holds all four packages; `gaussx-infer-v0.11.1` is the newest:

```toml
[tool.uv.sources]
gaussx-sketch = { git = "https://github.com/jejjohnson/gaussx", rev = "gaussx-infer-v0.11.1", subdirectory = "packages/gaussx-sketch" }
gaussx-linalg = { git = "https://github.com/jejjohnson/gaussx", rev = "gaussx-infer-v0.11.1", subdirectory = "packages/gaussx-linalg" }
gaussx-infer = { git = "https://github.com/jejjohnson/gaussx", rev = "gaussx-infer-v0.11.1", subdirectory = "packages/gaussx-infer" }
```

The gaussx-linalg names added after that tag (`matrix_function`, `KrylovFunction`, `hessian_operator`, the `*_with_info` forms and `which="smallest"` in `eig`) are on `main` and arrive with the next gaussx-linalg release.

gaussx imports no NumPyro. The NumPyro distributions built on it (`MultivariateNormal`, `MultivariateNormalPrecision`, `MarkovGaussian` and the `LGSSM` family) live in [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss).
<!-- --8<-- [end:install] -->

<!-- --8<-- [start:quickstart] -->
## 🧮 Quickstart: a GP likelihood on a grid, dense and by structure

A Gaussian process on a $`30 \times 40`$ grid with a product kernel has the covariance $`\boldsymbol{\Sigma} = \mathbf{K}_1 \otimes \mathbf{K}_2 + \sigma^2 \mathbf{I}`$, where $`\mathbf{K}_1 \in \mathbb{R}^{30 \times 30}`$ and $`\mathbf{K}_2 \in \mathbb{R}^{40 \times 40}`$ are the kernel matrices of the two axes and $`\sigma^2 = 0.01`$ the noise variance. Written as a Kronecker sum, its log-determinant and solve come from the eigendecompositions of the two factors; written densely, from a Cholesky of a $`1200 \times 1200`$ matrix. The data $`\mathbf{y}`$ are a smooth field on the grid plus noise.

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_infer as gi
import gaussx_linalg as gl


jax.config.update("jax_enable_x64", True)

# Shapes: N = 30 × 40 = 1,200 grid points; n₁ = 30, n₂ = 40 points per axis


def rbf(a, b, ell):
    # k(a, b) = exp(−(a − b)² / 2ℓ²)
    # (n,), (m,) → (n, m)
    return jnp.exp(-0.5 * einx.subtract("n, m -> n m", a, b) ** 2 / ell**2)


# → (n₁,), (n₂,)
x1 = jnp.linspace(0.0, 1.0, 30)
x2 = jnp.linspace(0.0, 1.0, 40)
# K₁, K₂, the kernel matrix of each axis, jittered
# → (n₁, n₁), (n₂, n₂)
K1 = rbf(x1, x1, 0.2) + 1e-6 * jnp.eye(30)
K2 = rbf(x2, x2, 0.3) + 1e-6 * jnp.eye(40)
# y = f + ε,  f(x) = sin 6x₁ · cos 4x₂,  ε ~ 𝒩(0, σ² I)
# (n₁,), (n₂,) → (N,)
f = einx.multiply("a, b -> (a b)", jnp.sin(6.0 * x1), jnp.cos(4.0 * x2))
y = f + 0.1 * jr.normal(jr.key(0), (1200,))

# today (gaussx-linalg)
# Σ = K₁ ⊗ K₂ + σ² I₁ ⊗ I₂, never formed
# (n₁, n₁), (n₂, n₂) → (N, N)
psd = lx.positive_semidefinite_tag
Sigma = gl.SumOfKroneckers(
    gl.Kronecker(lx.MatrixLinearOperator(K1, psd), lx.MatrixLinearOperator(K2, psd)),
    gl.Kronecker(
        lx.MatrixLinearOperator(0.01 * jnp.eye(30), psd),
        lx.MatrixLinearOperator(jnp.eye(40), psd),
    ),
)
# today (gaussx-infer)
# log 𝒩(y; 0, Σ), from per-factor eigendecompositions
# (N,), (N, N), (N,) → ()
log_p = gi.gaussian_log_prob(jnp.zeros(1200), Sigma, y)

# the same density with Σ dense, a Cholesky of a (1,200, 1,200) matrix
# (N, N) → ()
dense = lx.MatrixLinearOperator(Sigma.as_matrix(), psd)
log_p_dense = gi.gaussian_log_prob(jnp.zeros(1200), dense, y)

print(f"{log_p:.6f} {log_p_dense:.6f} {abs(log_p - log_p_dense):.1e}")
```

This prints `931.935629 931.935629 5.0e-11`: the two routes give the same log-likelihood, and their gap of $`5 \times 10^{-11}`$ is rounding in the last digits float64 holds for a number of that size. Only the call that builds `Sigma` decides which one runs. The [docs quickstart](https://jejjohnson.github.io/gaussx/quickstart/) runs the same likelihood three more ways (inducing points, iterative BBMM, and prediction with a LOVE cache) and lists the calling conventions that are easy to miss.
<!-- --8<-- [end:quickstart] -->

## 🔬 What else is in the box

Each package README tables its own names by area. In short:

| Package | Areas | Names |
|---|---|---|
| [`gaussx-sketch`](packages/gaussx-sketch/README.md) | sketching matrices, randomized factorisations | 17 |
| [`gaussx-linalg`](packages/gaussx-linalg/README.md) | operators and tags, primitives, solver and log-determinant strategies, preconditioners, sparse Cholesky, builders of structured matrices, matrix functions and Hessians | 182 |
| [`gaussx-infer`](packages/gaussx-infer/README.md) | Gaussians and GMRFs, the exponential family, Gaussian processes, state-space models, quadrature and likelihoods, approximate inference and ensembles, BayesCG | 196 |

## 📓 Tutorials

The notebooks run on the published packages and are rendered in the [docs](https://jejjohnson.github.io/gaussx/):

| # | Group | Notebooks |
|---|---|---|
| 1 | Operators | [basics](docs/notebooks/basics.ipynb), [operator zoo](docs/notebooks/operator_zoo.ipynb), [sugar operations](docs/notebooks/sugar_ops.ipynb), [Woodbury solve](docs/notebooks/woodbury_solve.ipynb), [Kronecker eigendecomposition](docs/notebooks/kronecker_eigen.ipynb) |
| 2 | Solvers | [solver comparison](docs/notebooks/solver_comparison.ipynb), [solver strategies](docs/notebooks/solver_strategies.ipynb), [differentiating through solve](docs/notebooks/differentiating_solve.ipynb), [LOVE cross-validation](docs/notebooks/love_crossval.ipynb) |
| 3 | Gaussian processes | [kernel regression](docs/notebooks/kernel_regression.ipynb), [GP on a 2D grid](docs/notebooks/gp_2d_grid.ipynb), [structured GP](docs/notebooks/structured_gp.ipynb), [sparse variational GP](docs/notebooks/sparse_variational_gp.ipynb), [whitened SVGP and BLR](docs/notebooks/whitened_svgp.ipynb) |
| 4 | Distributions and inference | [exponential family](docs/notebooks/exponential_family.ipynb), [conditional distributions](docs/notebooks/conditional_distributions.ipynb), [Bayesian updates](docs/notebooks/bayesian_updates.ipynb), [uncertainty propagation](docs/notebooks/uncertainty_propagation.ipynb), [expectation propagation](docs/notebooks/expectation_propagation.ipynb), [natural-gradient VI](docs/notebooks/natural_gradient_vi.ipynb) |
| 5 | State-space models and ensembles | [Kalman filter](docs/notebooks/kalman_filter.ipynb), [parallel Kalman](docs/notebooks/parallel_kalman.ipynb), [ensemble Kalman](docs/notebooks/ensemble_kalman.ipynb) |

## 📖 Documentation

- **[Quickstart](https://jejjohnson.github.io/gaussx/quickstart/)**: one GP likelihood five ways, and the calling conventions.
- **[Vision](https://jejjohnson.github.io/gaussx/vision/)**: why gaussx exists and what it leaves to other libraries.
- **[Architecture](https://jejjohnson.github.io/gaussx/architecture/)**: the layers and the operator × primitive dispatch tables.
- **[API reference](https://jejjohnson.github.io/gaussx/reference/)**: every public name, by area.
- **[Capability index](https://jejjohnson.github.io/gaussx/capabilities/)**: every public name in one table, with its package, generated from the code.
- **[Layout design](https://github.com/jejjohnson/geostack/blob/main/docs/design/gaussx_layout.md)**: why gaussx is three packages and where each module went.

## 🧩 Ecosystem

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_workspace_ecosystem/gaussx_workspace_ecosystem-dark.svg">
    <img alt="Who imports the gaussx workspace: the stack repositories in their layers, each tagged with the gaussx packages it imports" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_workspace_ecosystem/gaussx_workspace_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| linear operators, their tags and lineax's own solvers | [lineax](https://github.com/patrick-kidger/lineax) |
| modules as pytrees | [equinox](https://github.com/patrick-kidger/equinox) |
| stochastic trace estimates, Lanczos and Golub–Kahan, matrix functions, LSMR | [matfree](https://github.com/pnkraemer/matfree) |
| the Riccati fixed point and its implicit adjoint | [optimistix](https://github.com/patrick-kidger/optimistix) |
| NumPyro distributions on gaussx's Gaussians | [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss) |
| kernels, kernel operators, Nyström and RFF features | [kernellib](https://github.com/jejjohnson/kernellib) |
| the localisation tapers and great-circle distances | [kernellib](https://github.com/jejjohnson/kernellib) and [geophysix](https://github.com/jejjohnson/geophysix) |
| the P1 finite-element matrices behind SPDE precisions | [functax](https://github.com/jejjohnson/functax), wrapped by kernellib |

Most of the GeoStack imports gaussx: kernellib, [argminax](https://github.com/jejjohnson/argminax), [filterax](https://github.com/jejjohnson/filterax), [vardax](https://github.com/jejjohnson/vardax), [integrix](https://github.com/jejjohnson/integrix), [pyrox](https://github.com/jejjohnson/pyrox), [gauss_flows](https://github.com/jejjohnson/gauss_flows), [manipy](https://github.com/jejjohnson/manipy), [spectraldiffx](https://github.com/jejjohnson/spectraldiffx), [gridax](https://github.com/jejjohnson/gridax), [sesmax](https://github.com/jejjohnson/sesmax), [plumax](https://github.com/jejjohnson/plumax) and [radtrax](https://github.com/jejjohnson/radtrax). Each package README says which of them imports it.

## 🌳 Repository layout

```text
gaussx/
├── packages/
│   ├── gaussx-sketch/    ← sketches and randomized factorisations
│   ├── gaussx-linalg/    ← operators, primitives, strategies
│   ├── gaussx-infer/     ← Gaussians and the recipes built on them
│   └── gaussx/           ← re-exports the three; no code of its own
├── docs/                 ← MyST site: guides, API reference, notebooks
├── plugins/gaussx/       ← agent skills and the reuse reviewer
└── tests/                ← workspace-level tests (public API, docs, plugin)
```

## ⚙️ Development

```bash
uv run poe install       # uv sync --all-groups + pre-commit hooks
uv run poe test          # the unit tier, x64 on (no coverage)
uv run poe test-docs     # the tests that read a README, a page or a notebook
uv run poe test-no-x64   # the float32 lane: part of the unit tier with x64 off
uv run poe lint          # ruff check .
uv run poe format        # ruff format . && ruff check --fix .
uv run poe typecheck     # ty check packages/*/src
uv run poe docs-serve    # build, then serve the docs at http://127.0.0.1:8000
```

[`AGENTS.md`](AGENTS.md) has the conventions, the test tiers and the release process.

## 🎓 References

The papers behind the main algorithms; each package README lists those of its own area.

- Rue, H. and Held, L. (2005). *Gaussian Markov Random Fields: Theory and Applications*. Chapman & Hall/CRC.
- Titsias, M. (2009). Variational learning of inducing variables in sparse Gaussian processes. *AISTATS*.
- Gardner, J. R., Pleiss, G., Weinberger, K. Q., Bindel, D. and Wilson, A. G. (2018). GPyTorch: Blackbox matrix-matrix Gaussian process inference with GPU acceleration. *NeurIPS*.
- Särkkä, S. and García-Fernández, Á. F. (2021). Temporal parallelization of Bayesian smoothers. *IEEE Transactions on Automatic Control*, 66(1), 299–306.

## 📄 License

MIT, see [LICENSE](LICENSE).
