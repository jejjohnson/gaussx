<div align="center">

<img alt="gaussx-sketch" src="../../docs/assets/icon-sketch.svg" width="96">

# gaussx-sketch

**Random sketches and randomized factorisations for JAX: range finders, Nyström factors, randomized SVDs and eigendecompositions, interpolative and CUR decompositions and randomly pivoted Cholesky, from products with a matrix, on lineax and equinox.**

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
🎲 [Randomized API](https://jejjohnson.github.io/gaussx/reference/randomized/) ·
✂️ [Sketching API](https://jejjohnson.github.io/gaussx/reference/sketching/) ·
🗂️ [Capability index](https://jejjohnson.github.io/gaussx/capabilities/)

</div>

---

A kernel matrix over a million points, a Hessian available only as a Hessian-vector product, a covariance defined by a solver: many matrices worth factorising are never stored, only multiplied. Their spectra usually decay, so a few dozen directions carry almost all of them, and those directions can be found from a handful of products with random vectors. gaussx-sketch builds that approximation,

```math
\mathbf{A} \approx \mathbf{Q} \mathbf{Q}^\top \mathbf{A}
```

where $`\mathbf{A} \in \mathbb{R}^{M \times N}`$ is the matrix, reached only through products with it, and $`\mathbf{Q} \in \mathbb{R}^{M \times \ell}`$ is an orthonormal basis for the range of $`\mathbf{A} \boldsymbol{\Omega}`$, with $`\boldsymbol{\Omega} \in \mathbb{R}^{N \times \ell}`$ a random test matrix and $`\ell = k + p`$ the target rank $`k`$ plus a small oversampling $`p`$. Every routine here is a variation on it: the randomized SVD and eigendecomposition factor $`\mathbf{Q}^\top \mathbf{A}`$, the Nyström approximation of a positive semidefinite $`\mathbf{A}`$ reuses the products $`\mathbf{A} \boldsymbol{\Omega}`$ without a second pass, and the interpolative and CUR decompositions pick actual columns and rows. Randomly pivoted Cholesky reads the diagonal and single columns $`\mathbf{A} \mathbf{e}_j`$ instead of blocks.

```python
# Shapes: N points; k, the rank of the sketch
# (K, an (N, N) kernel operator, as in the quickstart)

# today (gaussx-sketch)
# Q, an orthonormal basis for the dominant range of K
# (N, N) → (N, k + p)
Q = gs.range_finder(K, rank, key=key)
# today (gaussx-sketch)
# K ≈ U diag(γ̂) Uᵀ from the products K Ω
# (N, N) → (N, k), (k,)
U, gamma = gs.nystrom_factors(K, rank, key=key)
```

Every routine takes a [lineax](https://github.com/patrick-kidger/lineax) operator and calls only its products, so a `lx.FunctionLinearOperator` around a matrix-free product works as well as a stored matrix, and the sketching matrices are [equinox](https://github.com/patrick-kidger/equinox) modules, sampled once and reused under `jit`. gaussx-sketch imports neither of the other gaussx packages; [gaussx-linalg](../gaussx-linalg/README.md) uses it for its Nyström and partial-Cholesky preconditioners and its randomized eigendecompositions.

gaussx-sketch is one package of the gaussx workspace; the [workspace README](../../README.md) introduces the others.

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_sketch_overview/gaussx_sketch_overview.png" alt="gaussx-sketch's overview: the range-finder approximation A ≈ QQᵀA, five factorisations built on it (a range basis, SVD and eigh, Nyström, factors that keep columns, randomly pivoted Cholesky), and the sketching matrices underneath" width="100%"></p>

## 🌟 Highlights

- 🔭 **Range finders**: `range_finder` and `qb` with oversampling and power iterations for slowly decaying spectra, from any sketch.
- 🎯 **Low-rank factorisations**: `randomized_svd`, `randomized_eigh` and `nystrom_factors`, the last positive semidefinite by construction and built from a single pass of products.
- 🧷 **Factorisations that keep columns**: `column_id` and `cur` return actual columns and rows of the matrix with an interpolation matrix, as `ColumnID` and `CUR`.
- 🪜 **Randomly pivoted Cholesky**: `rp_cholesky` needs only the diagonal and a column oracle, and returns its pivots, which serve as landmark or inducing points.
- 🎲 **Sketching matrices**: Gaussian, orthonormal, sparse-sign, row-sampling and subsampled randomized Hadamard sketches behind one `AbstractSketch` interface, with an $`O(d \log d)`$ `hadamard_transform`.
- 🪶 **No other gaussx import**: a library that needs only sketches installs this package alone.

## 📐 One basis, several factorisations

| Factorisation | Equation | Start from | Reach for it when |
|---|---|---|---|
| range basis | $`\mathbf{A} \approx \mathbf{Q} \mathbf{Q}^\top \mathbf{A}`$ | `range_finder`, `qb` | you need the dominant subspace, or $`\mathbf{B} = \mathbf{Q}^\top \mathbf{A}`$ for your own factorisation |
| truncated SVD | $`\mathbf{A} \approx \mathbf{U} \mathrm{diag}(\mathbf{s}) \mathbf{V}^\top`$ | `randomized_svd` | $`\mathbf{A}`$ is rectangular or not symmetric |
| partial eigendecomposition | $`\mathbf{A} \approx \mathbf{V} \mathrm{diag}(\boldsymbol{\lambda}) \mathbf{V}^\top`$ | `randomized_eigh` | $`\mathbf{A}`$ is symmetric and you need its extreme eigenpairs |
| Nyström | $`\mathbf{A} \approx (\mathbf{A} \boldsymbol{\Omega}) (\boldsymbol{\Omega}^\top \mathbf{A} \boldsymbol{\Omega})^{+} (\mathbf{A} \boldsymbol{\Omega})^\top`$ | `nystrom_factors` | $`\mathbf{A}`$ is positive semidefinite, as a kernel or covariance is |
| interpolative and CUR | $`\mathbf{A} \approx \mathbf{A}_{:,J} \mathbf{X}`$, $`\mathbf{A} \approx \mathbf{C} \mathbf{U} \mathbf{R}`$ | `column_id`, `cur` | the factors should be columns and rows of $`\mathbf{A}`$ itself |
| pivoted Cholesky | $`\mathbf{A} \approx \mathbf{F} \mathbf{F}^\top`$, $`\mathbf{F} \in \mathbb{R}^{N \times k}`$ | `rp_cholesky` | single columns are cheap and blocks of products are not |

The guarantees, and how the oversampling and power iterations change them, are on the [randomized linear algebra page](https://jejjohnson.github.io/gaussx/reference/randomized/).

## 📥 Install

gaussx-sketch is not on PyPI yet; install it from GitHub with Python 3.12 or later. It brings in JAX, lineax, equinox, einx and jaxtyping, and has no extras.

```bash
pip install "gaussx-sketch @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-sketch"
```

In a uv project that also uses the other gaussx packages, name the same tag for all of them, as the [workspace README](../../README.md#-install) shows.

## 🎲 Quickstart: a kernel matrix from k products

A squared-exponential kernel with lengthscale $`\ell = 0.1`$ on $`N = 1000`$ points in $`[0, 1]`$ gives a matrix $`\mathbf{K} \in \mathbb{R}^{N \times N}`$ whose eigenvalues decay faster than exponentially. Its Nyström approximation $`\hat{\mathbf{K}} = \mathbf{U} \mathrm{diag}(\hat{\boldsymbol{\gamma}}) \mathbf{U}^\top`$ needs only the $`k`$ products $`\mathbf{K} \boldsymbol{\Omega}`$; we measure the relative error $`\lVert \mathbf{K} - \hat{\mathbf{K}} \rVert_F / \lVert \mathbf{K} \rVert_F`$ at three ranks.

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_sketch as gs


jax.config.update("jax_enable_x64", True)

# Shapes: N = 1,000 points; k, the rank of the sketch


def rbf(a, b):
    # k(a, b) = exp(−(a − b)² / 2ℓ²), ℓ = 0.1
    # (n,), (m,) → (n, m)
    return jnp.exp(-0.5 * einx.subtract("n, m -> n m", a, b) ** 2 / 0.1**2)


# → (N,)
x = jnp.sort(jr.uniform(jr.key(0), (1000,)))
# K, a kernel matrix the sketch reaches only through products K V
# → (N, N)
K = lx.MatrixLinearOperator(rbf(x, x), lx.positive_semidefinite_tag)

for rank in (10, 20, 40):
    # today (gaussx-sketch)
    # K ≈ U diag(γ̂) Uᵀ from the k products K Ω, Ω Gaussian
    # (N, N) → (N, k), (k,)
    U, gamma = gs.nystrom_factors(K, rank, key=jr.key(1))
    # K̂ = U diag(γ̂) Uᵀ
    # (N, k), (k,) → (N, N)
    U_scaled = einx.multiply("n k, k -> n k", U, gamma)
    K_hat = einx.dot("n k, m k -> n m", U_scaled, U)
    # ‖K − K̂‖_F / ‖K‖_F
    # → ()
    err = jnp.linalg.norm(K.as_matrix() - K_hat) / jnp.linalg.norm(K.as_matrix())
    print(f"{rank} {err:.1e}")
```

This prints

```text
10 6.6e-02
20 2.3e-05
40 1.1e-12
```

that is, the relative error at ranks 10, 20 and 40: each doubling of the rank cuts it by several orders of magnitude, because the kernel's spectrum decays that fast, and by rank 40 the error is near $`10^{-12}`$. The products are the only access to $`\mathbf{K}`$, so replacing the stored matrix with a `lx.FunctionLinearOperator` whose product calls a fast kernel matrix-vector routine changes nothing in the loop.

## 🔬 What else is in the box

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_sketch_roles/gaussx_sketch_roles-dark.svg">
    <img alt="gaussx-sketch's 17 public names on the role ladder: the sketching matrices and the factors returned as structures, hadamard_transform as a primitive, and the factorisations as the setup beside them" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_sketch_roles/gaussx_sketch_roles-light.svg" width="100%">
  </picture>
</p>

gaussx-sketch has one public namespace, `gaussx_sketch`, with 17 names:

| Area | Symbols | Notes |
|---|---|---|
| Randomized factorisations | `range_finder`, `qb`, `randomized_svd`, `randomized_eigh`, `nystrom_factors`, `column_id`, `cur`, `rp_cholesky`, `ColumnID`, `CUR` | each takes a lineax operator, a rank and a key |
| Sketching matrices | `AbstractSketch`, `GaussianSketch`, `OrthonormalSketch`, `SparseSignSketch`, `RowSamplingSketch`, `SRHTSketch`, `hadamard_transform` | sampled once, applied as matrices; `range_finder(sketch=…)` takes any of them |

## 📖 Documentation

- **[Randomized linear algebra](https://jejjohnson.github.io/gaussx/reference/randomized/)**: the factorisations, their error bounds and their parameters.
- **[Sketching](https://jejjohnson.github.io/gaussx/reference/sketching/)**: the sketching matrices and when each pays off.
- **[Capability index](https://jejjohnson.github.io/gaussx/capabilities/)**: every public name with its package, generated from the code.

## 🧩 Ecosystem

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_sketch_ecosystem/gaussx_sketch_ecosystem-dark.svg">
    <img alt="Who imports gaussx-sketch: gaussx-linalg, argminax, radtrax and kernellib, each with the names it uses" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_sketch_ecosystem/gaussx_sketch_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| the operator interface the routines take | [lineax](https://github.com/patrick-kidger/lineax) |
| sketches as pytrees | [equinox](https://github.com/patrick-kidger/equinox) |

[gaussx-linalg](../gaussx-linalg/README.md) imports gaussx-sketch for its preconditioners and randomized decompositions. Outside the workspace, [kernellib](https://github.com/jejjohnson/kernellib), [argminax](https://github.com/jejjohnson/argminax) and [radtrax](https://github.com/jejjohnson/radtrax) import it directly.

## 🌳 Package layout

```text
packages/gaussx-sketch/
├── src/gaussx_sketch/
│   ├── _sketching/    ← sketching matrices and the Hadamard transform
│   └── _randomized/   ← range finder, SVD, eigh, Nyström, ID, CUR, RP-Cholesky
└── tests/
```

## ⚙️ Development

The package is developed in the gaussx workspace; run every command from the repository root, as the [workspace README](../../README.md#%EF%B8%8F-development) and [`AGENTS.md`](../../AGENTS.md) describe.

## 🎓 References

- Voronin, S. and Martinsson, P.-G. (2017). Efficient algorithms for CUR and interpolative matrix decompositions. *Advances in Computational Mathematics*, 43(3), 495–516.

The range finder and the randomized SVD follow Halko, Martinsson and Tropp (2011), the Nyström factors Tropp, Yurtsever, Udell and Cevher (2017, Algorithm 3), and randomly pivoted Cholesky Chen, Epperly, Tropp and Webber (2023); the [randomized linear algebra page](https://jejjohnson.github.io/gaussx/reference/randomized/) cites them where each algorithm is used.

## 📄 License

MIT, see [LICENSE](../../LICENSE).
