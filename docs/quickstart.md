---
title: Quickstart
short_title: Quickstart
description: One Gaussian-process likelihood computed five ways with gaussx, and the calling conventions that are easy to miss.
---

# Quickstart

The [README](https://github.com/jejjohnson/gaussx#readme) computes one GP log-likelihood on a grid twice, densely and by Kronecker structure. This page takes the same model further: the same call `gaussian_log_prob(0, Σ, y)` runs a dense Cholesky, a Kronecker eigendecomposition, a Woodbury solve or an iterative solve depending on the operator it is given, and the prediction step reuses one solve for every test point.

## One Gaussian process, five ways

The model is a GP on a $20 \times 20$ grid in $[0, 1]^2$ with the product kernel $k(\mathbf{x}, \mathbf{x}') = k(x_1, x_1') k(x_2, x_2')$, where $k(a, b) = \exp(-(a - b)^2 / 2\ell^2)$ and $\ell = 0.2$, and noise variance $\sigma^2 = 0.01$, so $\boldsymbol{\Sigma} = \mathbf{K}_1 \otimes \mathbf{K}_1 + \sigma^2 \mathbf{I}$ with $\mathbf{K}_1 \in \mathbb{R}^{20 \times 20}$. The five routes are:

1. **Exact**: a dense Cholesky of the $400 \times 400$ matrix, $O(N^3)$.
2. **Grid**: $\boldsymbol{\Sigma}$ as a `SumOfKroneckers`, whose solve and log-determinant come from the eigendecompositions of the $20 \times 20$ factors.
3. **Inducing points**: $\boldsymbol{\Sigma} \approx \mathbf{Q} + \sigma^2 \mathbf{I}$ with $\mathbf{Q} = \mathbf{K}_{xz} \mathbf{K}_{zz}^{-1} \mathbf{K}_{zx}$ on an $8 \times 8$ grid of inducing points, solved by Woodbury, and Titsias's collapsed bound, which lies below the exact value.
4. **Iterative**: the dense $\boldsymbol{\Sigma}$ again, but solved by conjugate gradients with a stochastic Lanczos log-determinant (BBMM), which estimates the exact value.
5. **Prediction**: one solve $\boldsymbol{\alpha} = \boldsymbol{\Sigma}^{-1} \mathbf{y}$ cached for the predictive mean and variance at $10 \times 10$ test points, and a LOVE cache, a Lanczos approximation of $\boldsymbol{\Sigma}^{-1}$ whose variances cost $O(N k)$ per test point.

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float

import gaussx_infer as gi
import gaussx_linalg as gl


jax.config.update("jax_enable_x64", True)

Op = lx.AbstractLinearOperator
Scalar = Float[Array, ""]
PSD = lx.positive_semidefinite_tag

# Shapes: N = 20 × 20 = 400 grid points, M = 8 × 8 = 64 inducing points,
#         T = 10 × 10 = 100 test points, n = 20 points per grid axis
# k(x, x') = k(x₁, x₁') k(x₂, x₂'),  k(a, b) = exp(−(a − b)² / 2ℓ²),  ℓ = 0.2


def rbf(a: Float[Array, " n"], b: Float[Array, " m"]) -> Float[Array, "n m"]:
    return jnp.exp(-0.5 * einx.subtract("n, m -> n m", a, b) ** 2 / 0.2**2)


g: Float[Array, " n"] = jnp.linspace(0, 1, 20)  # (n,) grid axis
z: Float[Array, " 8"] = jnp.linspace(0, 1, 8)  # (8,) inducing axis
s: Float[Array, " 10"] = jnp.linspace(0, 1, 10)  # (10,) test axis
jitter: float = 1e-6  # keeps the Gram matrices numerically PD
K1: Float[Array, "n n"] = rbf(g, g) + jitter * jnp.eye(20)  # (n,) → (n, n)

# y = f(x) + ε,  f(x) = sin 6x₁ · cos 4x₂,  ε ~ 𝒩(0, σ²),  σ² = 0.01
f: Float[Array, " N"] = einx.multiply(  # (n,), (n,) → (N,)
    "a, b -> (a b)", jnp.sin(6 * g), jnp.cos(4 * g)
)
y: Float[Array, " N"] = f + 0.1 * jr.normal(jr.key(0), f.shape)  # (N,)
noise: float = 0.01  # σ²
zeros: Float[Array, " N"] = jnp.zeros(400)  # (N,) prior mean

# 1. Exact: K_y = K + σ²I, a dense Cholesky, O(N³)
K_y: Op = lx.MatrixLinearOperator(jnp.kron(K1, K1) + noise * jnp.eye(400), PSD)
# log p(y) = log 𝒩(y; 0, K_y)
mll_exact: Scalar = gi.gaussian_log_prob(zeros, K_y, y)  # (N,) → ()

# 2. Grid: K_y = K₁ ⊗ K₁ + σ² I ⊗ I, per-factor eigh, O(n³); equals mll_exact
K1_op: Op = lx.MatrixLinearOperator(K1, PSD)  # (n, n)
I_op: Op = lx.MatrixLinearOperator(jnp.eye(20), PSD)  # (n, n)
noise_op: Op = lx.MatrixLinearOperator(noise * jnp.eye(20), PSD)  # (n, n)
K_grid: Op = gl.SumOfKroneckers(
    gl.Kronecker(K1_op, K1_op),  # (N, N)
    gl.Kronecker(noise_op, I_op),  # (N, N)
)
mll_grid: Scalar = gi.gaussian_log_prob(zeros, K_grid, y)  # (N,) → ()

# 3. Inducing points: K_y ≈ Q + σ²I,  Q = K_xz K_zz⁻¹ K_zx = U Uᵀ, Woodbury O(N M²)
K_xz: Float[Array, "N M"] = jnp.kron(rbf(g, z), rbf(g, z))  # (N, M)
# (M, M), jittered
K_zz: Float[Array, "M M"] = jnp.kron(rbf(z, z), rbf(z, z)) + jitter * jnp.eye(64)
L_zz: Float[Array, "M M"] = jnp.linalg.cholesky(K_zz)  # (M, M)
U: Float[Array, "N M"] = einx.id(  # U = K_xz L_zz⁻ᵀ
    "m n -> n m",
    jax.scipy.linalg.solve_triangular(L_zz, einx.id("n m -> m n", K_xz), lower=True),
)
K_dtc: Op = gl.low_rank_plus_identity(U, scale=noise, psd=True)  # (N, N), rank M
mll_dtc: Scalar = gi.gaussian_log_prob(zeros, K_dtc, y)  # (N,) → ()
# Titsias' bound: log 𝒩(y; 0, Q + σ²I) − tr(K − Q) / 2σ²  ≤  mll_exact
elbo: Scalar = gi.collapsed_elbo(y, jnp.ones(400), K_xz, K_zz, noise)  # ()

# 4. Same K_y, iterative numerics: CG solves + stochastic Lanczos logdet (BBMM)
mll_bbmm: Scalar = gi.gaussian_log_prob(  # ≈ mll_exact, up to SLQ's MC error
    zeros, K_y, y, solver=gl.BBMMSolver(), key=jr.key(1)
)

# 5. Prediction: α = K_y⁻¹ y once;  μ* = K_*x α,  σ²* = k_** − k_*ᵀ K_y⁻¹ k_*
K_sx: Float[Array, "T N"] = jnp.kron(rbf(s, g), rbf(s, g))  # (T, N)
cache: gi.PredictionCache = gi.build_prediction_cache(K_grid, y)  # α, (N,)
mu: Float[Array, " T"] = gi.predict_mean(cache, K_sx)  # (T, N) → (T,)
var: Float[Array, " T"] = gi.predict_variance(cache, K_sx, jnp.ones(100))  # (T,)

# LOVE: a rank-k Lanczos cache of K_y⁻¹, then O(N k) per test point
love: gi.LOVECache = gi.love_cache(K_y, lanczos_order=100)  # k = 100
var_love: Float[Array, " T"] = 1.0 - jax.vmap(  # (T, N) → (T,)
    lambda k_s: gi.love_variance(love, k_s)
)(K_sx)

print(f"{mll_exact:.4f} {mll_grid:.4f} {mll_dtc:.4f} {elbo:.4f} {mll_bbmm:.4f}")
print(f"{jnp.max(jnp.abs(var - var_love)):.1e}")
```

This prints

```text
236.2605 236.2605 235.7856 228.6207 241.3659
3.1e-07
```

The exact and grid likelihoods agree to every digit printed, the inducing-point likelihood is close to them, Titsias's bound lies below the exact value as it must, and the BBMM value is a stochastic estimate of the exact one (its log-determinant comes from random probe vectors), so it differs from it by Monte Carlo error. The second line is the largest gap between the LOVE variances and the exact predictive variances. Every route runs under `jax.jit` and differentiates with `jax.grad`.

## Calling conventions

A few details that are easy to miss:

- `kronecker_posterior_predictive(...)` requires `K_test_diag_factors=`, so that the predictive variances use the exact prior diagonal at the test points instead of reconstructing it from cross-covariances.
- `ssm_to_naturals(A, Q, mu_0, P_0)` takes the transition noise `Q` of shape `(N - 1, d, d)` and `P_0` separately, the same layout as `pyrox_gauss.MarkovGaussian`; any other number of `Q` blocks raises a `ValueError`.
- Kernel operators, Nyström and random-feature operators, HSIC and MMD, Falkon and EigenPro live in [kernellib](https://github.com/jejjohnson/kernellib). They are lineax operators and work with every gaussx primitive and strategy.
- Each package has one public namespace: `gaussx_sketch`, `gaussx_linalg` and `gaussx_infer`. The thin `gaussx` package re-exports all three, so the examples in the notebooks that write `gaussx.solve` run unchanged.
