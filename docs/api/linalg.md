# Linear-Algebra Utilities

Numerically careful building blocks shared by the higher layers: robust
factorizations, classical matrix identities in operator form, and batched /
matrix-RHS solve helpers.

## Robust factorization & hygiene

`safe_cholesky` retries with geometrically growing diagonal jitter inside a
statically-bounded `jax.lax.fori_loop` (JIT-compatible and reverse-mode
differentiable) when a matrix is not numerically positive-definite;
`symmetrize` removes the floating-point asymmetry that accumulates in
covariance updates. The jitter follows the size of the matrix unless you give
absolute numbers, and `safe_cholesky_with_info` reports how much was added.

`cholesky_append` adds rows to a factor when new readings arrive, and
`PaddedCholesky` does the same in arrays of a fixed size, for `jit` and
`lax.scan`.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [safe_cholesky, safe_cholesky_with_info, SafeCholeskyInfo, symmetrize, cholesky_append, PaddedCholesky]

## Matrix identities

Woodbury, Schur complements, and conditional (Schur-complement) variances —
the identities behind every Gaussian conditioning step, exposed directly so
recipes never re-derive them.

`conditional_variance` takes `(K_XX_diag, K_XZ, A_X, S_u=None)`; the pre-#152
three-positional form `conditional_variance(base_diag, A_X, S_u)` is no longer
accepted.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [woodbury_solve, schur_complement, conditional_variance, diag_conditional_variance, cov_transform, sandwich, hadamard_product, trace_product]

## Marginal variances & selected inverses

`diag_inv` returns $\mathrm{diag}(\boldsymbol{\Lambda}^{-1})$ — the marginal variances
of a Gaussian with precision $\boldsymbol{\Lambda}$ — and dispatches on structure before
falling back to dense Cholesky or Hutchinson:

| Structure | Path | Cost |
|---|---|---|
| `BlockTriDiag` (rw1, rw2, ar1, temporal SDE priors) | block Takahashi recursion, `selected_inverse` | $O(N d^3)$ |
| `Kronecker` $\mathbf{A} \otimes \mathbf{B}$ | $\mathrm{diag}(\mathbf{A}^{-1}) \otimes \mathrm{diag}(\mathbf{B}^{-1})$ | per factor |
| `KroneckerSum` $\mathbf{A} \oplus \mathbf{B}$ (grid Laplacians, SPDE on a raster) | $(\mathbf{U}_A \odot \mathbf{U}_A) \mathbf{M} (\mathbf{U}_B \odot \mathbf{U}_B)^\top$, $[\mathbf{M}]_{ij} = 1/(\gamma^A_i + \gamma^B_j)$ | $O(H^2 W + H W^2)$ |
| $\mathbf{A} \otimes \mathbf{B} + c\mathbf{I}$ | same, with $[\mathbf{M}]_{ij} = 1/(\gamma^A_i \gamma^B_j + c)$ | per factor |

`pinv=True` drops the zero eigenvalues of an intrinsic precision on a
grid. A factor that already carries its eigenbasis (`DiagonalizedOperator`,
`KroneckerSum`) keeps it, so `solve`, `logdet` and `diag_inv` of a
space-time $\mathbf{A} \otimes \mathbf{B} + c\mathbf{I}$ never form the spatial factor $\mathbf{B}$.

```python
# Posterior sd of an AR(1) trend under Gaussian noise: Λ + σ⁻² I stays block-tridiagonal
H = gaussx.BlockTriDiag(
    precision.diagonal + jnp.eye(1) / sigma**2, precision.sub_diagonal
)
sd = jnp.sqrt(gaussx.diag_inv(H))  # O(N), not O(N³)

# Prior sd of an intrinsic field on an H × W grid: two small matrix products
sd = jnp.sqrt(gaussx.diag_inv(gaussx.KroneckerSum(L_H, L_W), pinv=True))
```

For a precision too large to factor (a 10⁶-node mesh, where Cholesky fill is
prohibitive), `method="xdiag"` is the variance-reduced estimator of Epperly,
Tropp & Webber (2024), wrapping matfree's `leave_one_out_xdiag`. It computes
the range of $\boldsymbol{\Lambda}^{-1}\boldsymbol{\Omega}$ exactly and runs Hutchinson only on the remainder,
reusing every probe for both. With $k$ probes it costs $2k$ solves through
`solver` (Jacobi-preconditioned CG for a precision matrix), and it beats
Hutchinson at equal solve counts whenever $\boldsymbol{\Lambda}^{-1}$ has a few dominant
directions, as GMRF covariances do. `method="auto"` still picks Hutchinson
above $N = 2048$, so XDiag is opt-in.

```python
sd = jnp.sqrt(
    gaussx.diag_inv(
        H,
        method="xdiag",
        num_probes=64,
        key=key,
        solver=gaussx.PreconditionedCGSolver(
            preconditioner=gaussx.JacobiPreconditioner()
        ),
    )
)
```

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [diag_inv, diag_inv_structured, diag_inv_with_info, selected_inverse]

## Matrix-RHS & batched solves

Solve $\mathbf{A}\mathbf{X} = \mathbf{B}$ for matrix right-hand sides with one factorization
(`solve_matrix`), per-column or per-row structured dispatch
(`solve_columns` / `solve_rows`), or $O(n)$ Thomas-algorithm tridiagonal
solves.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [solve_matrix, solve_columns, solve_rows, tridiagonal_solve, tridiagonal_solve_batched]

## Matrix diagonalization & shifted Kronecker-sum solves

Factor each 1D operator once with `EigenDecomposition` (non-symmetric
diagonalizable factors with a real spectrum are supported), then solve
$(\mathbf{A}_1 \oplus \mathbf{A}_2 \oplus \ldots \oplus \mathbf{A}_D - c\mathbf{I}) \mathrm{vec}(\mathbf{X}) = \mathrm{vec}(\mathbf{B})$ in tensor form for any
shift $c$ with `kronecker_sum_solve` — the matrix-diagonalization method
for separable operators such as tensor-product spectral Laplacians.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [EigenDecomposition, kronecker_sum_solve]

## Hessian operator

`hessian_operator(f, θ⋆)` is the Hessian $\nabla^2 f(\boldsymbol{\theta}^\star)$ of a scalar function as a lazy symmetric operator on the structure of $\boldsymbol{\theta}^\star$. Each matvec is the forward-over-reverse product $\mathbf{H} \mathbf{v} = \mathrm{jvp}(\nabla f, \boldsymbol{\theta}^\star, \mathbf{v})$, so no $N \times N$ matrix is formed; by default the forward pass of $\nabla f$ is linearised once and reused by every matvec. It keeps the second-order terms that `gauss_newton_operator` drops, for Newton-CG, Laplace approximations of objectives that are not least squares, and curvature diagnostics, and its `mv` is the `hvp_fn` that `hutchinson_hessian_diag` takes. Pass `tags=lx.positive_semidefinite_tag` where $f$ is known to be convex.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [hessian_operator]

## Stable distances & Lyapunov

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [stable_squared_distances, discrete_lyapunov_solve]
