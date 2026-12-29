# Primitives

Layer 0: pure functions over `lineax.AbstractLinearOperator` with **structural
dispatch** — each primitive inspects the operator (diagonal, Kronecker,
block-diagonal, low-rank, block-tridiagonal, …) and routes to the cheapest exact
algorithm, falling back to a dense computation only when no structured path
exists. Where a structured operator has to be materialized anyway — `cholesky`
of a `SumOfKroneckers` — a [`DenseFallbackWarning`](#gaussx.DenseFallbackWarning)
names the matrix-free alternative.

## Solve, logdet & Cholesky

The workhorses behind Gaussian densities: $\mathbf{A}^{-1}\mathbf{b}$, $\log \det \mathbf{A}$, and $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$.
`cholesky` returns a *lazy* lower-triangular operator that preserves structure
(the Cholesky of a `Kronecker` is a `Kronecker` of Cholesky factors);
`cholesky_logdet` turns an existing factor into $\log \det \mathbf{A} = 2 \sum_i \log L_{ii}$
for free.

`solve(A, b, solver=...)` takes either a *lineax* solver, such as
`lineax.CG(...)`, which replaces the dense fallback and is threaded into the
structural rules (per Kronecker factor, per block), or a *gaussx* strategy, such
as `CGSolver()`, which then owns the whole solve. See
[Solvers](solvers.md).

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [solve, logdet, cholesky, cholesky_logdet]

## Pseudo-determinant

`pseudo_logdet` is $\log \det_+ \mathbf{A} = \sum_{i: \gamma_i > 0} \log \gamma_i$ for a
symmetric PSD $\mathbf{A}$: half of it is the normalising constant of an intrinsic GMRF
(Besag / ICAR, RW1, RW2), whose structure matrix is singular. Each structure
takes its cheapest exact path:

| Operator | Path |
|---|---|
| `structure="laplacian"` on a `SparseOperator` or a `1 × 1`-block `BlockTriDiag` (Besag, RW1) | Matrix-tree theorem: $\log \det_+ \mathbf{L} = \sum_c (\log N_c + \log \det \mathbf{L}_{c,\text{minor}})$ over connected components, one sparse (or banded) Cholesky in all, sparsity kept |
| `null_space=B` (any basis $\mathbf{B}$ of $\ker \mathbf{A}$) | $\log \det(\mathbf{A} + \mathbf{B}\mathbf{B}^\top) - \log \det(\mathbf{B}^\top \mathbf{B})$; the sum is matvec-only, so `strategy=SLQLogdet()` estimates it matrix-free |
| `KroneckerSum` (a grid Laplacian) | Factor eigenvalues, all pairwise sums $\gamma^H_i + \gamma^W_j$; no factorisation |
| anything else | dense `eigvalsh` |

The eigenvalue paths drop $\gamma_i \le$ `rcond` $\cdot \max_i \gamma_i$. The matrix-tree theorem says every principal minor of a connected weighted Laplacian equals the weighted spanning-tree count, and $\det_+ \mathbf{L}$ is $N$ times that count. $\log \det_+ \mathbf{R}$ does not depend on the precision scale $\tau$ ($\log \det_+(\tau \mathbf{R}) = \mathrm{rank}(\mathbf{R}) \log \tau + \log \det_+ \mathbf{R}$), so compute it once and cache it.

```python
import jax.numpy as jnp
import lineax as lx
import gaussx

# ICAR normalising constant for model comparison: computed once, cached
R = gaussx.besag_structure(laplacian)  # a SparseOperator graph Laplacian
half_log_pdet = 0.5 * gaussx.pseudo_logdet(R, structure="laplacian")

# On a grid: no factorisation, sum the logs of the non-zero γ^H_i + γ^W_j
L_H = lx.MatrixLinearOperator(gaussx.rw1_structure(512).as_matrix(), lx.symmetric_tag)
L_W = lx.MatrixLinearOperator(gaussx.rw1_structure(512).as_matrix(), lx.symmetric_tag)
half_log_pdet_grid = 0.5 * gaussx.pseudo_logdet(gaussx.KroneckerSum(L_H, L_W))
```

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [pseudo_logdet]

## Trace & diagonal

Exact where structure allows; stochastic (Hutchinson / Hutch++ / XTrace
probing) for matrix-free operators. `trace_and_diag` shares one probe pass
between both estimates.

`trace_with_info` and `diag_with_info` (and `diag_inv_with_info` for the diagonal of the inverse) return the same value with an `EstimateInfo`: the standard error of a stochastic estimate, $\widehat{\mathrm{se}}_i = \sqrt{\sum_p (t_i^{(p)} - \hat{d}_i)^2 / (P (P - 1))}$ over the probe terms $t^{(p)}$, how many probes it took, and whether a tolerance was met; an exact value has standard error 0. With `rtol`, Hutchinson probes are drawn in blocks until $\max_i \widehat{\mathrm{se}}_i \le \mathrm{rtol} \cdot \max_i |\hat{d}_i|$.

Hutch++ (`algorithm="hutchpp"`, Meyer et al., 2021) and XTrace
(`algorithm="xtrace"`, Epperly et al., 2024) deflate a randomized low-rank
part, $\mathrm{tr}(\mathbf{A}) = \mathrm{tr}(\mathbf{Q}^\top \mathbf{A} \mathbf{Q}) + \mathrm{tr}((\mathbf{I} - \mathbf{Q}\mathbf{Q}^\top) \mathbf{A} (\mathbf{I} - \mathbf{Q}\mathbf{Q}^\top))$, and probe only the remainder. On a decaying spectrum they reach relative error $\varepsilon$ in $O(1/\varepsilon)$ matvecs, against Hutchinson's $O(1/\varepsilon^2)$. Examples are traces of kernel matrices, of $\mathbf{A}^{-1}\mathbf{B}$ in GP hyperparameter gradients, or of Hessians.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [trace, diag, trace_and_diag, trace_with_info, diag_with_info, EstimateInfo]

## Inverse, square root & spectral decompositions

`inv` and `sqrt` return lazy operators that route their matvecs through
structured solves / Lanczos; `eig`, `eigvals`, and `svd` take an optional `rank`
for partial (Krylov) decompositions.

The Lanczos path of `eig` and `eigvals` returns the K largest or, with `which="smallest"`, the K smallest eigenpairs of a symmetric operator from a Krylov depth of K plus `oversample`. A breakdown, where the Krylov space becomes invariant, restarts from a fresh orthogonal vector, so a depth of N is exact. `deflate` excludes known eigenvectors (the constant vector of a connected graph Laplacian), `rtol` makes a run whose residuals $\Vert \mathbf{A} \mathbf{u}_j - \theta_j \mathbf{u}_j \Vert_2$ exceed $\mathrm{rtol} \cdot \Vert \mathbf{A} \Vert_2$ raise, and `max_oversample` doubles the extra depth until they pass. `eig_with_info` returns the same pairs with an `EigInfo` (the depth used, the residuals, whether they passed) and never raises. An operator without structure must be tagged symmetric or semidefinite to use `rank`; anything else raises.

`svd` with `rank` works the same way on any operator: `oversample`, `max_oversample` and `rtol` set the depth and the check, and `svd_with_info` returns the triplets with an `SVDInfo`.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [inv, sqrt, eig, eig_with_info, EigInfo, eigvals, svd, svd_with_info, SVDInfo, frobenius_norm, submatrix]

`matrix_function(fn, A)` is $f(\mathbf{A}) = \mathbf{Q}\,\mathrm{diag}(f(\boldsymbol{\gamma}))\,\mathbf{Q}^\top$ for a symmetric $\mathbf{A}$, applied lazily: a diagonal $\mathbf{A}$ stays diagonal, a `BlockDiag` goes block by block, an operator with a factored eigenbasis (`KroneckerSum`, a symmetric `Kronecker`, `DiagonalizedOperator`) becomes a `SpectralFunction`, and anything else symmetric becomes a `KrylovFunction`, which applies $f(\mathbf{A})\mathbf{v} \approx \lVert\mathbf{v}\rVert_2 \mathbf{V}_m f(\mathbf{T}_m) \mathbf{e}_1$ with $m$ Lanczos steps. The heat kernel $\exp(-t\mathbf{L})$ and the Matérn kernel $(2\nu/\ell^2\,\mathbf{I} + \mathbf{L})^{-\nu}$ of a graph Laplacian are two such functions.

A nonsymmetric $\mathbf{A}$ needs $f$ on small dense matrices, `dense_fn`, and goes through Arnoldi. `expm_multiply(G, c, t=t)` is $\exp(t\mathbf{G})\,\mathbf{c}$ for any real $\mathbf{G}$, and `matrix_function_with_info` returns $f(\mathbf{A})\mathbf{b}$ with an estimate of its error.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [matrix_function, matrix_function_with_info, MatrixFunctionInfo, expm_multiply]

## Generalised eigenproblems

`eigh_generalized` solves $\mathbf{A} \mathbf{v} = \gamma \mathbf{B} \mathbf{v}$ for symmetric $\mathbf{A}$ and PSD $\mathbf{B}$, returning $\mathbf{B}$-orthonormal eigenvectors (the minimisers of $\mathrm{tr}(\mathbf{Y}^\top \mathbf{A} \mathbf{Y})$ s.t. $\mathbf{Y}^\top \mathbf{B} \mathbf{Y} = \mathbf{I}$ behind Laplacian eigenmaps, LPP and manifold alignment). It dispatches on $\mathbf{B}$: a positive diagonal stays matrix-free (Lanczos with `rank=`), a tagged positive-definite $\mathbf{B}$ is Cholesky-whitened, and a singular $\mathbf{B}$ has its null space eliminated by a Schur complement.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [eigh_generalized]

## Matrix-free square-root products

$\mathbf{A}^{\pm 1/2}\mathbf{b}$ for an operator too large to factorise, via the
Hale–Higham–Trefethen contour-integral quadrature: a weighted sum of ~15
shifted solves $(\mathbf{A} + \sigma_j \mathbf{I})^{-1}\mathbf{b}$, each routed back through `solve`.
Accuracy depends on the condition number only logarithmically, and
`estimate_spectral_bounds` supplies the contour parameters when they are not
known ahead of time.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [sqrt_matmul, sqrt_inv_matmul, estimate_spectral_bounds]

## Joint inverse-quadratic and log-determinant

`inv_quad_logdet` returns $\mathrm{tr}(\mathbf{B}^\top \mathbf{A}^{-1} \mathbf{B})$ and $\log \det \mathbf{A}$ from a
single modified-batched-CG pass — the two halves of a Gaussian log-density at
roughly the matvec budget of one. Supplying `logdet_preconditioner=` $\mathbf{P} \approx \mathbf{A}$
switches on the Artemev et al. variance reduction, estimating only the
near-identity residual $\mathrm{tr}(\log(\mathbf{P}^{-1}\mathbf{A}))$ stochastically. $\mathbf{P}$ approximates $\mathbf{A}$
itself, unlike the `preconditioner=` ($\mathbf{M}^{-1} \approx \mathbf{A}^{-1}$) of the CG
solvers.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [inv_quad_logdet]

## Root decompositions

Tall-factor approximations $\mathbf{R}\mathbf{R}^\top \approx \mathbf{A}$ (and $\mathbf{R}^- (\mathbf{R}^-)^\top \approx \mathbf{A}^{-1}$) via Cholesky, pivoted Cholesky, Lanczos, or truncated SVD — the
building block for low-rank posterior sampling and BBMM-style solvers.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [root_decomposition, root_inv_decomposition, RootDecomposition]

## Quantiles

`mixture_quantile_gaussian_approx` gives the quantiles of the Gaussian matched to the mean and variance of an ensemble of Gaussians, $\mu_\text{mix} + \sigma_\text{mix} \Phi^{-1}(\tau)$ (Lakshminarayanan et al., 2017). It uses no root finder. The exact quantile of a mixture, the root of $F_\text{mix}(y) - \tau$ on a bracket, is `gauss_flows_maps.monotone.monotone_inverse`, with its `Chandrupatla` solver; gaussx held a copy of both until 0.10.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [mixture_quantile_gaussian_approx]

## Support types

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [DenseFallbackWarning, GaussxDeprecationWarning]
