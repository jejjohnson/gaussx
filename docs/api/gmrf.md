# GMRF Precision Builders

The components of a latent Gaussian model, as precision operators. Each is a quadratic form $\frac{\tau}{2} \Vert \mathbf{D} \mathbf{x} \Vert_2^2$ for a sparse difference operator $\mathbf{D}$, so the precision $\boldsymbol{\Lambda} = \tau \mathbf{D}^\top \mathbf{D}$ is sparse, and each builder returns the structured operator that sends `solve`, `logdet`, `diag_inv` and sampling to their cheapest exact path:

| Builder | Returns | Exact path |
|---|---|---|
| `iid_precision` | `lineax.DiagonalLinearOperator` | elementwise |
| `rw1_structure`, `rw2_structure`, `ar1_precision` | `BlockTriDiag` (`SparseOperator` when cyclic) | block Cholesky and the block selected inverse, $O(N d^3)$ |
| `besag_structure`, `bym2_precision` | `SparseOperator` | sparse Cholesky (dense below `AutoSolver`'s threshold until it lands) |
| `spde_precision` | `SparseOperator` | sparse Cholesky, as above |
| `spde_precision_grid` | `SpectralFunction` of a `KroneckerSum` | factor eigenvectors, $O(\sum_m n_m^3)$ once and $O(N\sum_m n_m)$ per call |
| `vecchia_precision` | `SparseOperator` | sparse Cholesky; its log-determinant is $-\sum_i \log d_i$ from `vecchia_factors` |
| `vif_precision`, `vif_covariance` | `LowRankUpdate` | Woodbury on a sparse base; `vif_factors` gives the solve and the log-determinant with no matrix |

gaussx never builds graphs or meshes: a graph's structure matrix and null
space arrive as an operator and an array (kernellib's
`Graph.laplacian_operator()` and `graph_null_space`), and meshes come from
fmesher, pygmsh or meshio.

**The maths.**

- **RW1 / RW2.** With regular spacing, the increments $x_{t+1} - x_t$ (second differences $x_{t+1} - 2 x_t + x_{t-1}$) are $\mathcal{N}(0, 1/\tau)$, so $\boldsymbol{\Lambda} = \tau \mathbf{R}$; the structure matrix $\mathbf{R}$ has null space $\mathrm{span}\{\mathbf{1}\}$ ($\mathrm{span}\{\mathbf{1}, \mathbf{t}\}$). RW2 is stored with $2 \times 2$ blocks, so an odd $n$ gets one decoupled unit-precision padding node; strip it from results. Their normalising constant $\frac{1}{2} \log \det_+ \mathbf{R}$ (and Besag's) is [`pseudo_logdet`](primitives.md#pseudo-determinant); the padding node's eigenvalue 1 adds nothing to it.
- **AR(1).** $\boldsymbol{\Lambda} = \frac{\tau}{1 - \rho^2} \mathrm{tridiag}(-\rho, 1 + \rho^2, -\rho)$ with 1 in the corners: every marginal variance is $1/\tau$.
- **BYM2** (Riebler et al., 2016). The pair $(\mathbf{b}, \mathbf{u}^\star)$ with $\mathbf{b} = (\sqrt{1 - \phi} \mathbf{v} + \sqrt{\phi} \mathbf{u}^\star) / \sqrt{\tau}$ has a sparse joint precision whose pattern does not depend on $(\tau, \phi)$. $\mathbf{u}^\star$ is scaled by `generalized_variance_scale`, the geometric mean of the constrained marginal variances (Sørbye & Rue, 2014); it matches R-INLA's `inla.scale.model` (golden fixture, `scripts/golden/inla/`).
- **SPDE** (Lindgren, Rue & Lindström, 2011). In $D_s$ spatial dimensions, $(\kappa^2 - \nabla^2)^{\alpha/2} (\tau x) = \mathcal{W}$ has Matérn covariance with $\nu = \alpha - D_s/2$. With P1 elements, $\mathbf{K} = \kappa^2 \tilde{\mathbf{C}} + \mathbf{G}$ and $\boldsymbol{\Lambda}_\alpha = \tau^2 \mathbf{K} (\tilde{\mathbf{C}}^{-1} \mathbf{K})^{\alpha - 1}$; on a grid with spacing $h$, $\boldsymbol{\Lambda}_\alpha = \tau^2 h^{D_s} (\kappa^2 \mathbf{I} + h^{-2} (\mathbf{L}_1 \oplus \ldots \oplus \mathbf{L}_{D_s}))^\alpha$. `matern_spde_params` converts (range, $\sigma$, $\nu$) into $(\kappa, \tau, \alpha)$.
- **Vecchia** (Vecchia, 1988). Any covariance function on scattered points, $\boldsymbol{\Sigma} = \mathbf{K}_{XX} + \mathrm{diag}(\boldsymbol{\tau}^2)$, not only a Matérn field. Each point is regressed on at most $k$ earlier ones, $\mathbf{a}_i = \boldsymbol{\Sigma}_{cc}^{-1} \boldsymbol{\Sigma}_{ci}$ with leftover variance $d_i = \Sigma_{ii} - \boldsymbol{\Sigma}_{ic} \mathbf{a}_i$, which gives $\boldsymbol{\Lambda} = (\mathbf{I} - \mathbf{A})^\top \mathbf{D}^{-1} (\mathbf{I} - \mathbf{A})$ in $O(N k^3)$. The order (`maximin_ordering`) and the conditioning sets (`vecchia_neighbors`, by `correlation_distance`) decide how good it is. A log-density or a draw needs no matrix: `vecchia_whiten` and `vecchia_unwhiten` apply $\mathbf{D}^{-1/2} (\mathbf{I} - \mathbf{A})$ and its inverse in $O(N k)$.
- **Vecchia with inducing points** (VIF; Gyger, Furrer & Sigrist, 2026). $M$ inducing inputs $\mathbf{Z}$ carry the large scale, $\mathbf{U} = \mathbf{K}_{XZ} \mathbf{L}_Z^{-\top}$ with $\mathbf{K}_{ZZ} = \mathbf{L}_Z \mathbf{L}_Z^\top$, and Vecchia takes the remainder $\mathbf{R} = \boldsymbol{\Sigma} - \mathbf{U} \mathbf{U}^\top$, which is short: $\tilde{\boldsymbol{\Sigma}} = \mathbf{U} \mathbf{U}^\top + \tilde{\mathbf{R}}$. With $\mathbf{C} = \mathbf{I} + \mathbf{U}^\top \tilde{\mathbf{R}}^{-1} \mathbf{U}$ the log-determinant $\sum_i \log d_i + \log \det \mathbf{C}$ is exact, and everything costs $O(N (M^2 + k^2 M + k^3))$. No neighbours gives FITC, no inducing inputs gives Vecchia, and all neighbours give $\boldsymbol{\Sigma}$ for any $\mathbf{Z}$. `vif_neighbors` picks the conditioning sets in the remainder, and [`vif_predict`](gp.md) predicts.

**Boundary effects and domain extension.** The SPDE on a bounded domain,
mesh or grid, has natural (Neumann) boundary conditions. They inflate the
marginal variance within about one practical range of the boundary: up to
about $2\sigma^2$ on an edge and $4\sigma^2$ in a corner of a raster. Extend
the domain by at least one range beyond the region of interest and discard
the extension: a larger raster, or a mesh with an outer ring of coarser
triangles. Periodic axes of a grid (`periodic=(False, True)` for longitude on
a global raster) and closed surfaces such as a sphere have no boundary. On
the matching right-triangle mesh, `spde_precision_grid` equals
`spde_precision` exactly at nodes at least $\alpha$ cells from the boundary;
nearer the boundary the mesh's lumped mass and half-weight boundary edges
differ, which is the same boundary effect.

**Example.**

```python
import jax.numpy as jnp
import lineax as lx
import numpy as np

import gaussx as gx

# Temporal: a daily RW2 trend and an AR(1) nuisance
R_trend = gx.rw2_structure(364)  # null space {1, t}
Q_ar = gx.ar1_precision(365, rho=0.8, tau=10.0)
sd_ar = jnp.sqrt(gx.diag_inv(Q_ar))  # block selected inverse, O(N)

# Areal: BYM2 on a graph (here the path 0 - 1 - 2 - 3; a county graph from
# kernellib in practice)
senders, receivers = np.array([1, 2, 3]), np.array([0, 1, 2])
degree = np.bincount(np.r_[senders, receivers], minlength=4).astype(float)
R = gx.besag_structure(
    gx.SparseOperator.from_coo(
        np.r_[np.arange(4), senders],
        np.r_[np.arange(4), receivers],
        jnp.asarray(np.r_[degree, -np.ones(3)]),
        (4, 4),
        symmetric=True,
    )
)
s = gx.generalized_variance_scale(R, jnp.ones(4))
Q_bym2 = gx.bym2_precision(s * R, tau=1.5, phi=0.7)  # sparse (b, u*) stack

# Continuous space: Matérn ν = 1 on a mesh, range 0.5, sd 2. The lumped mass C
# and the stiffness G of the mesh's P1 elements are arguments, written out here
# for two triangles on the unit square; kernellib.mesh_fem_matrices assembles
# them for any mesh, and kernellib.mesh_fem_projector maps vertices to stations.
C = lx.DiagonalLinearOperator(jnp.array([2.0, 1.0, 2.0, 1.0]) / 6.0)
G = gx.SparseOperator.from_coo(
    np.array([0, 1, 2, 3, 0, 1, 2, 0]),
    np.array([0, 1, 2, 3, 1, 2, 3, 3]),
    jnp.array([1.0, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5, -0.5]),
    (4, 4),
    symmetric=True,
)
kappa, tau, alpha = gx.matern_spde_params(range=0.5, sigma=2.0, nu=1.0, d=2)
Q_spde = gx.spde_precision(C, G, kappa, tau, alpha)

# ...or on a global raster, with no mesh at all
Q_grid = gx.spde_precision_grid(
    (90, 180),
    kappa=0.3,
    tau=1.0,
    alpha=2,
    periodic=(False, True),  # wrap longitude
)
sd_grid = jnp.sqrt(gx.diag_inv(Q_grid))  # exact, two small matrix products per axis


# Scattered points, any kernel: 10 neighbours each, noise variance 0.1
def kernel(left, right):
    gaps = left[:, None, :] - right[None, :, :]
    return jnp.exp(-jnp.sqrt(jnp.sum(gaps**2, axis=-1) + 1e-12))


X = jnp.asarray(np.random.default_rng(0).uniform(size=(200, 2)))
X = X[gx.maximin_ordering(X)]
c = gx.vecchia_neighbors(kernel, X, num_neighbors=10, nugget=0.1)
weights, variances = gx.vecchia_factors(kernel, X, c, nugget=0.1)
z = gx.vecchia_whiten(weights, variances, c, jnp.sin(5 * X[:, 0]))
log_prob = -0.5 * (z @ z + jnp.sum(jnp.log(2 * jnp.pi * variances)))
Q_vecchia = gx.vecchia_precision(kernel, X, c, nugget=0.1)

# ...and with 9 inducing inputs for the large scale
Z = jnp.stack(jnp.meshgrid(*[jnp.array([0.2, 0.5, 0.8])] * 2), -1).reshape(-1, 2)
c = gx.vif_neighbors(kernel, X, Z, num_neighbors=10, nugget=0.1)
factors = gx.vif_factors(kernel, X, Z, c, nugget=0.1)
y = jnp.sin(5 * X[:, 0])
log_prob = -0.5 * (y @ factors.solve(y) + factors.logdet() + 200 * jnp.log(2 * jnp.pi))
```

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - iid_precision
        - rw1_structure
        - rw2_structure
        - ar1_precision
        - besag_structure
        - generalized_variance_scale
        - bym2_precision
        - spde_precision
        - spde_precision_grid
        - matern_spde_params
        - maximin_ordering
        - correlation_distance
        - vecchia_neighbors
        - vecchia_factors
        - vecchia_precision
        - vecchia_whiten
        - vecchia_unwhiten
        - vif_neighbors
        - vif_factors
        - VIFFactors
        - vif_precision
        - vif_covariance
