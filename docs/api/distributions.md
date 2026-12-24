# Distributions & Exponential Family

Layer 2: Gaussian distributions over structured covariance operators, the sugar
operations that probabilistic code actually calls, and the exponential-family
(natural-parameter) view used by variational and EP-style inference.

## NumPyro distributions

The NumPyro distribution classes (`AbstractMultivariateNormal`, `MultivariateNormal`, `MultivariateNormalPrecision`, `MarkovGaussian`, `LGSSM`, `MaskedLGSSM` and `LGSSMFactory`) live in [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss), which builds them on the functions and operators on this page; import them with `from pyrox_gauss import MultivariateNormal`. gaussx itself imports no NumPyro.

## Gaussian Markov random fields

`GaussianMRF` is $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ with a structured precision, and `IntrinsicGMRF` the improper $\mathcal{N}(\boldsymbol{\mu}, (\tau \mathbf{R})^+)$ of RW1 / RW2 / Besag (ICAR) priors, with a structure matrix $\mathbf{R}$ and its null space $\mathbf{V}$ of $D_c$ columns. Every operation dispatches on the precision's structure ([GMRF precision builders](gmrf.md) return the right one):

- **sample**, in order: a factorisable precision (dense, `BlockTriDiag`, or a `SparseOperator` through its sparse Cholesky factor) gives $\boldsymbol{\mu} + \mathbf{L}_{\boldsymbol{\Lambda}}^{-\top} \mathbf{z}$ with $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$; a Kronecker-structured one (`Kronecker`, `KroneckerSum`, `SpectralFunction`) the symmetric root in its factor eigenvectors; anything else with `precision_factors` $\boldsymbol{\Lambda} = \sum_k \mathbf{F}_k^\top \mathbf{F}_k$ is sampled by **perturbation-optimisation**: $\mathbf{x} = \boldsymbol{\Lambda}^{-1} \sum_k \mathbf{F}_k^\top \mathbf{z}_k$ has covariance $\boldsymbol{\Lambda}^{-1} \boldsymbol{\Lambda} \boldsymbol{\Lambda}^{-1} = \boldsymbol{\Lambda}^{-1}$, one CG solve per draw and no factorisation (graph precisions come factored, $\mathbf{B}^\top \mathrm{diag}(\mathbf{w}) \mathbf{B}$ from an incidence matrix).
- **log_prob**: $\frac{1}{2} \log \det \boldsymbol{\Lambda} - \frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Lambda} (\mathbf{x} - \boldsymbol{\mu}) - \frac{D_x}{2} \log 2\pi$, with $\log \det \boldsymbol{\Lambda}$ from `log_det_precision` when known in closed form (no stochastic estimate inside an MCMC density), else `logdet_strategy`, `solver` or the structural `logdet`. The intrinsic density is $\frac{D_x - D_c}{2} \log \tau - \frac{\tau}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \mathbf{R} (\mathbf{x} - \boldsymbol{\mu})$, plus the $\tau$-free $\frac{1}{2} \log \det_+ \mathbf{R} - \frac{D_x - D_c}{2} \log 2\pi$ ([`pseudo_logdet`](primitives.md)) with `include_normalizer`.
- **marginal variances**: `diag_inv` (Takahashi on a sparse or banded factor, factor eigenvectors on a grid).
- **observations** $\mathbf{y} = \mathbf{H} \mathbf{x} + \boldsymbol{\varepsilon}$: `condition_on_observations` returns the posterior GMRF, $\boldsymbol{\Lambda} + \mathbf{H}^\top \boldsymbol{\Lambda}_\varepsilon \mathbf{H}$ (sparse on the union pattern for a sparse prior and `A`, matrix-free for a grid prior) with its mean from one solve.
- **constraints** $\mathbf{A}_c \mathbf{x} = \mathbf{e}$: `condition_on_constraints` returns a `ConstrainedGMRF`, conditioning by kriging (Rue & Held, 2005, §2.3.3): $\mathbf{x} \mapsto \mathbf{x} - \boldsymbol{\Lambda}^{-1} \mathbf{A}_c^\top (\mathbf{A}_c \boldsymbol{\Lambda}^{-1} \mathbf{A}_c^\top)^{-1} (\mathbf{A}_c \mathbf{x} - \mathbf{e})$ maps a draw to an exact draw from $\mathbf{x} \mid \mathbf{A}_c \mathbf{x} = \mathbf{e}$, with corrected marginal variances and the constrained density. Pass `null_space=` when $\boldsymbol{\Lambda}$ is singular along directions the constraint removes (the posterior of two intrinsic parts). `IntrinsicGMRF` defaults to the hard constraint `null_spaceᵀx = 0`; `constraint="soft"` puts a tight Gaussian on `null_spaceᵀx` instead, for NUTS.

An odd-length `rw2_structure(n)` has one decoupled padding node: build the
`IntrinsicGMRF` on all `n + 1` nodes with `null_space` zero on it, and drop
it from draws. All four are equinox modules and need no NumPyro: gaussx's Laplace and VB code and `argminax.solve.laplace_mode` take them as linear-algebra objects. For `numpyro.sample`, wrap one in [`pyrox_gauss.GMRFDistribution`](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss).

**BYM2.** Use `BYM2GMRF(R_star, tau, phi, null_space)` for the BYM2 pair $(\mathbf{b}, \mathbf{u}^\star)$, not an `IntrinsicGMRF` on `bym2_precision`. The joint precision $\boldsymbol{\Lambda}(\tau, \phi)$ has the null vector $(\sqrt{\phi / \tau} \mathbf{1}, \mathbf{1})$, which depends on $\boldsymbol{\theta} = (\tau, \phi)$. So the bracket `IntrinsicGMRF` drops by default is not constant (it holds $\frac{n}{2} \log \frac{\tau}{1 - \phi}$), and projecting draws along `null_space` does not remove the singular direction. `BYM2GMRF` uses the exact density on $\{\mathbf{V}^\top \mathbf{u}^\star = \mathbf{0}\}$, $-\frac{1}{2} \mathbf{r}^\top \boldsymbol{\Lambda} \mathbf{r} + \frac{n}{2} \log \frac{\tau}{1 - \phi}$ with $\mathbf{r} = (\mathbf{b}, \mathbf{u}^\star) - \boldsymbol{\mu}$ (plus the constant $\frac{1}{2} \log \det_+ \mathbf{R}^\star - \frac{2n - D_c}{2} \log 2\pi$ with `include_normalizer`), and draws $\mathbf{u}^\star$ from the ICAR on $\mathbf{R}^\star$, then $\mathbf{b}$ from its definition. It is an `IntrinsicGMRF`, so `argminax.solve.laplace_mode` takes it as a prior, and its log-marginal is then correct in $(\tau, \phi)$:

```python
scale = gx.generalized_variance_scale(R, V)  # R: the Besag structure, n areas
R_star = scale * R
# θ-free, so once: log det₊(s R) = log det₊ R + (n − D_c) log s, with D_c = 1 here
log_pdet = gx.pseudo_logdet(R, structure="laplacian") + (n - 1) * jnp.log(scale)


def log_marginal(tau, phi):
    prior = gx.BYM2GMRF(R_star, tau, phi, V, include_normalizer=True, log_pdet=log_pdet)
    return amx.solve.laplace_mode(
        prior, gx.PoissonLikelihood(counts), projector=A
    ).log_marginal
```

```python
import einx
import jax
import jax.numpy as jnp
import numpy as np

import gaussx as gx

# Gap-fill a cloudy sea-surface-temperature snapshot on an H × W grid
H, W = 30, 40
kappa, tau, alpha = gx.matern_spde_params(range=8.0, sigma=1.0, nu=1.0, d=2)
prior = gx.GaussianMRF(
    jnp.zeros(H * W), gx.spde_precision_grid((H, W), kappa, tau, alpha=alpha)
)
clear_idx = np.flatnonzero(np.random.default_rng(0).random(H * W) > 0.6)
n_clear = clear_idx.size
sst = jnp.sin(jnp.arange(H * W) / 50.0)  # stand-in for the measured field
A = gx.SparseOperator.from_coo(
    np.arange(n_clear), clear_idx, jnp.ones(n_clear), (n_clear, H * W)
)
post = prior.condition_on_observations(A, noise_precision=1 / 0.2**2, y=sst[clear_idx])
filled = einx.id("(h w) -> h w", post.loc, h=H)
sd = einx.id("(h w) -> h w", jnp.sqrt(post.marginal_variances()), h=H)
draws = post.sample(jax.random.PRNGKey(0), (20,))  # 20 plausible gap-filled fields

# An ICAR field with a hard sum-to-zero constraint per island group: the
# mainland path 0 - 1 - 2 - 3 and the island pair 4 - 5
senders, receivers = np.array([1, 2, 3, 5]), np.array([0, 1, 2, 4])
degree = np.bincount(np.r_[senders, receivers], minlength=6).astype(float)
R = gx.SparseOperator.from_coo(
    np.r_[np.arange(6), senders],
    np.r_[np.arange(6), receivers],
    jnp.asarray(np.r_[degree, -np.ones(4)]),
    (6, 6),
    symmetric=True,
)
null_space = jnp.zeros((6, 2)).at[:4, 0].set(0.5).at[4:, 1].set(2**-0.5)
icar = gx.IntrinsicGMRF(jnp.zeros(6), 2.0, R, null_space)  # kernellib: graph_null_space
u = icar.sample(jax.random.PRNGKey(1))  # null_spaceᵀ u == 0 to machine precision
lp = icar.log_prob(u)  # ((D_x − D_c) / 2) log τ − (τ / 2) uᵀ R u, with D_x − D_c = 4
```

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [GaussianMRF, IntrinsicGMRF, ConstrainedGMRF, BYM2GMRF]

## Gaussian prior

`GaussianPrior` holds a mean $\boldsymbol{\mu}$ and a square scale operator $\mathbf{L}$ with $\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^\top$, and maps between a value and its whitened control, $\mathbf{z} = \boldsymbol{\mu} + \mathbf{L} \boldsymbol{\omega}$ and $\boldsymbol{\omega} = \mathbf{L}^{-1} (\mathbf{z} - \boldsymbol{\mu})$. Both maps and `sample` go through the structure of $\mathbf{L}$ (diagonal, triangular, Kronecker, low-rank update), and `log_prob` reuses the whitening solve and `gaussx.logdet` of $\mathbf{L}$ (a dense log-determinant, $O(N^3)$, where the structure gives no cheaper one), so the control-variable transform of a variational problem never forms $\boldsymbol{\Sigma}$. `loc` defaults to zeros. It is an `equinox` module and needs no NumPyro.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [GaussianPrior]

## Gaussian sugar ops

$$
\log \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = -\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}) - \frac{1}{2} \log \det \boldsymbol{\Sigma} - \frac{D_x}{2} \log 2\pi
$$

evaluated through structured `solve` + `logdet`, plus entropy, quadratic
forms, KL divergences, conditioning, and the numerically stable Joseph-form
covariance update.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [gaussian_log_prob, gaussian_entropy, quadratic_form, kl_standard_normal, gaussian_kl, GaussianState, conditional, condition_linear, linear_gaussian_update, LinearGaussianPosterior, information_diagnostics, InformationDiagnostics, cramer_rao_bound, CramerRaoBound, joseph_update, add_jitter, project]

## BayesCG

`bayes_cg` solves $\mathbf{A} \mathbf{x} = \mathbf{b}$ like CG and returns a Gaussian posterior $\mathcal{N}(\mathbf{x}_m, \boldsymbol{\Sigma}_m)$ over the solution, whose covariance says how far the truncated solve $\mathbf{x}_m$ may be from $\mathbf{A}^{-1} \mathbf{b}$. It conditions a prior $\mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_0)$ on $\mathbf{S}_m^\top \mathbf{A} \mathbf{x} = \mathbf{S}_m^\top \mathbf{b}$, which is `condition_linear` built one search direction per step. Under the default Krylov prior the mean is the CG iterate and $\boldsymbol{\Sigma}_m$ is the outer product of the next `delay` CG increments, so it costs `delay` extra products with $\mathbf{A}$; with `prior="given"` the caller passes $\boldsymbol{\Sigma}_0$. `BayesCGSolver.as_lineax()` is the same solver for code that takes a lineax solver, with $\boldsymbol{\Sigma}_m$ in the solution's `stats["covariance"]`.

Neither prior is calibrated in the strict sense. Over 1,000 random $20 \times 20$ systems after 5 steps, the statistic $\mathbf{e}^\top \boldsymbol{\Sigma}_m^{+} \mathbf{e}$ of the error $\mathbf{e}$ averages 1.66 times its $\chi^2$ mean under the Krylov prior (too narrow) and 0.50 times under $\boldsymbol{\Sigma}_0 = \mathbf{I}$ with the truth drawn from it (too wide), in line with Reid et al. (2022, arXiv:2208.03885) and Cockayne et al. (2019, doi:10.1214/19-BA1145).

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [BayesCGSolver, bayes_cg]

## Structured sampling

`sample_mvn` draws $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L} \mathbf{z}$ with $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\mathbf{L} \mathbf{L}^\top = \boldsymbol{\Sigma}$, picking the factor $\mathbf{L}$ from the structure of the covariance operator: element-wise for a diagonal, per factor for a Kronecker product, per block for a block-diagonal, FFT circulant embedding for a Toeplitz, and $\mathbf{L}_{\mathbf{A}_0} \mathbf{z}_1 + \mathbf{U} \mathbf{D}^{1/2} \mathbf{z}_2$ for a low-rank update $\mathbf{A}_0 + \mathbf{U} \mathbf{D} \mathbf{U}^\top$, so a $10^4 \times 10^4$ Kronecker covariance is never factorised densely. Every branch is exact. A `SumOfKroneckers` therefore takes the dense symmetric square root: its matrix-free sampler, `sum_of_kroneckers_sample`, is a truncated Lanczos approximation and stays an explicit opt-in. The one-off helpers `toeplitz_sample` and `kronecker_sum_sample` also remain available for callers that want them directly.

`sample_joint_conditional` draws a partitioned Gaussian $(\mathbf{x}_A, \mathbf{x}_B)$ jointly without forming its $(N + M)^2$ covariance: the observed block $B$ through `sample_mvn`, so it keeps its structure, and the other, $A$, through the gain $\boldsymbol{\Sigma}_{AB} \boldsymbol{\Sigma}_{BB}^{-1}$ plus a square root of the Schur complement. Given an observed value it also returns conditional draws that share the same noise, which makes them exactly the [`matheron_update`](gp.md) of the joint draws.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [sample_mvn, sample_joint_conditional]

## Exponential family

The Gaussian in natural form: the natural parameters $(\boldsymbol{\Lambda} \boldsymbol{\mu}, -\frac{1}{2} \boldsymbol{\Lambda})$, held in the fields `eta1` and `eta2`. Conversions between mean/covariance, natural, and expectation
parameterizations — multivariate (operator-aware) and univariate (per-site
diagonal) — plus the log-partition, Fisher information, and sufficient
statistics that natural-gradient and EP updates are built from.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - GaussianExpFam
        - to_mean_cov
        - mean_cov_to_natural
        - natural_to_mean_cov
        - mean_chol_to_natural
        - natural_to_mean_chol
        - mean_chol_to_expectation
        - expectation_to_mean_chol
        - expectation_to_natural
        - natural_to_expectation
        - log_partition
        - fisher_info
        - sufficient_stats
        - kl_divergence
