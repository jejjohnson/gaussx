<div align="center">

<img alt="gaussx-infer" src="../../docs/assets/icon-infer.svg" width="96">

# gaussx-infer

**Gaussian inference for JAX: densities and GMRFs, the exponential family, Gaussian-process and state-space recipes, quadrature and likelihoods, and ensemble, Laplace and natural-gradient updates, on gaussx-linalg, lineax, equinox, matfree and optimistix.**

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
🔔 [Distributions API](https://jejjohnson.github.io/gaussx/reference/distributions/) ·
📈 [GP API](https://jejjohnson.github.io/gaussx/reference/gp/) ·
⏱️ [State-space API](https://jejjohnson.github.io/gaussx/reference/ssm/) ·
🧭 [Inference API](https://jejjohnson.github.io/gaussx/reference/inference/)

</div>

---

Gaussian-process regression, a Kalman filter, an ensemble Kalman analysis and a Gauss–Newton step of variational data assimilation look like four fields of their own, and each usually comes with its own linear algebra. They are one computation: a Gaussian prior, a linear (or linearised) observation with Gaussian noise, and the posterior

```math
p(\mathbf{x} \mid \mathbf{y}) = \mathcal{N}(\mathbf{x};\ \boldsymbol{\mu} + \mathbf{G} (\mathbf{y} - \mathbf{H} \boldsymbol{\mu}),\ (\mathbf{I} - \mathbf{G} \mathbf{H}) \boldsymbol{\Sigma})
```

where $`\mathbf{x} \in \mathbb{R}^{N}`$ is the state with prior $`\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})`$, $`\mathbf{y} \in \mathbb{R}^{M}`$ the observation, $`\mathbf{H} \in \mathbb{R}^{M \times N}`$ the observation operator, $`\boldsymbol{\Sigma}_\varepsilon \in \mathbb{R}^{M \times M}`$ the noise covariance, and $`\mathbf{G} = \boldsymbol{\Sigma} \mathbf{H}^\top (\mathbf{H} \boldsymbol{\Sigma} \mathbf{H}^\top + \boldsymbol{\Sigma}_\varepsilon)^{-1} \in \mathbb{R}^{N \times M}`$ the gain. A GP posterior is this update with $`\mathbf{H}`$ selecting the observed points; a Kalman filter applies it once per time step; an ensemble method estimates $`\boldsymbol{\Sigma}`$ from particles; quadrature and statistical linear regression extend it to a nonlinear observation. gaussx-infer writes each of them on [gaussx-linalg](../gaussx-linalg/README.md)'s operators, so the solve inside $`\mathbf{G}`$ and the log-determinant of the evidence take whatever route the structure of $`\boldsymbol{\Sigma}`$ allows.

```python
# Shapes: N state entries; M observations
# (mu, Sigma, H, R and y as lineax operators and arrays; R holds Σ_ε)

# today (gaussx-infer)
# p(x ∣ y) for y = H x + ε, ε ~ 𝒩(0, Σ_ε), without forming Σ
# (N,), (N, N), (M, N), (M, M), (M,) → posterior
post = gi.linear_gaussian_update(mu, Sigma, H, R, y)
# today (gaussx-infer)
# log 𝒩(y; H μ, H Σ Hᵀ + Σ_ε), the evidence
# (M,), (M, M), (M,) → ()
log_p = gi.gaussian_log_prob(H.mv(mu), H @ Sigma @ H.T + R, y)
```

Every covariance and precision is a [lineax](https://github.com/patrick-kidger/lineax) operator from [gaussx-linalg](../gaussx-linalg/README.md), and every recipe takes its `solver=` strategy, so a GP on a grid and a GP solved by conjugate gradients share one code path. States, caches and results are [equinox](https://github.com/patrick-kidger/equinox) modules. LOVE caches and the stochastic predictive variances run on [matfree](https://github.com/pnkraemer/matfree)'s Lanczos and trace estimators, and the steady-state Riccati equation is an [optimistix](https://github.com/patrick-kidger/optimistix) fixed point. gaussx-infer imports no NumPyro: the distribution classes built on it live in [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss).

gaussx-infer is one package of the gaussx workspace; the [workspace README](../../README.md) introduces the others.

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_infer_overview/gaussx_infer_overview.png" alt="gaussx-infer's overview: a prior and observations go into the linear-Gaussian update, which gaussx-infer computes in six areas (Gaussians, GPs, state-space models, quadrature, approximate inference, ensembles), and a posterior, an evidence and predictions come out" width="100%"></p>

## 🌟 Highlights

- 🔔 **Gaussians without dense matrices**: `gaussian_log_prob`, `gaussian_entropy`, `gaussian_kl`, `conditional` and `sample_mvn` take any structured covariance, `condition_linear` conditions on $`\mathbf{H} \mathbf{x} = \mathbf{y}`$ by applying $`\boldsymbol{\Sigma}`$ only $`M`$ times and returns the posterior covariance as a low-rank update, and `GaussianMRF`, `IntrinsicGMRF`, `ConstrainedGMRF` and `BYM2GMRF` hold a structured precision instead.
- 🎲 **Solves with error bars**: `BayesCGSolver` and `bayes_cg` return a Gaussian over the solution of $`\mathbf{A} \mathbf{x} = \mathbf{b}`$, whose mean is the conjugate-gradient iterate under the Krylov prior and whose covariance spreads over the error left when the solve stops early.
- 🔁 **Natural parameters**: `GaussianExpFam` and the conversions between mean, natural and expectation parameters, for natural-gradient and conjugate updates.
- 📈 **Gaussian processes**: exact and Kronecker marginal likelihoods, sparse conditionals and the collapsed and uncollapsed ELBOs, whitening, Matheron's pathwise update, and LOVE caches for fast predictive variances.
- ⏱️ **State-space models**: Kalman filters and RTS smoothers that are sequential, square-root, parallel-in-time or infinite-horizon, nonlinear and sigma-point variants, and SDE kernels (Matérn, periodic, quasi-periodic, sums and products) with their discretisation.
- 🎯 **Quadrature and likelihoods**: Gauss–Hermite, unscented, cubature, Taylor and Monte Carlo integrators behind one interface, with Gaussian, Student-t, Bernoulli, Poisson and other likelihoods and their expected log-likelihoods.
- 🧭 **Approximate inference and ensembles**: Laplace fits, Bayesian learning-rule and damped natural-gradient updates, expectation-propagation sites, and ensemble Kalman, ETKF and ensemble Kalman inversion steps with localisation and inflation.

## 📐 One update, five recipes

| Recipe | What it does with the update | Start from |
|---|---|---|
| Gaussian conditioning | the update itself, with $`\boldsymbol{\Sigma}`$ an operator and $`\mathbf{G}`$ never formed | `linear_gaussian_update`, `condition_linear`, `conditional`, `kalman_gain`, `joseph_update` |
| Gaussian processes | $`\mathbf{H}`$ picks the function at the inputs; the evidence is the marginal likelihood | `gaussian_log_prob`, `kronecker_mll`, `sparse_conditional`, `collapsed_elbo`, `love_cache` |
| state-space models | one update per time step, after a linear prediction | `kalman_filter`, `rts_smoother`, `parallel_kalman_filter`, `MaternSDE` |
| ensembles | $`\boldsymbol{\Sigma}`$ and $`\boldsymbol{\Sigma} \mathbf{H}^\top`$ estimated from $`J`$ particles | `enkf_analysis`, `etkf_analysis`, `ensemble_kalman_gain`, `localized_kalman_gain` |
| nonlinear observations | $`\mathbf{H}`$ and $`\boldsymbol{\Sigma}_\varepsilon`$ replaced by moments under the prior | `statistical_linear_regression`, `sigma_point_kalman_update`, `GaussHermiteIntegrator`, `UnscentedIntegrator` |

A non-Gaussian likelihood leaves the update, and the Laplace, expectation-propagation and natural-gradient routines (`laplace_model`, `ep_tilted_moments`, `blr_full_update`) bring it back to a sequence of Gaussian ones.

## 📥 Install

gaussx-infer is not on PyPI yet; install it from GitHub with Python 3.12 or later, together with the two packages it imports. It brings in JAX, lineax, equinox, matfree, optimistix, einx, jaxtyping and NumPy, and has no extras.

```bash
pip install \
  "gaussx-sketch @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-sketch" \
  "gaussx-linalg @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-linalg" \
  "gaussx-infer @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-infer"
```

In a uv project, name the same tag for all three, as the [workspace README](../../README.md#-install) shows.

## ⏱️ Quickstart: one likelihood, a Kalman filter and a dense Gaussian

An Ornstein–Uhlenbeck process (a Matérn-½ Gaussian process) has the covariance $`k(t, t') = \exp(-\lvert t - t' \rvert / \ell)`$, here with lengthscale $`\ell = 0.5`$, observed at $`T = 500`$ times $`\Delta = 0.02`$ apart with noise variance $`\sigma^2 = 0.1`$. It is also a one-dimensional state-space model, $`x_{t+1} = a x_t + w_t`$ with $`a = \exp(-\Delta / \ell)`$ and $`w_t \sim \mathcal{N}(0, 1 - a^2)`$, so its log-likelihood $`\log p(\mathbf{y})`$ can be computed by a Kalman filter in $`O(T)`$ or as one Gaussian density of a dense $`T \times T`$ covariance in $`O(T^3)`$.

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_infer as gi


jax.config.update("jax_enable_x64", True)

# Shapes: T = 500 time steps; one state, one observation per step

# k(t, t') = exp(−|t − t'| / ℓ), ℓ = 0.5, observed with σ² = 0.1 every Δ = 0.02
ell, noise, dt = 0.5, 0.1, 0.02
# → (T,)
t = dt * jnp.arange(500)
# y_t = sin 4t + ε_t
# → (T, 1)
y = jnp.sin(4.0 * t)[:, None] + jnp.sqrt(noise) * jr.normal(jr.key(0), (500, 1))

# x_{t+1} = a x_t + w_t, w_t ~ 𝒩(0, 1 − a²);  y_t = x_t + ε_t, ε_t ~ 𝒩(0, σ²)
a = jnp.exp(-dt / ell)
# today (gaussx-infer)
# log p(y_{1:T}) by the Kalman filter, O(T)
# (1, 1) transition, observation and noises, (T, 1) → ()
state = gi.kalman_filter(
    jnp.array([[a]]),
    jnp.array([[1.0]]),
    jnp.array([[1.0 - a**2]]),
    jnp.array([[noise]]),
    y,
    jnp.zeros(1),
    jnp.eye(1),
)

# the dense route: Σ = K + σ² I, a Cholesky of a (T, T) matrix, O(T³)
# (T,) → (T, T)
K = jnp.exp(-jnp.abs(einx.subtract("i, j -> i j", t, t)) / ell)
Sigma = lx.MatrixLinearOperator(K + noise * jnp.eye(500), lx.positive_semidefinite_tag)
# today (gaussx-infer)
# log 𝒩(y; 0, Σ)
# (T,), (T, T), (T,) → ()
log_p_dense = gi.gaussian_log_prob(jnp.zeros(500), Sigma, y[:, 0])

gap = abs(state.log_likelihood - log_p_dense)
print(f"{state.log_likelihood:.6f} {log_p_dense:.6f} {gap:.1e}")
```

This prints `-266.673280 -266.673280 2.3e-13`: the filter and the dense Gaussian give the same log-likelihood to $`2 \times 10^{-13}`$, because they are the same model factorised two ways. The filter's state also holds the filtered and predicted moments, which `rts_smoother` turns into the smoothed posterior, and `MaternSDE(variance, lengthscale, order).discretise(dt)` returns the transition and process noise for any Matérn order (order 0 gives exactly the hand-written $`a`$ and $`1 - a^2`$ above). The [Kalman filter notebook](https://jejjohnson.github.io/gaussx/kalman-filter/) takes it further.

## 🔬 What else is in the box

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_infer_roles/gaussx_infer_roles-dark.svg">
    <img alt="gaussx-infer on the role ladder: Gaussians, likelihoods and SDE kernels as models, the quadrature integrators as strategies, and the GP, state-space, expectation, natural-gradient and ensemble recipes as algorithms, on gaussx-linalg's structures and primitives" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_infer_roles/gaussx_infer_roles-light.svg" width="100%">
  </picture>
</p>

gaussx-infer has one public namespace, `gaussx_infer`, with 196 names:

| Area | Symbols | Notes |
|---|---|---|
| Gaussians | `gaussian_log_prob`, `gaussian_entropy`, `gaussian_kl`, `conditional`, `sample_mvn`, `linear_gaussian_update`, `condition_linear`, `joseph_update`, `bayes_cg`, `BayesCGSolver`, `GaussianMRF`, `IntrinsicGMRF`, `ConstrainedGMRF`, `BYM2GMRF`, `GaussianExpFam`, `mean_cov_to_natural`, `natural_to_mean_cov` | 35 names: densities, conditioning, BayesCG, GMRFs and the exponential family |
| Gaussian processes | `kronecker_mll`, `sparse_conditional`, `collapsed_elbo`, `variational_elbo_gaussian`, `whiten_covariance`, `matheron_update`, `build_prediction_cache`, `predict_mean`, `predict_variance`, `love_cache`, `love_variance`, `leave_one_out_cv` | 28 names |
| State-space models | `kalman_filter`, `rts_smoother`, `sqrt_kalman_update`, `parallel_kalman_filter`, `parallel_rts_smoother`, `infinite_horizon_filter`, `nonlinear_kalman_filter`, `dare`, `MaternSDE`, `RBFSDE`, `PeriodicSDE`, `QuasiPeriodicSDE`, `discretize_mfd`, `sde_kl_divergence` | 63 names, including the site and natural-parameter forms used by variational smoothers |
| Quadrature and likelihoods | `GaussHermiteIntegrator`, `UnscentedIntegrator`, `CubatureIntegrator`, `TaylorIntegrator`, `MonteCarloIntegrator`, `expected_log_likelihood`, `statistical_linear_regression`, `moment_match`, `GaussianLikelihood`, `StudentTLikelihood`, `BernoulliLikelihood`, `PoissonLikelihood` | 37 names |
| Approximate inference | `laplace_model`, `laplace_result`, `newton_update`, `blr_full_update`, `blr_diag_update`, `damped_natural_update`, `cavity_distribution`, `site_posterior` | 18 names: Laplace, Bayesian learning rule, EP sites |
| Ensembles | `enkf_analysis`, `etkf_analysis`, `etkf_transform`, `ensemble_kalman_gain`, `localized_kalman_gain`, `inflate_multiplicative`, `inflate_rtps`, `eki_step`, `ensemble_rts_step` | 15 names; the localisation tapers are kernellib's |

## 📖 Documentation

- **[Distributions](https://jejjohnson.github.io/gaussx/reference/distributions/)**, **[Gaussian processes](https://jejjohnson.github.io/gaussx/reference/gp/)**, **[state-space models](https://jejjohnson.github.io/gaussx/reference/ssm/)**, **[quadrature](https://jejjohnson.github.io/gaussx/reference/quadrature/)** and **[inference](https://jejjohnson.github.io/gaussx/reference/inference/)**: the API reference of this package.
- **[Quickstart](https://jejjohnson.github.io/gaussx/quickstart/)**: one GP likelihood five ways, and the calling conventions that are easy to miss.
- **[Capability index](https://jejjohnson.github.io/gaussx/capabilities/)**: every public name with its package, generated from the code.

## 🧩 Ecosystem

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_infer_ecosystem/gaussx_infer_ecosystem-dark.svg">
    <img alt="Who imports gaussx-infer: nine stack repositories, each with the areas of gaussx-infer it uses" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gaussx_infer_ecosystem/gaussx_infer_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| structured covariances and precisions, solves, log-determinants, strategies | [gaussx-linalg](../gaussx-linalg/README.md) |
| the operator interface | [lineax](https://github.com/patrick-kidger/lineax) |
| states, caches and results as pytrees | [equinox](https://github.com/patrick-kidger/equinox) |
| Lanczos and trace estimators behind LOVE and stochastic variances | [matfree](https://github.com/pnkraemer/matfree) |
| the steady-state Riccati fixed point | [optimistix](https://github.com/patrick-kidger/optimistix) |
| NumPyro distributions on these Gaussians | [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss) |
| localisation tapers for ensemble gains | [kernellib](https://github.com/jejjohnson/kernellib) |

On `main`, [filterax](https://github.com/jejjohnson/filterax), [vardax](https://github.com/jejjohnson/vardax), [integrix](https://github.com/jejjohnson/integrix), [argminax](https://github.com/jejjohnson/argminax), the pyrox packages ([pyrox, pyrox-gauss, pyrox-gp, pyrox-lgm and pyrox-ssm](https://github.com/jejjohnson/pyrox)), gauss-flows-models in [gauss_flows](https://github.com/jejjohnson/gauss_flows), sesmax-param in [sesmax](https://github.com/jejjohnson/sesmax), [plumax](https://github.com/jejjohnson/plumax) and [radtrax](https://github.com/jejjohnson/radtrax) import gaussx-infer.

## 🌳 Package layout

```text
packages/gaussx-infer/
├── src/gaussx_infer/
│   ├── _gaussians/    ← densities, conditioning, GMRFs, exponential family
│   ├── _gp/           ← GP likelihoods, conditionals, ELBOs, LOVE
│   ├── _ssm/          ← Kalman filters and smoothers, SDE kernels, DARE
│   ├── _quadrature/   ← integrators, likelihoods, moment matching
│   ├── _approximate/  ← Laplace, natural gradients, EP sites
│   └── _ensemble/     ← ensemble Kalman, ETKF, EKI, inflation
└── tests/
```

## ⚙️ Development

The package is developed in the gaussx workspace; run every command from the repository root, as the [workspace README](../../README.md#%EF%B8%8F-development) and [`AGENTS.md`](../../AGENTS.md) describe.

## 🎓 References

- Rue, H. and Held, L. (2005). *Gaussian Markov Random Fields: Theory and Applications*. Chapman & Hall/CRC.
- Titsias, M. (2009). Variational learning of inducing variables in sparse Gaussian processes. *AISTATS*.
- Riebler, A., Sørbye, S. H., Simpson, D. and Rue, H. (2016). An intuitive Bayesian spatial model for disease mapping that accounts for scaling. *Statistical Methods in Medical Research*, 25(4), 1145–1165.
- Cockayne, J., Oates, C. J., Ipsen, I. C. F. and Girolami, M. (2019). A Bayesian conjugate gradient method. *Bayesian Analysis*, 14(3), 937–1012.
- Pleiss, G., Gardner, J. R., Weinberger, K. Q. and Wilson, A. G. (2018). Constant-time predictive distributions for Gaussian processes. *ICML*.
- Särkkä, S. and García-Fernández, Á. F. (2021). Temporal parallelization of Bayesian smoothers. *IEEE Transactions on Automatic Control*, 66(1), 299–306.

## 📄 License

MIT, see [LICENSE](../../LICENSE).
