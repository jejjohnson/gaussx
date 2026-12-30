# Gaussian Processes

Layer 3 recipes for GP inference: conditioning, whitening, prediction caches,
pathwise (Matheron) sampling, variational bounds, and cross-validation — all
expressed over covariance *operators* so structured kernels keep their fast
paths end to end. The modelling shell (kernels with hyperparameter priors,
NumPyro sites) lives downstream; gaussx owns the math.

## Conditioning & prediction

The standard posterior, with $\boldsymbol{\Sigma}_y = \mathbf{K}_{XX} + \sigma_\varepsilon^2 \mathbf{I} \in \mathbb{R}^{N \times N}$ the covariance of the training targets $\mathbf{y}$ with mean $\boldsymbol{\mu}_y$, $\mathbf{K}_{*X} \in \mathbb{R}^{M \times N}$ the cross-covariance with the $M$ test inputs and $\mathbf{K}_{**}$ the prior kernel matrix at the test inputs:

$$
\boldsymbol{\mu}_* = \mathbf{K}_{*X} \boldsymbol{\Sigma}_y^{-1} (\mathbf{y} - \boldsymbol{\mu}_y)
$$

$$
\boldsymbol{\Sigma}_{**} = \mathbf{K}_{**} - \mathbf{K}_{*X} \boldsymbol{\Sigma}_y^{-1} \mathbf{K}_{X*}
$$

plus a precomputed-cache variant for repeated test-time queries and a
Kronecker-structured path for separable kernels on grids.

The sparse-GP helpers share one convention (gh-353):

| Object | Name | Shape / type |
|---|---|---|
| Inducing covariance (first argument) | `K_zz` | `(M, M)` array or PSD operator |
| Cross-covariance (data × inducing) | `K_xz` | `(N, M)` |
| Prior at the evaluation points | `K_xx` / `K_xx_diag` | `(N, N)` / `(N,)` |
| Variational mean | `q_mu` | `(M, R)` or `(M,)` |
| Variational root | `q_sqrt` | `(R, M, M)` or `(M, R)` |

`sparse_conditional` follows it; it replaced `base_conditional`, whose
cross-covariance was `(M, N)`. `collapsed_elbo` takes `K_xx_diag=` (formerly
`K_diag=`), and neither `collapsed_elbo` nor `gauss_kl` takes a `solver=`.

When the solve is too long to finish, `partial_inverse` looks at $\boldsymbol{\Sigma}_y$ through a few directions, single readings first and conjugate-gradient steps after, and `predict_mean` and `predict_variance` take the result in place of a cache. The variance then includes what the stopped solve does not know (Wenger et al., 2022), so it is never below the exact one, and `extend_partial_inverse` goes on from where it stopped.

`predict_covariance` gives the covariance between the test points, which the error of a regional average or of a gradient needs. `extend_prediction_cache` adds readings to a cache in $O(N^2 n)$ instead of factoring again.

`vif_predict` predicts from the factors of [inducing points plus neighbours](gmrf.md): the low rank gives the large scale, and the neighbours of each new place correct it by what the low rank missed at them.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [sparse_conditional, build_prediction_cache, PredictionCache, extend_prediction_cache, predict_mean, predict_variance, predict_covariance, partial_inverse, extend_partial_inverse, PartialInverse, conditional_interpolate, rts_interpolate, kronecker_posterior_predictive, kronecker_mll, vif_predict]

## Combining experts

When the readings are cut into parts and each part has its own small GP, `combine_experts` makes one prediction out of the parts' means and variances. The committees count the prior once; the product counts it once per part, so it is too sure where nobody knows anything. All four rules assume that the parts are independent given the function value, and their variance can fall below the exact one. `nested_experts` also takes the covariances of the means, assumes nothing more, and never falls below it.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [combine_experts, nested_experts]

## Pathwise sampling

Matheron's rule turns joint prior draws $(\mathbf{x}_A, \mathbf{x}_B)$ into posterior draws of $\mathbf{x}_A \mid \mathbf{x}_B = \boldsymbol{\beta}$: $\mathbf{x}_A + \boldsymbol{\Sigma}_{AB} \boldsymbol{\Sigma}_{BB}^{-1} (\boldsymbol{\beta} - \mathbf{x}_B)$.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [matheron_update]

## Whitening

The whitened parameterization $\mathbf{f}_{\mathcal{I}} = \mathbf{L}_{\mathcal{I}\mathcal{I}} \mathbf{z}_{\mathcal{I}}$, $\mathbf{z}_{\mathcal{I}} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ with $\mathbf{L}_{\mathcal{I}\mathcal{I}} \mathbf{L}_{\mathcal{I}\mathcal{I}}^\top = \mathbf{K}_{\mathcal{I}\mathcal{I}}$ that keeps sparse-variational optimization well-conditioned, and the whitened SVGP predictive that consumes it.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [unwhiten, unwhiten_covariance, whiten_covariance, whitened_svgp_predict, svgp_variance_adjustment]

## Variational bounds & KL

ELBOs for Gaussian and Monte-Carlo variational families, the collapsed
(Titsias) sparse bound, and the Gaussian-to-Gaussian KL term.

`collapsed_elbo` lies below the log evidence and `collapsed_upper_bound` above it, at the same $O(N M^2)$ cost, so the distance between them says whether the inducing points are enough. Both take one noise variance, or one per observation. `collapsed_elbo_from_statistics` is the same lower bound when the inputs are uncertain: it takes the kernel's expectations $\Psi_0, \Psi_1, \Psi_2$. `cg_evidence_bounds` gives a tighter pair for a few products with the full kernel matrix, from a CG solve that may stop early.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [variational_elbo_gaussian, variational_elbo_mc, collapsed_elbo, collapsed_upper_bound, cg_evidence_bounds, CGEvidenceBounds, collapsed_elbo_from_statistics, gauss_kl]

## Cross-validation & diagnostics

LOVE-style cached predictive variances and closed-form leave-one-out
cross-validation from a single factorization. `leave_block_out_cv` leaves out a
whole block, such as a satellite track, whose readings vouch for each other.

When the LOVE bound (`love_variance_error_bound`) comes back too loose, `predictive_variance_sbpv` and `predictive_variance_spv` estimate the predictive variances $\mathrm{diag}(\boldsymbol{\Omega}_\text{det} - \mathbf{C}^\top (\mathbf{W} + \boldsymbol{\Sigma}^{-1})^{-1} \mathbf{C})$ without bias from draws (SBPV) or sign probes (SPV), with an error that falls as $1/\sqrt{\ell}$ (Gyger, Furrer & Sigrist, 2026, §4.2). They take the draws and solves as callables, so any model can use them. For a sparse precision, `selected_inverse` gives the variances on the factor's pattern exactly.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [love_cache, love_variance, love_residual, love_variance_error_bound, LOVECache, predictive_variance_sbpv, predictive_variance_spv, leave_one_out_cv, LOOResult, leave_block_out_cv, BlockLOOResult]

## Multi-output projections

The orthogonal instantaneous linear mixing model (OILMM): project multi-output
observations into independent latent processes and back.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [oilmm_project, oilmm_back_project]
