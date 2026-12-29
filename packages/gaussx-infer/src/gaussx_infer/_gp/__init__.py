"""GaussX GP-specific helpers: ELBOs, whitening, prediction caches, SVGP.

Sparse-GP convention (gh-353): new helpers follow it, existing ones are
being moved onto it with one-release deprecations. X stacks the N
evaluation inputs and X_ℐ the M = N_ℐ inducing inputs of the inducing set
ℐ; each of the R outputs, indexed by r, has the variational distribution
q(f_ℐ,r) = 𝒩(μ_ℐ,r, L_ℐ,r L_ℐ,rᵀ) over its inducing values. Under the
convention the inducing kernel matrix is the first argument.

| Object | Symbol | Name | Shape / type |
|---|---|---|---|
| Inducing kernel matrix | K_ℐℐ | ``K_zz`` | ``(M, M)`` array or PSD operator |
| Cross-covariance (data × inducing) | K_Xℐ | ``K_xz`` | ``(N, M)`` |
| Prior at the evaluation points | K_XX | ``K_xx`` | ``(N, N)`` |
| Its diagonal | diag(K_XX) | ``K_xx_diag`` | ``(N,)`` |
| Variational mean | μ_ℐ,r | ``q_mu`` | ``(M, R)`` or ``(M,)`` |
| Variational root | L_ℐ,r | ``q_sqrt`` | ``(R, M, M)`` or ``(M, R)`` |

Functions take no ``solver=`` they would ignore.
"""

from gaussx_infer._gp._base_conditional import sparse_conditional
from gaussx_infer._gp._cg_bounds import CGEvidenceBounds, cg_evidence_bounds
from gaussx_infer._gp._collapsed_elbo import (
    collapsed_elbo,
    collapsed_elbo_from_statistics,
    collapsed_upper_bound,
)
from gaussx_infer._gp._elbo import variational_elbo_gaussian, variational_elbo_mc
from gaussx_infer._gp._experts import combine_experts, nested_experts
from gaussx_infer._gp._gauss_kl import gauss_kl
from gaussx_infer._gp._kronecker_gp import (
    kronecker_mll,
    kronecker_posterior_predictive,
)
from gaussx_infer._gp._loo import (
    BlockLOOResult,
    LOOResult,
    leave_block_out_cv,
    leave_one_out_cv,
)
from gaussx_infer._gp._love import (
    LOVECache,
    love_cache,
    love_residual,
    love_variance,
    love_variance_error_bound,
)
from gaussx_infer._gp._matheron import matheron_update
from gaussx_infer._gp._oilmm import oilmm_back_project, oilmm_project
from gaussx_infer._gp._partial_inverse import (
    PartialInverse,
    extend_partial_inverse,
    partial_inverse,
)
from gaussx_infer._gp._prediction_cache import (
    PredictionCache,
    build_prediction_cache,
    extend_prediction_cache,
    predict_covariance,
    predict_mean,
    predict_variance,
)
from gaussx_infer._gp._predictive_variance import (
    predictive_variance_sbpv,
    predictive_variance_spv,
)
from gaussx_infer._gp._svgp import whitened_svgp_predict
from gaussx_infer._gp._svgp_variance import svgp_variance_adjustment
from gaussx_infer._gp._unwhiten import unwhiten, unwhiten_covariance, whiten_covariance
from gaussx_infer._gp._vif import vif_predict


__all__ = [
    "BlockLOOResult",
    "CGEvidenceBounds",
    "LOOResult",
    "LOVECache",
    "PartialInverse",
    "PredictionCache",
    "build_prediction_cache",
    "cg_evidence_bounds",
    "collapsed_elbo",
    "collapsed_elbo_from_statistics",
    "collapsed_upper_bound",
    "combine_experts",
    "extend_partial_inverse",
    "extend_prediction_cache",
    "gauss_kl",
    "kronecker_mll",
    "kronecker_posterior_predictive",
    "leave_block_out_cv",
    "leave_one_out_cv",
    "love_cache",
    "love_residual",
    "love_variance",
    "love_variance_error_bound",
    "matheron_update",
    "nested_experts",
    "oilmm_back_project",
    "oilmm_project",
    "partial_inverse",
    "predict_covariance",
    "predict_mean",
    "predict_variance",
    "predictive_variance_sbpv",
    "predictive_variance_spv",
    "sparse_conditional",
    "svgp_variance_adjustment",
    "unwhiten",
    "unwhiten_covariance",
    "variational_elbo_gaussian",
    "variational_elbo_mc",
    "vif_predict",
    "whiten_covariance",
    "whitened_svgp_predict",
]
