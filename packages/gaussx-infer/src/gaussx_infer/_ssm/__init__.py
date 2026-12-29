"""State-space recipes for linear-Gaussian and Gauss-Markov models.

Kalman filters and RTS smoothers (sequential, parallel, square-root,
infinite-horizon, mean-field and nonlinear), SDE kernels and their exact
discretisation, SpInGP, the UDL factorisation of a chain precision, and
the natural-parameter, site and variational tools: CVI and EP sites, the
natural and expectation parameters of a chain, and the Gaussian-path
linearisation of a nonlinear SDE.
"""

from gaussx_infer._ssm._affine import affine_recursion
from gaussx_infer._ssm._autocovariance import sde_autocovariance
from gaussx_infer._ssm._bryson_frazier import bryson_frazier_smoother
from gaussx_infer._ssm._change_point import ChangePointSDE
from gaussx_infer._ssm._composition import ProductSDE, QuasiPeriodicSDE, SumSDE
from gaussx_infer._ssm._constant import ConstantSDE
from gaussx_infer._ssm._cvi import (
    GaussianSites,
    cvi_update_sites,
    sites_to_precision,
)
from gaussx_infer._ssm._dare import DAREResult, dare
from gaussx_infer._ssm._discretise import (
    discretize_mfd,
    discretize_mfd_sequence,
    process_noise_covariance,
)
from gaussx_infer._ssm._emission import EmissionModel
from gaussx_infer._ssm._filter_bank import (
    FilterBankModes,
    FilterBankState,
    filter_bank_init,
    filter_bank_moments,
    filter_bank_step,
)
from gaussx_infer._ssm._fixed_point import (
    FixedPointState,
    fixed_point_init,
    fixed_point_step,
)
from gaussx_infer._ssm._forced import sde_forced_response
from gaussx_infer._ssm._infinite_horizon_kalman import (
    infinite_horizon_filter,
    infinite_horizon_smoother,
)
from gaussx_infer._ssm._integrated import IntegratedSDE, augment_with_integrals
from gaussx_infer._ssm._interpolation import conditional_interpolate, rts_interpolate
from gaussx_infer._ssm._kalman import (
    FilterState,
    kalman_filter,
    kalman_gain,
    rts_smoother,
)
from gaussx_infer._ssm._matern import MaternSDE
from gaussx_infer._ssm._meanfield_kalman import (
    meanfield_kalman_filter,
    meanfield_rts_smoother,
)
from gaussx_infer._ssm._nonlinear_filter import (
    nonlinear_kalman_filter,
    nonlinear_rts_smoother,
    nonlinear_rts_step,
)
from gaussx_infer._ssm._nonlinear_update import (
    masked_moment_inputs,
    nonlinear_kalman_predict,
    nonlinear_kalman_update,
    sigma_point_kalman_update,
)
from gaussx_infer._ssm._pairwise_marginals import pairwise_marginals
from gaussx_infer._ssm._parallel_kalman import (
    parallel_kalman_filter,
    parallel_rts_smoother,
)
from gaussx_infer._ssm._periodic import CosineSDE, PeriodicSDE
from gaussx_infer._ssm._rbf import RBFSDE
from gaussx_infer._ssm._rts_sample import rts_sample
from gaussx_infer._ssm._sde_kernel import SDEKernel, SDEParams
from gaussx_infer._ssm._sde_kl import LinearizedSDE, linearize_sde, sde_kl_divergence
from gaussx_infer._ssm._site_natural import (
    cavity_from_marginal,
    site_mean_var_from_natural,
    site_natural_from_tilted,
)
from gaussx_infer._ssm._spingp import spingp_log_likelihood, spingp_posterior
from gaussx_infer._ssm._sqrt_step import (
    sqrt_backward_conditional,
    sqrt_kalman_predict,
    sqrt_kalman_update,
    sqrt_rts_step,
)
from gaussx_infer._ssm._ssm_natural import (
    expectations_to_ssm,
    naturals_to_ssm,
    ssm_to_expectations,
    ssm_to_naturals,
)
from gaussx_infer._ssm._udl import (
    udl_from_ssm_params,
    udl_to_ssm_params,
)
from gaussx_infer._ssm._wiener import IntegratedWienerSDE, preconditioned_transition


__all__ = [
    "RBFSDE",
    "ChangePointSDE",
    "ConstantSDE",
    "CosineSDE",
    "DAREResult",
    "EmissionModel",
    "FilterBankModes",
    "FilterBankState",
    "FilterState",
    "FixedPointState",
    "GaussianSites",
    "IntegratedSDE",
    "IntegratedWienerSDE",
    "LinearizedSDE",
    "MaternSDE",
    "PeriodicSDE",
    "ProductSDE",
    "QuasiPeriodicSDE",
    "SDEKernel",
    "SDEParams",
    "SumSDE",
    "affine_recursion",
    "augment_with_integrals",
    "bryson_frazier_smoother",
    "cavity_from_marginal",
    "conditional_interpolate",
    "cvi_update_sites",
    "dare",
    "discretize_mfd",
    "discretize_mfd_sequence",
    "expectations_to_ssm",
    "filter_bank_init",
    "filter_bank_moments",
    "filter_bank_step",
    "fixed_point_init",
    "fixed_point_step",
    "infinite_horizon_filter",
    "infinite_horizon_smoother",
    "kalman_filter",
    "kalman_gain",
    "linearize_sde",
    "masked_moment_inputs",
    "meanfield_kalman_filter",
    "meanfield_rts_smoother",
    "naturals_to_ssm",
    "nonlinear_kalman_filter",
    "nonlinear_kalman_predict",
    "nonlinear_kalman_update",
    "nonlinear_rts_smoother",
    "nonlinear_rts_step",
    "pairwise_marginals",
    "parallel_kalman_filter",
    "parallel_rts_smoother",
    "preconditioned_transition",
    "process_noise_covariance",
    "rts_interpolate",
    "rts_sample",
    "rts_smoother",
    "sde_autocovariance",
    "sde_forced_response",
    "sde_kl_divergence",
    "sigma_point_kalman_update",
    "site_mean_var_from_natural",
    "site_natural_from_tilted",
    "sites_to_precision",
    "spingp_log_likelihood",
    "spingp_posterior",
    "sqrt_backward_conditional",
    "sqrt_kalman_predict",
    "sqrt_kalman_update",
    "sqrt_rts_step",
    "ssm_to_expectations",
    "ssm_to_naturals",
    "udl_from_ssm_params",
    "udl_to_ssm_params",
]
