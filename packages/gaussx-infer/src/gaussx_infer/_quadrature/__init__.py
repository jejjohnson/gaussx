"""GaussX quadrature / moment-matching -- deterministic and stochastic rules."""

from gaussx_infer._quadrature._adf import AssumedDensityFilter
from gaussx_infer._quadrature._cubature import CubatureIntegrator
from gaussx_infer._quadrature._expectations import (
    cost_expectation,
    elbo,
    expected_log_likelihood,
    gradient_expectation,
    log_likelihood_expectation,
    mean_expectation,
)
from gaussx_infer._quadrature._fifth_order import FifthOrderCubatureIntegrator
from gaussx_infer._quadrature._gauss_hermite import GaussHermiteIntegrator
from gaussx_infer._quadrature._hessian import LowRankHessian, ProbedHessian
from gaussx_infer._quadrature._integrator import AbstractIntegrator, moment_transform
from gaussx_infer._quadrature._likelihood import AbstractLikelihood, GaussianLikelihood
from gaussx_infer._quadrature._likelihoods import (
    BernoulliLikelihood,
    BinomialLikelihood,
    CallableLikelihood,
    HeteroscedasticGaussianLikelihood,
    NegativeBinomialLikelihood,
    PoissonLikelihood,
    SoftmaxLikelihood,
    StudentTLikelihood,
)
from gaussx_infer._quadrature._moment_match import MomentMatchResult, moment_match
from gaussx_infer._quadrature._monte_carlo import MonteCarloIntegrator
from gaussx_infer._quadrature._quadrature import (
    cubature_points,
    fifth_order_cubature_points,
    gauss_hermite_points,
    sigma_points,
)
from gaussx_infer._quadrature._slr import SLRResult, statistical_linear_regression
from gaussx_infer._quadrature._taylor import TaylorIntegrator
from gaussx_infer._quadrature._theta_design import theta_design
from gaussx_infer._quadrature._tilted_moments import ep_tilted_moments
from gaussx_infer._quadrature._types import GaussianState, PropagationResult
from gaussx_infer._quadrature._unscented import UnscentedIntegrator


__all__ = [
    "AbstractIntegrator",
    "AbstractLikelihood",
    "AssumedDensityFilter",
    "BernoulliLikelihood",
    "BinomialLikelihood",
    "CallableLikelihood",
    "CubatureIntegrator",
    "FifthOrderCubatureIntegrator",
    "GaussHermiteIntegrator",
    "GaussianLikelihood",
    "GaussianState",
    "HeteroscedasticGaussianLikelihood",
    "LowRankHessian",
    "MomentMatchResult",
    "MonteCarloIntegrator",
    "NegativeBinomialLikelihood",
    "PoissonLikelihood",
    "ProbedHessian",
    "PropagationResult",
    "SLRResult",
    "SoftmaxLikelihood",
    "StudentTLikelihood",
    "TaylorIntegrator",
    "UnscentedIntegrator",
    "cost_expectation",
    "cubature_points",
    "elbo",
    "ep_tilted_moments",
    "expected_log_likelihood",
    "fifth_order_cubature_points",
    "gauss_hermite_points",
    "gradient_expectation",
    "log_likelihood_expectation",
    "mean_expectation",
    "moment_match",
    "moment_transform",
    "sigma_points",
    "statistical_linear_regression",
    "theta_design",
]
