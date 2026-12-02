"""GaussX quadrature / moment-matching -- deterministic and stochastic rules."""

from gaussx._quadrature._adf import AssumedDensityFilter
from gaussx._quadrature._cubature import CubatureIntegrator
from gaussx._quadrature._expectations import (
    cost_expectation,
    elbo,
    expected_log_likelihood,
    gradient_expectation,
    log_likelihood_expectation,
    mean_expectation,
)
from gaussx._quadrature._fifth_order import FifthOrderCubatureIntegrator
from gaussx._quadrature._gauss_hermite import GaussHermiteIntegrator
from gaussx._quadrature._integrator import AbstractIntegrator, moment_transform
from gaussx._quadrature._likelihood import AbstractLikelihood, GaussianLikelihood
from gaussx._quadrature._likelihoods import (
    BernoulliLikelihood,
    BinomialLikelihood,
    CallableLikelihood,
    HeteroscedasticGaussianLikelihood,
    NegativeBinomialLikelihood,
    PoissonLikelihood,
    SoftmaxLikelihood,
    StudentTLikelihood,
)
from gaussx._quadrature._moment_match import MomentMatchResult, moment_match
from gaussx._quadrature._monte_carlo import MonteCarloIntegrator
from gaussx._quadrature._quadrature import (
    cubature_points,
    fifth_order_cubature_points,
    gauss_hermite_points,
    sigma_points,
)
from gaussx._quadrature._slr import SLRResult, statistical_linear_regression
from gaussx._quadrature._taylor import TaylorIntegrator
from gaussx._quadrature._theta_design import theta_design
from gaussx._quadrature._tilted_moments import ep_tilted_moments
from gaussx._quadrature._types import GaussianState, PropagationResult
from gaussx._quadrature._unscented import UnscentedIntegrator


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
    "MomentMatchResult",
    "MonteCarloIntegrator",
    "NegativeBinomialLikelihood",
    "PoissonLikelihood",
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
