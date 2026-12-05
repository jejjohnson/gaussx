"""Gaussian distributions x ~ 𝒩(μ, Σ) with log-density, entropy and KL helpers.

The array-level helpers (`gaussian_log_prob`, `gaussian_kl`, `conditional`, …)
import eagerly; the GMRF fields load lazily. The NumPyro distribution classes
(`MultivariateNormal`, `LGSSM`, …) live in the pyrox-gauss package.
"""

from __future__ import annotations

from typing import Any

from gaussx_infer._gaussians._chandrupatla import Chandrupatla
from gaussx_infer._gaussians._conditional import (
    LinearGaussianPosterior,
    conditional,
    linear_gaussian_update,
)
from gaussx_infer._gaussians._expfam import (
    GaussianExpFam,
    fisher_info,
    kl_divergence,
    log_partition,
    sufficient_stats,
    to_mean_cov,
)
from gaussx_infer._gaussians._gaussian import (
    gaussian_entropy,
    gaussian_log_prob,
    kl_standard_normal,
)
from gaussx_infer._gaussians._information import (
    InformationDiagnostics,
    information_diagnostics,
)
from gaussx_infer._gaussians._joseph import joseph_update
from gaussx_infer._gaussians._kl import gaussian_kl
from gaussx_infer._gaussians._natural import (
    expectation_to_mean_chol,
    expectation_to_natural,
    mean_chol_to_expectation,
    mean_chol_to_natural,
    mean_cov_to_natural,
    natural_to_expectation,
    natural_to_mean_chol,
    natural_to_mean_cov,
)
from gaussx_infer._gaussians._prior import GaussianPrior
from gaussx_infer._gaussians._quantile import (
    mixture_quantile,
    mixture_quantile_gaussian_approx,
)
from gaussx_infer._gaussians._sample import sample_joint_conditional, sample_mvn


__all__ = [
    "BYM2GMRF",
    "Chandrupatla",
    "ConstrainedGMRF",
    "GaussianExpFam",
    "GaussianMRF",
    "GaussianPrior",
    "InformationDiagnostics",
    "IntrinsicGMRF",
    "LinearGaussianPosterior",
    "conditional",
    "expectation_to_mean_chol",
    "expectation_to_natural",
    "fisher_info",
    "gaussian_entropy",
    "gaussian_kl",
    "gaussian_log_prob",
    "information_diagnostics",
    "joseph_update",
    "kl_divergence",
    "kl_standard_normal",
    "linear_gaussian_update",
    "log_partition",
    "mean_chol_to_expectation",
    "mean_chol_to_natural",
    "mean_cov_to_natural",
    "mixture_quantile",
    "mixture_quantile_gaussian_approx",
    "natural_to_expectation",
    "natural_to_mean_chol",
    "natural_to_mean_cov",
    "sample_joint_conditional",
    "sample_mvn",
    "sufficient_stats",
    "to_mean_cov",
]


# The GMRF fields load through the PEP 562 ``__getattr__`` below.
def __getattr__(name: str) -> Any:
    if name in ("GaussianMRF", "IntrinsicGMRF", "ConstrainedGMRF", "BYM2GMRF"):
        from gaussx_infer._gaussians import _gmrf

        return getattr(_gmrf, name)
    raise AttributeError(f"module 'gaussx_infer._gaussians' has no attribute {name!r}")
