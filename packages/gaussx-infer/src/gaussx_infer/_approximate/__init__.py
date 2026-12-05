"""Approximate Gaussian posteriors: Laplace steps, sites, natural-gradient and
Bayesian-learning-rule updates, and the evidence terms they share.
"""

from typing import Any

from gaussx_infer._approximate._blr import (
    blr_diag_update,
    blr_full_update,
)
from gaussx_infer._approximate._inference import (
    cavity_distribution,
    gaussian_expected_log_lik,
    log_marginal_likelihood,
    newton_update,
    trace_correction,
)
from gaussx_infer._approximate._natural_gradient import (
    damped_natural_update,
    riemannian_psd_correction,
)
from gaussx_infer._approximate._sites import (
    SitePosterior,
    site_evidence_correction,
    site_log_evidence,
    site_posterior,
)


__all__ = [
    "LaplaceModel",
    "LaplaceResult",
    "SitePosterior",
    "blr_diag_update",
    "blr_full_update",
    "cavity_distribution",
    "damped_natural_update",
    "gaussian_expected_log_lik",
    "laplace_model",
    "laplace_result",
    "log_marginal_likelihood",
    "newton_update",
    "riemannian_psd_correction",
    "site_evidence_correction",
    "site_log_evidence",
    "site_posterior",
    "trace_correction",
    "vb_mean_correction",
]


# The Laplace step and vb_mean_correction take the GMRF priors (G6); as in
# ``gaussx_infer._gaussians``, resolve them lazily (PEP 562).
def __getattr__(name: str) -> Any:
    if name in (
        "LaplaceModel",
        "LaplaceResult",
        "laplace_model",
        "laplace_result",
    ):
        from gaussx_infer._approximate import _laplace

        return getattr(_laplace, name)
    if name == "vb_mean_correction":
        from gaussx_infer._approximate._vb_correction import vb_mean_correction

        return vb_mean_correction
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
