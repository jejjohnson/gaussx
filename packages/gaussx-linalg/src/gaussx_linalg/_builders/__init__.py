"""Precision builders for latent Gaussian models (INLA components).

Each builder returns a structure matrix R or a precision Λ as the structured
operator that sends the solves, log-determinants and marginal variances to their
cheapest exact path.
"""

from gaussx_linalg._builders._areal import (
    besag_structure,
    bym2_precision,
    generalized_variance_scale,
)
from gaussx_linalg._builders._spde import (
    matern_spde_params,
    spde_precision,
    spde_precision_grid,
)
from gaussx_linalg._builders._temporal import (
    ar1_precision,
    iid_precision,
    rw1_structure,
    rw2_structure,
)
from gaussx_linalg._builders._vecchia import (
    vecchia_factors,
    vecchia_precision,
    vecchia_unwhiten,
    vecchia_whiten,
)
from gaussx_linalg._builders._vecchia_neighbors import (
    correlation_distance,
    maximin_ordering,
    vecchia_neighbors,
)
from gaussx_linalg._builders._vif import (
    VIFFactors,
    vif_covariance,
    vif_factors,
    vif_neighbors,
    vif_precision,
)


__all__ = [
    "VIFFactors",
    "ar1_precision",
    "besag_structure",
    "bym2_precision",
    "correlation_distance",
    "generalized_variance_scale",
    "iid_precision",
    "matern_spde_params",
    "maximin_ordering",
    "rw1_structure",
    "rw2_structure",
    "spde_precision",
    "spde_precision_grid",
    "vecchia_factors",
    "vecchia_neighbors",
    "vecchia_precision",
    "vecchia_unwhiten",
    "vecchia_whiten",
    "vif_covariance",
    "vif_factors",
    "vif_neighbors",
    "vif_precision",
]
