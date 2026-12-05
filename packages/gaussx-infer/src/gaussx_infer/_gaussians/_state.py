"""The Gaussian belief x ~ 𝒩(μ_x, Σ_x) as a mean and a covariance operator."""

from __future__ import annotations

import equinox as eqx
import lineax as lx
from jaxtyping import Array, Float


class GaussianState(eqx.Module):
    """Gaussian belief as a pair of mean and covariance operator.

        x ~ 𝒩(μ_x, Σ_x),    x ∈ ℝ^D_x

    Attributes:
        mean: Mean μ_x.
        cov: Covariance Σ_x, as a lineax operator.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> state = GaussianState(mean=jnp.zeros(2), cov=covariance)
        >>> state.mean.shape
        (2,)
    """

    mean: Float[Array, " N"]
    cov: lx.AbstractLinearOperator
