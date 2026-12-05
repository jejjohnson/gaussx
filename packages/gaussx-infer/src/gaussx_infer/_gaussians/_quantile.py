"""Quantiles of the Gaussian matched to the moments of an ensemble.

τ ∈ [0, 1] is a quantile level and F⁻¹(τ) the quantile. A mixture of E
members with CDFs F_e, e = 1, …, E, has the CDF F_mix(y) = (1/E) ∑_e F_e(y);
a Gaussian member is 𝒩(μ_e, σ_e²). Φ is the standard normal CDF. The exact
quantile, the root of F_mix(y) − τ, needs a root finder:
``gauss_flows_maps.monotone.monotone_inverse``.
"""

from __future__ import annotations

import einx
import jax.numpy as jnp
import jax.scipy.special
from jaxtyping import Array, ArrayLike, Float

from gaussx_infer._einx import reduce


def mixture_quantile_gaussian_approx(
    means: Float[Array, "*batch E"],
    stds: Float[Array, "*batch E"],
    q: Float[ArrayLike, " Q"],
) -> Float[Array, "*batch Q"]:
    """Quantiles of the Gaussian matched to an ensemble's first two moments.

        F_mix⁻¹(τ) ≈ μ_mix + σ_mix Φ⁻¹(τ)
        μ_mix = (1/E) ∑_e μ_e,   σ_mix² = (1/E) ∑_e (σ_e² + (μ_e − μ_mix)²)

    μ_mix and σ_mix² are the exact mean and variance of the equal-weight
    mixture of 𝒩(μ_e, σ_e²); its quantiles are approximated by those of
    𝒩(μ_mix, σ_mix²), the deep-ensemble predictive of Lakshminarayanan,
    Pritzel & Blundell (2017). It is exact for a single member and cheap
    otherwise: a diagnostic, or a seed for the brackets of a root finder.

    Algorithm:
        1. Average the member means into μ_mix and take the deviations
           μ_e − μ_mix, which avoid the cancellation of the raw-moment form
           (1/E) ∑_e (σ_e² + μ_e²) − μ_mix².
        2. Rescale σ_e and the deviations by their largest magnitude s, so
           squaring cannot overflow, and take
           σ_mix = s ((1/E) ∑_e ((σ_e/s)² + ((μ_e − μ_mix)/s)²))^½.
        3. Return μ_mix + σ_mix Φ⁻¹(τ) for every level.

    Args:
        means: Member means μ_e, shape ``(*batch, E)``.
        stds: Member standard deviations σ_e, shape ``(*batch, E)``.
        q: Quantile levels τ, shape ``(Q,)``.

    Returns:
        The approximate quantiles μ_mix + σ_mix Φ⁻¹(τ), shape
        ``(*batch, Q)``.

    References:
        Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and
        scalable predictive uncertainty estimation using deep ensembles.
        *NeurIPS 30*.

    Examples:
        A single member is its own Gaussian, so the quantiles are exact:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> y = gaussx_infer.mixture_quantile_gaussian_approx(
        ...     jnp.array([[0.0]]), jnp.array([[2.0]]), jnp.array([0.5, 0.8413447])
        ... )
        >>> [round(float(v), 4) for v in y[0]]
        [0.0, 2.0]

        Two members at ±1 with unit spread have σ_mix² = 2:

        >>> means = jnp.array([[-1.0, 1.0]])
        >>> stds = jnp.array([[1.0, 1.0]])
        >>> y = gaussx_infer.mixture_quantile_gaussian_approx(means, stds, 0.8413447)
        >>> y.shape, round(float(y[0, 0]) ** 2, 3)
        ((1, 1), 2.0)
    """
    dtype = jnp.result_type(means, stds, q, float)
    means = jnp.asarray(means, dtype)
    stds = jnp.asarray(stds, dtype)
    q = jnp.atleast_1d(jnp.asarray(q, dtype))
    # μ_mix = (1/E) ∑_e μ_e
    mixture_mean = reduce(means, "... e -> ...", "mean")
    # μ_e − μ_mix
    deviations = einx.subtract("... e, ... -> ... e", means, mixture_mean)
    # Rescaled norm: σ_e² would overflow for σ_e near sqrt(max float).
    # |σ_e|
    abs_stds = jnp.abs(stds)
    # |μ_e − μ_mix|
    abs_deviations = jnp.abs(deviations)
    # max_e |σ_e|
    max_std = reduce(abs_stds, "... e -> ...", "max")
    # max_e |μ_e − μ_mix|
    max_deviation = reduce(abs_deviations, "... e -> ...", "max")
    # s = max(max_e |σ_e|, max_e |μ_e − μ_mix|)
    scale = jnp.maximum(max_std, max_deviation)
    # s ← 1 where s = 0, so an all-zero ensemble divides safely
    scale = jnp.where(scale > 0, scale, jnp.ones_like(scale))
    # σ_e / s
    scaled_stds = einx.divide("... e, ... -> ... e", stds, scale)
    # (μ_e − μ_mix) / s
    scaled_deviations = einx.divide("... e, ... -> ... e", deviations, scale)
    # (σ_e/s)² + ((μ_e − μ_mix)/s)²
    scaled_second_moments = scaled_stds**2 + scaled_deviations**2
    # σ_mix² / s² = (1/E) ∑_e ((σ_e/s)² + ((μ_e − μ_mix)/s)²)
    scaled_variance = reduce(scaled_second_moments, "... e -> ...", "mean")
    # σ_mix = s (σ_mix² / s²)^½
    mixture_std = scale * jnp.sqrt(scaled_variance)
    # Φ⁻¹(τ)
    standard_quantiles = jax.scipy.special.ndtri(q)
    # σ_mix Φ⁻¹(τ)
    spread = einx.multiply("..., q -> ... q", mixture_std, standard_quantiles)
    # μ_mix + σ_mix Φ⁻¹(τ)
    return einx.add("..., ... q -> ... q", mixture_mean, spread)
