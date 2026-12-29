"""Jacobi elliptic functions sn, cn, dn and the integral K(m), in JAX.

In the ``scipy.special`` convention m = k², for the contour rule of
`gaussx_linalg.sqrt_inv_matmul`.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


# The arithmetic-geometric mean converges quadratically, so 12 steps take a
# float64 pair to machine precision even for a modulus within 1e-10 of 1.
_AGM_ITERATIONS = 12


def ellipk(
    modulus: Float[Array, ""],
    *,
    complement: Float[Array, ""] | None = None,
) -> Float[Array, ""]:
    """Complete elliptic integral of the first kind K(m).

        K(m) = π / (2 agm(1, √(1 − m)))

    The arithmetic-geometric mean makes the whole evaluation a fixed-length
    JAX-traceable loop. ``modulus`` is the *parameter* m = k², matching the
    ``scipy.special.ellipk`` convention. Pass ``complement`` = 1 − m when it
    is known more accurately than ``1 - modulus`` can be rounded.

    Args:
        modulus: The parameter m.
        complement: The complementary parameter 1 − m, or ``None`` to form
            it from m.

    Returns:
        The scalar K(m).
    """
    if complement is None:
        # 1 − m
        complement = 1.0 - modulus
    # a₀ = 1
    arithmetic_mean = jnp.ones_like(modulus)
    # b₀ = √(1 − m)
    geometric_mean = jnp.sqrt(complement)
    for _ in range(_AGM_ITERATIONS):
        # a_n+1 = (a_n + b_n) / 2
        next_arithmetic = 0.5 * (arithmetic_mean + geometric_mean)
        # b_n+1 = √(a_n b_n)
        next_geometric = jnp.sqrt(arithmetic_mean * geometric_mean)
        arithmetic_mean, geometric_mean = next_arithmetic, next_geometric
    # K(m) = π / (2 agm(1, √(1 − m)))
    return 0.5 * jnp.pi / arithmetic_mean


def ellipj(
    argument: Float[Array, " J"],
    modulus: Float[Array, ""],
    *,
    complement: Float[Array, ""] | None = None,
) -> tuple[Float[Array, " J"], Float[Array, " J"], Float[Array, " J"]]:
    """Jacobi elliptic functions (sn, cn, dn) of u ∣ m.

        sn(u) = sin φ₀,   cn(u) = cos φ₀,   dn(u) = √(1 − m sn(u)²)

    Descending Landen transformation (Abramowitz and Stegun 16.4): run the
    arithmetic-geometric mean forward to collapse the parameter to zero,
    where the functions reduce to sin and cos, then descend the recorded
    sequence back to the requested parameter. ``modulus`` is the parameter
    m = k², matching ``scipy.special.ellipj``; ``complement`` is 1 − m, as
    for `ellipk`.

    Args:
        argument: The arguments u, one per node.
        modulus: The parameter m.
        complement: The complementary parameter 1 − m, or ``None`` to form
            it from m.

    Returns:
        Tuple ``(sn, cn, dn)``, each the length of ``argument``.
    """
    if complement is None:
        # 1 − m
        complement = 1.0 - modulus
    # a₀ = 1
    arithmetic_mean = jnp.ones_like(modulus)
    # b₀ = √(1 − m)
    geometric_mean = jnp.sqrt(complement)
    # c₀ = √m
    half_gap = jnp.sqrt(modulus)
    means, half_gaps = [arithmetic_mean], [half_gap]
    for _ in range(_AGM_ITERATIONS):
        # a_n+1 = (a_n + b_n) / 2
        next_arithmetic = 0.5 * (arithmetic_mean + geometric_mean)
        # b_n+1 = √(a_n b_n)
        next_geometric = jnp.sqrt(arithmetic_mean * geometric_mean)
        # c_n+1 = (a_n − b_n) / 2
        half_gap = 0.5 * (arithmetic_mean - geometric_mean)
        arithmetic_mean, geometric_mean = next_arithmetic, next_geometric
        means.append(arithmetic_mean)
        half_gaps.append(half_gap)

    # φ_N = 2ᴺ a_N u
    phase = (2.0**_AGM_ITERATIONS) * means[-1] * argument
    for step in range(_AGM_ITERATIONS, 0, -1):
        # c_n / a_n
        ratio = half_gaps[step] / means[step]
        # (c_n / a_n) sin φ_n
        sine_term = ratio * jnp.sin(phase)
        # The ratio is below one in exact arithmetic; the clip only guards the
        # rounding boundary, where arcsin would otherwise return NaN.
        clipped = jnp.clip(sine_term, -1.0, 1.0)
        # φ_n−1 = (φ_n + arcsin((c_n / a_n) sin φ_n)) / 2
        phase = 0.5 * (phase + jnp.arcsin(clipped))

    # sn = sin φ₀
    sn = jnp.sin(phase)
    # cn = cos φ₀
    cn = jnp.cos(phase)
    # 1 − m sn² = cn² + (1 − m) sn², which avoids cancelling near m = 1.
    # dn = √(cn² + (1 − m) sn²)
    dn = jnp.sqrt(cn**2 + complement * sn**2)
    return sn, cn, dn
