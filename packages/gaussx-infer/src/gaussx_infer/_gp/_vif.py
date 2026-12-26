"""Predict with a low rank plus neighbours (VIF): the large scale, then what is left.

    Σ̃ = U Uᵀ + R̃,   y = U a + e,   a ~ 𝒩(0, I),   e ~ 𝒩(0, R̃)

The training side is a `gaussx_linalg.VIFFactors`. A new place conditions on its own
neighbours among the readings, in the covariance that the inducing inputs leave over.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, ArrayLike, Float, Int

from gaussx_linalg._builders._vecchia import vecchia_factors
from gaussx_linalg._builders._vif import (
    VIFFactors,
    floored_nugget,
    inducing_remainder,
)


def vif_predict(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    factors: VIFFactors,
    y: Float[Array, " n"],
    new_inputs: Float[Array, "p d"],
    new_neighbors: Int[Array, "p k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> tuple[Float[Array, " p"], Float[Array, " p"]]:
    """Mean and variance of the field at new places, one place at a time.

        μ_* = u_*ᵀ â + b_*ᵀ (y_c − U_c â)
        v_* = d_* + h_*ᵀ C⁻¹ h_*,   h_* = u_* − U_cᵀ b_*

    b_* and d_* are the weights and the leftover variance of the regression on the
    neighbours c in the remainder, and â the posterior mean of the low-rank
    coefficients. Far from every reading b_* vanishes and the low rank alone predicts.
    v_* is the variance of the noise-free value.

    Args:
        kernel: The Gram function that built ``factors``.
        X: Inputs of the readings, in the same order.
        Z: The inducing inputs that built ``factors``.
        factors: The `gaussx_linalg.vif_factors` of the readings.
        y: Readings, with the prior mean taken off.
        new_inputs: Places X* to predict at.
        new_neighbors: Their neighbours among the readings, from
            `gaussx_linalg.vif_neighbors` with ``new_inputs``.
        nugget: The noise variance τ² that built ``factors``.
        jitter: The relative jitter that built ``factors``.
        chunk_size: Places solved at a time. It changes the memory, not the result.

    Returns:
        Tuple ``(mean, variance)``, one entry per place.

    Examples:
        With all readings as neighbours, the exact GP:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_infer, gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X, y = jnp.array([[0.0], [1.0], [3.0]]), jnp.array([1.0, 0.5, -1.0])
        >>> Z, new = jnp.array([[2.0]]), jnp.array([[1.5]])
        >>> c = gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=2, nugget=0.1)
        >>> factors = gaussx_linalg.vif_factors(kernel, X, Z, c, nugget=0.1)
        >>> near = gaussx_linalg.vif_neighbors(
        ...     kernel, X, Z, num_neighbors=3, nugget=0.1, new_inputs=new
        ... )
        >>> mean, variance = gaussx_infer.vif_predict(
        ...     kernel, X, Z, factors, y, new, near, nugget=0.1
        ... )
        >>> gain = jnp.linalg.solve(kernel(X, X) + 0.1 * jnp.eye(3), kernel(X, new))
        >>> bool(jnp.allclose(mean, gain.T @ y, atol=1e-4))
        True
        >>> bool(jnp.allclose(variance, 1.0 - kernel(new, X) @ gain, atol=1e-4))
        True
    """
    remainder = inducing_remainder(kernel, Z, jitter)
    stacked = remainder.stack(new_inputs)
    # the features were computed for the factors already
    readings = jnp.column_stack([X, factors.features])
    # b_* and d_*, in the remainder
    weights, variances = vecchia_factors(
        remainder,
        readings,
        new_neighbors,
        nugget=floored_nugget(kernel, X, nugget, jitter),
        new_inputs=stacked,
        jitter=0.0,
        chunk_size=chunk_size,
    )
    # â = C⁻¹ Uᵀ R̃⁻¹ y
    coefficients = factors.coefficients(y)
    # y − U â, what the low rank misses at the readings
    missed = y - factors.features @ coefficients

    def one(
        row: tuple[
            Float[Array, " M"], Float[Array, " k"], Float[Array, ""], Int[Array, " k"]
        ],
    ) -> tuple[Float[Array, ""], Float[Array, ""]]:
        # weights are zero in the empty slots, whatever row −1 holds
        feature, weight, leftover, neighbors = row
        # μ_* = u_*ᵀ â + b_*ᵀ (y_c − U_c â)
        mean = feature @ coefficients + weight @ missed[neighbors]
        # h_* = u_* − U_cᵀ b_*
        uncertain = feature - weight @ factors.features[neighbors]
        # ‖L_C⁻¹ h_*‖² = h_*ᵀ C⁻¹ h_*
        half = jsl.solve_triangular(factors.capacitance, uncertain, lower=True)
        return mean, leftover + half @ half

    features = stacked[:, X.shape[1] :]
    return jax.lax.map(
        one, (features, weights, variances, new_neighbors), batch_size=chunk_size
    )
