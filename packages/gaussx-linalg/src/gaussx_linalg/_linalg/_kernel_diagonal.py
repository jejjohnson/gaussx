"""The diagonal of a Gram matrix, without forming the matrix."""

from __future__ import annotations

from collections.abc import Callable

import jax
from jaxtyping import Array, Float

from gaussx_linalg._einx import rearrange


def kernel_diagonal(
    kernel: Callable[[Array, Array], Array],
    inputs: Float[Array, "n d"],
) -> Float[Array, " n"]:
    """diag(K_XX) = [k(x_n, x_n)]_n, without forming K_XX.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        inputs: Inputs X, one row per point.

    Returns:
        The prior variances k(x_n, x_n).
    """

    def variance(point: Float[Array, " d"]) -> Float[Array, ""]:
        row = rearrange(point, "d -> 1 d")
        # k(x_n, x_n)
        return kernel(row, row)[0, 0]

    return jax.vmap(variance)(inputs)
