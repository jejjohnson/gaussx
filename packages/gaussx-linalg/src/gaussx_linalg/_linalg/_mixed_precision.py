"""Squared Euclidean distances ‖x_n − x′_m‖² that stay accurate far from 0.

X holds N points x_n as rows and X′ holds M points x′_m, each of length D;
c = (x_1 + x′_1) / 2 is the midpoint of their first rows.
"""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum, reduce


# Up to this many dimensions the coordinates are subtracted directly. Each
# dimension costs one more pass over the (N, M) result, and one more (N, M)
# residual in reverse mode; 4 covers time, space (x, y, z) and space-time.
_MAX_DIRECT_DIM = 4


def stable_squared_distances(
    X: Float[Array, "N D"],
    Z: Float[Array, "M D"],
    *,
    compute_dtype: DTypeLike | None = None,
    accumulate_dtype: DTypeLike | None = None,
) -> Float[Array, "N M"]:
    """Squared Euclidean distances between two point sets, accurate far from 0.

        d²_nm = ‖x_n − x′_m‖² = Σ_d (x_nd − x′_md)²                        (D ≤ 4)
              = ‖x_n − c‖² + ‖x′_m − c‖² − 2 (x_n − c)ᵀ (x′_m − c)         (D > 4)

    The plain expansion ‖x‖² + ‖x′‖² − 2 xᵀ x′ cancels catastrophically when
    the points sit far from the origin relative to their separation (dates in
    years, projected coordinates in metres), giving distances that are lost
    in round-off and kernels that are not positive semi-definite.

    **In at most four dimensions** the coordinates are subtracted directly,
    one dimension at a time. Every distance is then accurate to a few units
    of round-off *relative to itself*, wherever the points are and however
    far they spread, in any dtype. No ``(N, M, D)`` array is built. The same
    holds in any dimension when one of the sets is a single point.

    **In more dimensions** the expansion is a matrix product and much faster,
    so it stays, with two measures that keep it accurate:

    1. Both sets are centred on c, the midpoint of their first rows.
       Distances do not change under translation, and centring removes the
       large shared offset. Any point among the data does that; this one
       costs nothing when a kernel is called block by block, swapping X and
       X′ leaves it unchanged, and outliers elsewhere cannot drag it away.
    2. The norms, the cross term and the subtraction all run in
       ``accumulate_dtype``. Widening only the subtraction would not help:
       the digits are already lost in the rounded norms and cross term.

    What is left there is an error of about
    ``eps * (‖x_n − c‖² + ‖x′_m − c‖²)``, so a separation that is tiny
    compared with the spread of the points can still be lost.

    The derivatives are those of the exact squared distance, 2 (x_n − x′_m)
    and 2 I, also between coincident points.

    Args:
        X: First point set X, rows x_n.
        Z: Second point set X′, rows x′_m.
        compute_dtype: Dtype the inputs are cast to and the result has.
            ``None`` (the default) keeps the dtype of the inputs.
        accumulate_dtype: Dtype for the centred norms, cross term and
            subtraction when D > 4; the direct sum does not need it.
            ``None`` (the default) means the widest float JAX has enabled:
            float64 with x64, float32 without.

    Returns:
        The squared distances d²_nm, non-negative, in ``compute_dtype``.

    Raises:
        ValueError: If X and X′ have a different number of columns.
        ValueError: If ``accumulate_dtype`` is explicitly requested but not
            available, e.g. float64 while ``jax_enable_x64`` is off. JAX
            would otherwise truncate it to float32 with only a warning.

    Examples:
        Two points against three, far from the origin:

        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> X = 1e4 + jnp.array([[0.0, 0.0], [1.0, 0.0]])
        >>> Z = 1e4 + jnp.array([[0.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        >>> distances = gaussx_linalg.stable_squared_distances(X, Z)
        >>> distances.shape
        (2, 3)
        >>> bool(jnp.allclose(distances, jnp.array([[0, 4, 2], [1, 5, 1]])))
        True
    """
    if X.shape[1] != Z.shape[1]:
        raise ValueError(
            "X and Z must have the same number of columns, got shapes "
            f"{X.shape} and {Z.shape}."
        )
    if compute_dtype is None:
        # The Python float is weak: it lifts integers and changes no float.
        compute_dtype = jnp.result_type(X, Z, float)
    if accumulate_dtype is None:
        accumulate_dtype = jax.dtypes.canonicalize_dtype(jnp.float64)
    elif jax.dtypes.canonicalize_dtype(accumulate_dtype) != jnp.dtype(accumulate_dtype):
        raise ValueError(
            f"accumulate_dtype={jnp.dtype(accumulate_dtype)} is not available "
            "(is jax_enable_x64 off?). Pass accumulate_dtype=None to use the "
            "widest available float."
        )

    points = X.astype(compute_dtype)
    other_points = Z.astype(compute_dtype)
    if points.shape[1] <= _MAX_DIRECT_DIM:
        return _direct(points, other_points)
    if min(points.shape[0], other_points.shape[0]) == 1:
        # One row against many (a kernel mapped over its rows) has no matrix
        # product to gain from; its differences are no larger than the inputs.
        gaps = einx.subtract(
            "sample feature, other feature -> sample other feature",
            points,
            other_points,
        )
        return reduce(gaps**2, "sample other feature -> sample other", "sum")
    return _expanded(points, other_points, accumulate_dtype).astype(compute_dtype)


def _direct(
    points: Float[Array, "N D"], other_points: Float[Array, "M D"]
) -> Float[Array, "N M"]:
    """Sum of squared differences Σ_d (x_nd − x′_md)², one dimension at a time."""
    squared_distances = jnp.zeros(
        (points.shape[0], other_points.shape[0]), points.dtype
    )
    for d in range(points.shape[1]):
        # x_nd − x′_md
        gap = einx.subtract(
            "sample, other -> sample other", points[:, d], other_points[:, d]
        )
        squared_distances = squared_distances + gap**2
    return squared_distances


def _expanded(
    points: Float[Array, "N D"],
    other_points: Float[Array, "M D"],
    accumulate_dtype: DTypeLike,
) -> Float[Array, "N M"]:
    """The centred expansion ‖x − c‖² + ‖x′ − c‖² − 2 (x − c)ᵀ (x′ − c)."""
    # --- centre, then widen ---
    # c = (x_1 + x′_1) / 2, or 0 where that is not finite, so that a missing
    # first point does not spread to the others. No derivative flows through
    # it, because the distances do not depend on it.
    centre = jax.lax.stop_gradient(0.5 * points[0] + 0.5 * other_points[0])
    centre = jnp.where(jnp.isfinite(centre), centre, jnp.zeros_like(centre))
    # x_n − c
    centred = einx.subtract("sample feature, feature -> sample feature", points, centre)
    centred = centred.astype(accumulate_dtype)
    # x′_m − c
    other_centred = einx.subtract(
        "other feature, feature -> other feature", other_points, centre
    )
    other_centred = other_centred.astype(accumulate_dtype)

    # --- expand the squared distance ---
    # ‖x_n − c‖²
    squared_norms = reduce(centred**2, "sample feature -> sample", "sum")
    # ‖x′_m − c‖²
    other_squared_norms = reduce(other_centred**2, "other feature -> other", "sum")
    # (x_n − c)ᵀ (x′_m − c)
    cross = einsum(
        centred, other_centred, "sample feature, other feature -> sample other"
    )
    # ‖x_n − c‖² + ‖x′_m − c‖²
    norm_sum = einx.add(
        "sample, other -> sample other", squared_norms, other_squared_norms
    )
    # d²_nm = ‖x_n − c‖² + ‖x′_m − c‖² − 2 (x_n − c)ᵀ (x′_m − c)
    squared_distances = norm_sum - 2.0 * cross

    # Round-off can still leave tiny negatives. Clamp the value only: the
    # derivative of max(·, 0) is halved by its tie at coincident points.
    clamped = jnp.maximum(squared_distances, 0.0)
    return squared_distances + jax.lax.stop_gradient(clamped - squared_distances)
