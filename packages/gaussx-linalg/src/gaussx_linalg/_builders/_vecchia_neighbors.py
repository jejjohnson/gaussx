"""Orderings and conditioning sets of a Vecchia approximation.

A Vecchia approximation lets each point depend on a few earlier ones. This module
chooses the order (`maximin_ordering`) and the earlier points
(`vecchia_neighbors`); `_vecchia` turns them into a factor and a precision.
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Int

from gaussx_linalg._builders._temporal import _as_float
from gaussx_linalg._einx import rearrange, reduce
from gaussx_linalg._linalg._kernel_diagonal import kernel_diagonal


def correlation_distance(
    covariance: Float[Array, "a b"],
    left_variances: Float[Array, " a"],
    right_variances: Float[Array, " b"],
) -> Float[Array, "a b"]:
    """Pairwise correlation distance d_c, small for strongly dependent points.

        d_c(i, j) = √(1 − |Σ_ij| / √(Σ_ii Σ_jj))   ∈ [0, 1]

    Unlike a distance between inputs, d_c needs no length scales and no
    stationarity: it reads both from the covariance (Kang & Katzfuss, 2023). A pair
    with a variance of zero is independent, at distance 1. The slope is infinite at
    d_c = 0, so do not differentiate through it.

    Args:
        covariance: Cross-covariance Σ_ij between points i and points j.
        left_variances: Variances Σ_ii of the points i.
        right_variances: Variances Σ_jj of the points j.

    Returns:
        The distances, clipped to [0, 1] against rounding.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> S = jnp.array([[4.0, 3.0], [3.0, 9.0]])
        >>> d = gaussx_linalg.correlation_distance(S, jnp.diag(S), jnp.diag(S))
        >>> [[round(float(entry), 4) for entry in row] for row in d]
        [[0.0, 0.7071], [0.7071, 0.0]]
    """
    # √(Σ_ii Σ_jj)
    scale = einx.multiply(
        "a, b -> a b", jnp.sqrt(left_variances), jnp.sqrt(right_variances)
    )
    positive = scale > 0
    # |ρ_ij| = |Σ_ij| / √(Σ_ii Σ_jj), and 0 where a variance vanishes
    correlation = jnp.where(
        positive, jnp.abs(covariance) / jnp.where(positive, scale, 1.0), 0.0
    )
    # d_c = √(1 − |ρ_ij|)
    return jnp.sqrt(jnp.clip(1.0 - correlation, 0.0, 1.0))


def maximin_ordering(X: Float[Array, "n d"]) -> Int[Array, " n"]:
    """Order points from coarse to fine: each next one is farthest from the earlier.

        π_1 = argmin_i ‖x_i − x̄‖,   π_k = argmax_i min_{l < k} ‖x_i − x_{π_l}‖

    A Vecchia approximation conditions each point on earlier ones only, so its
    accuracy depends on the order. In this one the first points cover the whole
    domain and the later ones fill the gaps, so near and far points are both on offer
    (Guinness, 2018); it is far more accurate than sorting along a coordinate.

    The distance is Euclidean, so divide each column of ``X`` by its length scale
    first. O(n² d) time, n sequential steps, and O(n d) memory.

    Args:
        X: Inputs, one row per point, in units where one length scale fits all columns.

    Returns:
        The permutation π: ``X[maximin_ordering(X)]`` is in order. Ties go to the
        lower index.

    Examples:
        The middle, the two ends, then the gaps:

        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> X = jnp.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
        >>> gaussx_linalg.maximin_ordering(X).tolist()
        [2, 0, 4, 1, 3]
    """
    X = _as_float(X)

    def squared_distances(point: Float[Array, " d"]) -> Float[Array, " n"]:
        # ‖x_i − x‖²
        return reduce(einx.subtract("n d, d -> n d", X, point) ** 2, "n d -> n", "sum")

    def step(
        carry: tuple[Float[Array, " n"], Int[Array, ""]], _: None
    ) -> tuple[tuple[Float[Array, " n"], Int[Array, ""]], Int[Array, ""]]:
        gaps, chosen = carry
        # gap_i = min_{l ≤ k} ‖x_i − x_{π_l}‖²; −∞ for a point already in the order
        gaps = jnp.minimum(gaps, squared_distances(X[chosen])).at[chosen].set(-jnp.inf)
        return (gaps, jnp.argmax(gaps)), chosen

    first = jnp.argmin(squared_distances(reduce(X, "n d -> d", "mean")))
    unbounded = jnp.full(X.shape[0], jnp.inf, dtype=X.dtype)
    _, order = jax.lax.scan(step, (unbounded, first), None, length=X.shape[0])
    return order


def vecchia_neighbors(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    *,
    num_neighbors: int,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    new_inputs: Float[Array, "p d"] | None = None,
    chunk_size: int = 256,
) -> Int[Array, "rows k"]:
    """Conditioning sets c(i): the k earlier points most correlated with point i.

        c(i) = the k indices j < i with the smallest d_c(i, j),   Σ = K_XX + diag(τ²)

    with d_c the `correlation_distance` of Σ. The kernel is any callable that returns
    a Gram matrix. It need not be stationary, so the covariance left over by a
    low-rank approximation works too (without noise, see `vecchia_factors` on jitter).
    Every pair is evaluated, chunk by chunk:
    O(n²) kernel evaluations and O(n · chunk_size) memory.

    The result is an integer array, so no gradient flows through the choice. Choose the
    sets once, outside the function you differentiate, and again after the
    kernel's settings have moved a lot.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation (see
            `maximin_ordering`).
        num_neighbors: Size k of a conditioning set, at most n − 1, or n with
            ``new_inputs``. Zero gives independent points.
        nugget: Noise variance τ² on the diagonal of Σ, a scalar or one per point.
        new_inputs: Places X* to predict at. Row i then holds the k points of all of
            ``X`` closest to x*_i.
        chunk_size: Rows searched at a time. It changes the memory, not the result.

    Returns:
        The indices, closest first. A row with fewer than k earlier points ends in −1.

    Raises:
        ValueError: If ``num_neighbors`` is negative or larger than the number of
            points on offer.

    Examples:
        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [3.0], [1.0], [2.5]])
        >>> gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=2).tolist()
        [[-1, -1], [0, -1], [0, 1], [1, 2]]

        The neighbours of a new place, among all points:

        >>> new = jnp.array([[2.2]])
        >>> gaussx_linalg.vecchia_neighbors(
        ...     kernel, X, num_neighbors=2, new_inputs=new
        ... ).tolist()
        [[3, 1]]
    """
    n = X.shape[0]
    rows = X if new_inputs is None else new_inputs
    available = n - 1 if new_inputs is None else n
    if not 0 <= num_neighbors <= max(available, 0):
        raise ValueError(
            f"num_neighbors must be between 0 and {max(available, 0)} for {n} points, "
            f"got {num_neighbors}."
        )
    if num_neighbors == 0:
        return jnp.zeros((rows.shape[0], 0), dtype=jnp.int32)
    index = jnp.arange(n)
    # Σ_jj = k(x_j, x_j) + τ²_j
    variances = kernel_diagonal(kernel, X) + nugget
    # a new place's own variance is the same for its whole row; without noise
    row_variances = variances if new_inputs is None else kernel_diagonal(kernel, rows)

    def nearest(
        row: tuple[Int[Array, ""], Float[Array, " d"], Float[Array, ""]],
    ) -> Int[Array, " k"]:
        i, point, variance = row
        distance = correlation_distance(
            kernel(rearrange(point, "d -> 1 d"), X),
            jnp.atleast_1d(variance),
            variances,
        )[0]
        if new_inputs is None:
            # only earlier points, j < i
            distance = jnp.where(index < i, distance, jnp.inf)
        # XLA sorts the whole row in float64, about 100 times slower on a CPU
        negated, neighbors = jax.lax.top_k(-distance.astype(jnp.float32), num_neighbors)
        return jnp.where(jnp.isfinite(negated), neighbors, -1)

    return jax.lax.map(
        nearest,
        (jnp.arange(rows.shape[0]), rows, row_variances),
        batch_size=chunk_size,
    )
