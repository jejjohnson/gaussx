"""Vecchia approximation: a Gaussian where each point depends on a few earlier ones.

    p(x) ≈ ∏_i p(x_i | x_{c(i)}),   c(i) ⊂ {1, …, i − 1},   |c(i)| ≤ k

Each factor is a regression of x_i on its conditioning set, with weights a_i and
leftover variance d_i, so

    Λ = (I − A)ᵀ D⁻¹ (I − A),   log det Λ = −∑_i log d_i

with A strictly lower triangular and at most k entries per row. The conditioning sets
come from `gaussx_linalg.vecchia_neighbors`.
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, ArrayLike, Float, Int

from gaussx_linalg._builders._temporal import _as_float
from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._linalg._kernel_diagonal import kernel_diagonal
from gaussx_linalg._operators._sparse import SparseOperator


def _gather(
    values: Float[Array, " n"], neighbors: Int[Array, "*rows k"]
) -> Float[Array, "*rows k"]:
    """The values at the neighbours, zero where a row is padded with −1.

    Args:
        values: One value per point.
        neighbors: Indices into ``values``.

    Returns:
        ``values[neighbors]``, masked.
    """
    return jnp.where(neighbors >= 0, values[neighbors], 0.0)


def vecchia_factors(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    neighbors: Int[Array, "rows k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    new_inputs: Float[Array, "rows d"] | None = None,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> tuple[Float[Array, "rows k"], Float[Array, " rows"]]:
    """Regress each point on its conditioning set: weights a_i and variances d_i.

        a_i = Σ_cc⁻¹ Σ_ci,   d_i = Σ_ii − Σ_ic a_i,   Σ = K_XX + diag(τ²),   c = c(i)

    These are the entries of A and D in Λ = (I − A)ᵀ D⁻¹ (I − A). A log-density needs
    nothing else (see `vecchia_whiten`). O(n k³) time and O(n k) memory: each chunk is
    recomputed in the backward pass rather than stored.

    With ``new_inputs`` the regression is a prediction: aᵢᵀ y_c is the mean at a new
    place x*_i given its neighbours among the points, and d_i the variance of the
    noise-free value there.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        neighbors: Conditioning sets from `vecchia_neighbors`; −1 marks an empty slot,
            anywhere in a row.
        nugget: Noise variance τ² on the diagonal of Σ, a scalar or one per point.
        new_inputs: Places X* to predict at, one per row of ``neighbors``.
        jitter: Relative jitter β: β max_j k(x_j, x_j) is added to the diagonal of Σ.
            ``None`` takes 100 times the machine precision of the kernel's dtype. A
            kernel that is a small difference of large terms carries larger rounding
            errors: give it a ``nugget`` of that size.
        chunk_size: Rows solved at a time. It changes the memory, not the result.

    Returns:
        Tuple ``(weights, variances)``: a_i per row, zero in the empty slots, and d_i.

    Examples:
        An exponential kernel on a line is Markov: one neighbour is exact.

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [1.0], [3.0]])
        >>> c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=1)
        >>> weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c)
        >>> [round(float(a), 3) for a in weights[:, 0]]  # 0, e⁻¹, e⁻²
        [0.0, 0.368, 0.135]
        >>> [round(float(d), 3) for d in variances]  # 1, 1 − e⁻², 1 − e⁻⁴
        [1.0, 0.865, 0.982]
    """
    X = _as_float(X)
    variances = kernel_diagonal(kernel, X)
    if jitter is None:
        jitter = 100.0 * float(jnp.finfo(variances.dtype).eps)
    # β max_j k(x_j, x_j): one size for all points, since rounding in a kernel that
    # is a difference does not shrink where its variance does
    floor = jitter * jnp.max(variances)
    # τ²_i + floor, what the diagonal of Σ holds besides the kernel
    extra = jnp.full_like(variances, nugget + floor)
    if new_inputs is None:
        rows, row_variances = X, variances + extra
    else:
        rows = new_inputs
        row_variances = kernel_diagonal(kernel, new_inputs) + floor
    if neighbors.shape[1] == 0:
        return jnp.zeros(neighbors.shape, dtype=variances.dtype), row_variances

    def regress(
        row: tuple[Float[Array, " d"], Float[Array, ""], Int[Array, " k"]],
    ) -> tuple[Float[Array, " k"], Float[Array, ""]]:
        point, variance, conditioning = row
        used = conditioning >= 0
        X_c = X[conditioning]
        # Σ_cc, with the identity in the empty slots
        both_used = einx.logical_and("i, j -> i j", used, used)
        block = jnp.where(both_used, kernel(X_c, X_c), 0.0)
        block = block + jnp.diag(jnp.where(used, extra[conditioning], 1.0))
        # Σ_ci
        cross = jnp.where(used, kernel(rearrange(point, "d -> 1 d"), X_c)[0], 0.0)
        # Σ_cc = L Lᵀ
        factor = jnp.linalg.cholesky(block)
        # u = L⁻¹ Σ_ci
        half = jsl.solve_triangular(factor, cross, lower=True)
        # a = L⁻ᵀ u,   d = Σ_ii − uᵀ u
        weights = jsl.solve_triangular(factor, half, lower=True, trans="T")
        # d is at least the smallest eigenvalue of Σ, so below the floor it is rounding
        return weights, jnp.maximum(variance - einsum(half, half, "k, k ->"), floor)

    # the k × k blocks of all rows would take O(n k²) memory in the backward pass
    return jax.lax.map(
        jax.checkpoint(regress), (rows, row_variances, neighbors), batch_size=chunk_size
    )


def vecchia_whiten(
    weights: Float[Array, "n k"],
    variances: Float[Array, " n"],
    neighbors: Int[Array, "n k"],
    values: Float[Array, " n"],
) -> Float[Array, " n"]:
    """Whiten a vector: z = D^{−1/2} (I − A) x, standard normal if x ~ 𝒩(0, Λ⁻¹).

        xᵀ Λ x = ‖z‖²,   log p(x) = −½ (‖z‖² + ∑_i log d_i + n log 2π)

    One gather and one sum per point, O(n k), with no matrix.

    Args:
        weights: Weights a_i from `vecchia_factors`.
        variances: Leftover variances d_i from `vecchia_factors`.
        neighbors: The conditioning sets that gave them.
        values: The vector x, in the order of the approximation.

    Returns:
        The whitened vector z.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> weights = jnp.array([[0.0], [0.5]])
        >>> variances = jnp.array([1.0, 4.0])
        >>> c = jnp.array([[-1], [0]])
        >>> x = jnp.array([2.0, 5.0])  # (5 − 0.5 · 2) / 2 = 2
        >>> gaussx_linalg.vecchia_whiten(weights, variances, c, x).tolist()
        [2.0, 2.0]
    """
    # μ_i = a_iᵀ x_{c(i)}
    predicted = jax.vmap(jnp.dot)(weights, _gather(values, neighbors))
    # z_i = (x_i − μ_i) / √d_i
    return (values - predicted) / jnp.sqrt(variances)


def vecchia_unwhiten(
    weights: Float[Array, "n k"],
    variances: Float[Array, " n"],
    neighbors: Int[Array, "n k"],
    whitened: Float[Array, " m"],
    *,
    given: Float[Array, " n-m"] | None = None,
) -> Float[Array, " n"]:
    """Solve (I − A) x = D^{1/2} z: a draw from 𝒩(0, Λ⁻¹) when z ~ 𝒩(0, I).

        x_i = a_iᵀ x_{c(i)} + √d_i z_i,   i = 1, …, n

    With ``given``, the first values are fixed and only the rest is solved for: a draw
    of the rest conditional on them, or its conditional mean for z = 0. Put the
    readings first and the places of a map after them to draw whole maps. The
    recursion is sequential: n steps of O(k).

    Args:
        weights: Weights a_i from `vecchia_factors`.
        variances: Leftover variances d_i from `vecchia_factors`.
        neighbors: The conditioning sets that gave them.
        whitened: The vector z, one entry per value to solve for.
        given: Known values of the first n − m points.

    Returns:
        All n values, the given ones included.

    Raises:
        ValueError: If ``given`` and ``whitened`` do not add up to n values.

    Examples:
        The inverse of `vecchia_whiten`:

        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> weights = jnp.array([[0.0], [0.5]])
        >>> variances = jnp.array([1.0, 4.0])
        >>> c = jnp.array([[-1], [0]])
        >>> z = jnp.array([2.0, 2.0])
        >>> gaussx_linalg.vecchia_unwhiten(weights, variances, c, z).tolist()
        [2.0, 5.0]

        The mean of the second value, given the first:

        >>> gaussx_linalg.vecchia_unwhiten(
        ...     weights, variances, c, jnp.zeros(1), given=jnp.array([2.0])
        ... ).tolist()
        [2.0, 1.0]
    """
    known = whitened[:0] if given is None else given
    n, start = weights.shape[0], known.shape[0]
    if start + whitened.shape[0] != n:
        raise ValueError(
            f"given and whitened must hold {n} values together, got {start} and "
            f"{whitened.shape[0]}."
        )
    # √d_i z_i
    innovations = jnp.sqrt(variances[start:]) * whitened

    def step(
        values: Float[Array, " n"],
        row: tuple[
            Int[Array, ""], Float[Array, " k"], Int[Array, " k"], Float[Array, ""]
        ],
    ) -> tuple[Float[Array, " n"], None]:
        i, weight, conditioning, innovation = row
        # x_i = a_iᵀ x_{c(i)} + √d_i z_i
        value = weight @ _gather(values, conditioning) + innovation
        return values.at[i].set(value), None

    initial = jnp.concatenate([known, jnp.zeros_like(innovations)])
    rows = (jnp.arange(start, n), weights[start:], neighbors[start:], innovations)
    values, _ = jax.lax.scan(step, initial, rows)
    return values


def vecchia_precision(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    neighbors: Int[ArrayLike, "n k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> SparseOperator:
    """Vecchia precision Λ = (I − A)ᵀ D⁻¹ (I − A) ≈ (K_XX + diag(τ²))⁻¹.

        [Λ]_pq = ∑_i [I − A]_ip [I − A]_iq / d_i

    Two points share an entry when one conditions on the other, or when a later point
    conditions on both. Λ is exact when every point conditions on all earlier ones
    (Vecchia, 1988). Assembling it takes O(n k²) memory; for a log-density or a
    draw alone, `vecchia_factors` with `vecchia_whiten` or `vecchia_unwhiten` takes
    O(n k).

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        neighbors: Conditioning sets from `vecchia_neighbors`. They fix the
            sparsity pattern, so they must be concrete; the kernel's settings may be
            traced.
        nugget: Noise variance τ² on the diagonal of Σ, a scalar or one per point.
        jitter: Relative jitter, as in `vecchia_factors`.
        chunk_size: Rows solved at a time, as in `vecchia_factors`.

    Returns:
        Λ as a positive semidefinite `SparseOperator`. Its log-determinant is
        −∑_i log d_i.

    Raises:
        TypeError: If ``neighbors`` is traced.

    Examples:
        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [1.0], [3.0]])
        >>> c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=1)
        >>> Q = gaussx_linalg.vecchia_precision(kernel, X, c)
        >>> bool(jnp.allclose(Q.mv(kernel(X, X)[0]), jnp.array([1.0, 0, 0]), atol=1e-4))
        True
    """
    if isinstance(neighbors, Tracer):
        raise TypeError(
            "neighbors fix the sparsity pattern of the precision, so they must be "
            "concrete: call vecchia_neighbors outside jit, grad and vmap."
        )
    neighbors = np.asarray(neighbors)
    n, k = neighbors.shape
    weights, variances = vecchia_factors(
        kernel,
        X,
        jnp.asarray(neighbors),
        nugget=nugget,
        jitter=jitter,
        chunk_size=chunk_size,
    )
    # row i of I − A holds 1 in column i and −a_i in the columns c(i)
    columns = np.column_stack([np.arange(n), neighbors])
    entries = jnp.column_stack([jnp.ones(n, weights.dtype), -weights])
    # each unordered pair of a row's entries once: (p, q) and (q, p) are one entry of Λ.
    # `SparseOperator.congruence` gives the same, but lists twice the pairs and keeps
    # them in a cache: about 100 million for 100,000 points and k = 30.
    left, right = np.tril_indices(k + 1)
    rows, cols = columns[:, left], columns[:, right]
    kept = np.nonzero((rows >= 0) & (cols >= 0))
    # [I − A]_ip [I − A]_iq / d_i
    products = einx.divide(
        "n pair, n -> n pair", entries[:, left] * entries[:, right], variances
    )
    return SparseOperator.from_coo(
        rows[kept],
        cols[kept],
        products[kept],
        (n, n),
        symmetric=True,
        tags=lx.positive_semidefinite_tag,
    )
