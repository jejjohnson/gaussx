"""Lanczos with full reorthogonalisation that survives a breakdown.

A is a symmetric N × N operator and m ≤ N the Krylov depth. Lanczos builds
an orthonormal basis Q = [q_1, …, q_m] (N × m) and the projection
T = Qᵀ A Q (m × m), whose eigenpairs (θ_j, s_j) give the Ritz pairs
(θ_j, Q s_j) of A.

A breakdown is a residual w_i = (I − Q Qᵀ) A q_i of norm β_i ≈ 0: the space
spanned so far is invariant under A. It happens whenever the start vector
has no component along some eigenvector, which is certain once the depth
exceeds the number of distinct eigenvalues (a grid Laplacian has many
repeated ones). Normalising that residual turns rounding noise into a
vector that is not orthogonal to Q, and the Ritz pairs are wrong (gh-649).
matfree's `tridiag_sym` normalises it, so this module runs its own loop:
on a breakdown it continues from a fresh random vector orthogonalised
against Q, and it forms T as the full projection Qᵀ A Q rather than the
tridiagonal of the recurrence, so the Ritz pairs are exact Rayleigh-Ritz
pairs of span(Q) whatever happened along the way. At m = N, span(Q) is the
whole space and the pairs are exact up to rounding.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from gaussx_linalg._einx import einsum, rearrange, reduce


def lanczos_projection(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    depth: int,
    key: PRNGKeyArray,
    deflate: Float[Array, "N K0"] | None = None,
) -> tuple[Float[Array, "N m"], Float[Array, "m m"], Float[Array, " N"]]:
    """Orthonormal Krylov basis Q and the projection T = Qᵀ A Q of a symmetric A.

        A Q = Q T + R,   Qᵀ Q = I,   Qᵀ R = 0

    Each step orthogonalises A q_i against every column of Q twice
    (classical Gram-Schmidt, repeated). When the residual norm β_i falls
    to rounding level, 16 ε · max_j ‖A q_j‖, the next basis vector is a
    fresh Gaussian vector orthogonalised against Q instead of w_i / β_i.
    The threshold is that of rounding in A q_i, not √ε: a large shift
    c I + B makes β_i small relative to ‖A q_i‖ without making it noise,
    and restarting there would drop the direction that resolves B. A
    residual just above the threshold that is still noise is harmless,
    because the normalised vector is orthogonalised against Q again. With
    an orthonormal ``deflate`` basis D, every vector is also orthogonalised
    against D, so Q spans a subspace of span(D)^⊥.

    Args:
        matvec: The product x ↦ A x of the symmetric operator A.
        start_vector: Nonzero start vector q_1 (any norm).
        depth: Krylov depth m, with 0 ≤ m ≤ N.
        key: PRNG key for the restart vectors.
        deflate: Orthonormal basis D (N × K0) to keep Q orthogonal to, or
            ``None``; then m ≤ N − K0.

    Returns:
        Tuple ``(basis, projection, residual)`` holding Q (N × m),
        T = Qᵀ A Q (m × m, symmetric) and the last residual
        w_m = (I − Q Qᵀ) A q_m (N,).
    """
    basis, hessenberg, residual = _krylov_loop(
        matvec, start_vector, depth, key, deflate
    )
    # T = triu(H) + triu(H, 1)ᵀ: the computed upper triangle of Qᵀ A Q, mirrored
    projection = jnp.triu(hessenberg) + rearrange(jnp.triu(hessenberg, 1), "a b -> b a")
    return basis, projection, residual


def arnoldi_projection(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    depth: int,
    key: PRNGKeyArray,
) -> tuple[Float[Array, "N m"], Float[Array, "m m"], Float[Array, " N"]]:
    """Orthonormal Krylov basis Q and the projection H = Qᵀ A Q of any real A.

        A Q = Q H + w_m e_mᵀ,   Qᵀ Q = I,   Qᵀ w_m = 0

    The loop of `lanczos_projection` without the mirroring, so A need not be
    symmetric and H is upper Hessenberg. A breakdown leaves a zero below the
    diagonal and the loop goes on from a fresh orthogonal vector, so H is
    block upper triangular there and f(H) e₁ stays in the first block.

    Args:
        matvec: The product x ↦ A x.
        start_vector: Start vector q_1 (any norm; zero counts as a breakdown).
        depth: Krylov depth m, with 0 ≤ m ≤ N.
        key: PRNG key for the restart vectors.

    Returns:
        Tuple ``(basis, hessenberg, residual)`` holding Q (N × m), H (m × m)
        and the last residual w_m = (I − Q Qᵀ) A q_m (N,).
    """
    return _krylov_loop(matvec, start_vector, depth, key, None)


def _krylov_loop(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    depth: int,
    key: PRNGKeyArray,
    deflate: Float[Array, "N K0"] | None,
) -> tuple[Float[Array, "N m"], Float[Array, "m m"], Float[Array, " N"]]:
    """The loop `lanczos_projection` and `arnoldi_projection` share.

    Args:
        matvec: The product x ↦ A x.
        start_vector: Start vector q_1.
        depth: Krylov depth m.
        key: PRNG key for the restart vectors.
        deflate: Orthonormal basis to stay orthogonal to, or ``None``.

    Returns:
        Tuple ``(basis, hessenberg, residual)``: Q, the upper Hessenberg
        Qᵀ A Q and the last residual.
    """
    size = start_vector.shape[0]
    dtype = start_vector.dtype
    basis = jnp.zeros((size, depth), dtype=dtype)
    upper = jnp.zeros((depth, depth), dtype=dtype)
    if depth == 0:
        return basis, upper, jnp.zeros_like(start_vector)
    # 16 ε, relative to the largest ‖A q_j‖ seen so far: rounding level
    breakdown_tolerance = jnp.asarray(16 * jnp.finfo(dtype).eps, dtype=dtype)

    def orthogonalise(basis: Array, vector: Array) -> Array:
        # v − D Dᵀ v − Q Qᵀ v, twice
        for _ in range(2):
            if deflate is not None:
                known = einsum(deflate, vector, "n k, n -> k")
                vector = vector - einsum(deflate, known, "n k, k -> n")
            coefficients = einsum(basis, vector, "n m, n -> m")
            vector = vector - einsum(basis, coefficients, "n m, m -> n")
        return vector

    def normalise(vector: Array) -> Array:
        return vector / jnp.linalg.norm(vector)

    def step(index: Array, carry: tuple) -> tuple:
        basis, upper, residual, scale = carry
        # β_i = ‖w_i‖, compared with 16 ε · max_j ‖A q_j‖
        broke_down = jnp.linalg.norm(residual) <= breakdown_tolerance * scale
        fresh = orthogonalise(
            basis, jr.normal(jr.fold_in(key, index), (size,), dtype=dtype)
        )
        candidate = jnp.where(broke_down, fresh, residual)
        # normalise, then orthogonalise again: a small β amplifies rounding
        vector = normalise(orthogonalise(basis, normalise(candidate)))
        basis = basis.at[:, index].set(vector)
        # H_i,i−1 = β_i, and 0 after a breakdown or at i = 0 (where it lands in
        # the last column, which is written later)
        beta = jnp.where(broke_down | (index == 0), 0, vector @ residual)
        upper = upper.at[index, index - 1].set(beta)
        applied = matvec(vector)
        # column i of Qᵀ A Q (rows beyond i are zero)
        upper = upper.at[:, index].set(einsum(basis, applied, "n m, n -> m"))
        scale = jnp.maximum(scale, jnp.linalg.norm(applied))
        return basis, upper, orthogonalise(basis, applied), scale

    init = (basis, upper, start_vector, jnp.zeros((), dtype=dtype))
    basis, upper, residual, _ = jax.lax.fori_loop(0, depth, step, init)
    return basis, upper, residual


def lanczos_eigh(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    depth: int,
    key: PRNGKeyArray,
) -> tuple[Float[Array, " m"], Float[Array, "N m"]]:
    """Ritz pairs of a symmetric A from a depth-m Lanczos basis, ascending.

        T s_j = θ_j s_j,   u_j = Q s_j

    Args:
        matvec: The product x ↦ A x of the symmetric operator A.
        start_vector: Nonzero start vector (any norm).
        depth: Krylov depth m, with 0 ≤ m ≤ N.
        key: PRNG key for the restart vectors.

    Returns:
        Tuple ``(ritz_values, ritz_vectors)`` holding θ (m,), ascending, and
        U = Q S (N × m), orthonormal.
    """
    basis, projection, _ = lanczos_projection(matvec, start_vector, depth, key)
    ritz_values, small_vectors = jnp.linalg.eigh(projection)
    if depth == 0:
        # einx rejects a zero-length axis; Q S is the empty N × 0 basis
        return ritz_values, basis
    # U = Q S
    return ritz_values, einsum(basis, small_vectors, "n m, m k -> n k")


def oversampled_depths(
    count: int, capacity: int, oversample: int | None, max_oversample: int | None
) -> tuple[int, ...]:
    """Krylov depths K + p, K + 2p, … for the residual-checked restarts.

        m_k = min(N', K + 2ᵏ p),   k = 0, 1, …, while 2ᵏ p < p_max

    Args:
        count: Number of eigenpairs K.
        capacity: Largest useful depth N' (N, or N − K0 after deflation).
        oversample: First extra depth p; ``None`` gives max(K + 1, 20), so
            the first depth is max(2K + 1, K + 20) as in `eigh_generalized`.
        max_oversample: Largest extra depth p_max a restart tries; ``None``
            or ``max_oversample <= oversample`` means one run.

    Returns:
        The increasing depths, at least one, each at most N'.

    Raises:
        ValueError: If ``oversample`` or ``max_oversample`` is negative.
    """
    extra = max(count + 1, 20) if oversample is None else oversample
    if extra < 0:
        raise ValueError(f"oversample must be >= 0, got {oversample}.")
    if max_oversample is not None and max_oversample < 0:
        raise ValueError(f"max_oversample must be >= 0, got {max_oversample}.")
    limit = extra if max_oversample is None else max(extra, max_oversample)
    depths = [min(capacity, count + extra)]
    while extra < limit and depths[-1] < capacity:
        extra = min(2 * extra, limit) if extra > 0 else limit
        depths.append(min(capacity, count + extra))
    return tuple(depths)


def partial_eigh(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    count: int,
    depths: tuple[int, ...],
    key: PRNGKeyArray,
    *,
    which: str,
    rtol: Float[Array, ""] | float,
    deflate: Float[Array, "N K0"] | None = None,
) -> tuple[Float[Array, " K"], Float[Array, "N K"], Array, Float[Array, " K"], Array]:
    """The K largest or smallest eigenpairs of a symmetric A, residual-checked.

        A u_j ≈ θ_j u_j,   r_j = ‖A u_j − θ_j u_j‖₂ ≤ rtol · max |θ|

    Runs Lanczos at the first depth, and while any residual fails the check,
    again at the next depth. With one depth there is no loop, so reverse-mode
    gradients flow; with several, the restarts run in a ``while_loop``, which
    supports forward-mode only.

    Args:
        matvec: The product x ↦ A x of the symmetric operator A.
        start_vector: Nonzero start vector (any norm).
        count: Number of eigenpairs K, at most the first depth.
        depths: Increasing Krylov depths, from `oversampled_depths`.
        key: PRNG key for the Lanczos restart vectors.
        which: ``"largest"`` (descending) or ``"smallest"`` (ascending).
        rtol: Relative residual tolerance; ‖A‖₂ is estimated by max |θ|.
        deflate: Orthonormal basis D of known eigenvectors to exclude, or
            ``None``.

    Returns:
        Tuple ``(eigenvalues, eigenvectors, depth, residual_norms,
        converged)``: θ (K,), U (N × K) orthonormal, the depth used, r (K,)
        and whether every r_j passed.
    """

    if count == 0:
        # einx rejects a zero-length axis; nothing to compute for K = 0
        dtype = start_vector.dtype
        return (
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((start_vector.shape[0], 0), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.zeros((0,), dtype=dtype),
            jnp.asarray(True),
        )

    def attempt(depth: int) -> tuple:
        basis, projection, _ = lanczos_projection(
            matvec, start_vector, depth, key, deflate
        )
        ritz_values, small_vectors = jnp.linalg.eigh(projection)
        if which == "largest":
            # the K largest, descending
            ritz_values, small_vectors = ritz_values[::-1], small_vectors[:, ::-1]
        eigenvalues = ritz_values[:count]
        # U = Q S_:,1:K
        eigenvectors = einsum(basis, small_vectors[:, :count], "n m, m k -> n k")
        # A U, one product per pair
        applied = jax.vmap(matvec, in_axes=1, out_axes=1)(eigenvectors)
        residual_norms = pair_residuals(applied, eigenvectors, eigenvalues)
        # ‖A‖₂ ≈ max |θ|
        scale = jnp.max(jnp.abs(ritz_values))
        converged = jnp.all(residual_norms <= rtol * scale)
        depth_used = jnp.asarray(depth, dtype=jnp.int32)
        return eigenvalues, eigenvectors, depth_used, residual_norms, converged

    return with_restarts(attempt, depths)


def pair_residuals(
    applied: Float[Array, "N K"],
    vectors: Float[Array, "N K"],
    values: Float[Array, " K"],
) -> Float[Array, " K"]:
    """Residual norms ‖y_j − θ_j x_j‖₂ of K computed pairs.

    Args:
        applied: The products y_j, one per column.
        vectors: The vectors x_j they should be multiples of.
        values: The multiples θ_j.

    Returns:
        The K norms.
    """
    # y_j − θ_j x_j
    residual = applied - einx.multiply("n k, k -> n k", vectors, values)
    return jnp.sqrt(reduce(residual**2, "n k -> k", "sum"))


def with_restarts(attempt: Callable[[int], tuple], depths: tuple[int, ...]) -> tuple:
    """Run ``attempt`` at the first depth, and deeper while it has not converged.

    With one depth there is no loop, so reverse-mode gradients flow; with
    several, the restarts run in a ``while_loop``, which supports
    forward-mode only.

    Args:
        attempt: Takes a depth and returns a tuple of arrays, whose last
            entry says whether the run converged.
        depths: Increasing depths, from `oversampled_depths`.

    Returns:
        The tuple of the first run that converged, or of the last one.
    """
    if len(depths) == 1:
        return attempt(depths[0])
    branches = [ft.partial(attempt, depth) for depth in depths]

    def unfinished(state: tuple) -> Array:
        index, result = state
        return jnp.logical_and(~result[-1], index < len(depths) - 1)

    def restart(state: tuple) -> tuple:
        index, _ = state
        return index + 1, jax.lax.switch(index + 1, branches)

    _, result = jax.lax.while_loop(unfinished, restart, (0, branches[0]()))
    return result
