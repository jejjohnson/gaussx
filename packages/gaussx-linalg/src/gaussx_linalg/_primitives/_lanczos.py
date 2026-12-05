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

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from gaussx_linalg._einx import einsum, rearrange


def lanczos_projection(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    start_vector: Float[Array, " N"],
    depth: int,
    key: PRNGKeyArray,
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
    because the normalised vector is orthogonalised against Q again.

    Args:
        matvec: The product x ↦ A x of the symmetric operator A.
        start_vector: Nonzero start vector q_1 (any norm).
        depth: Krylov depth m, with 0 ≤ m ≤ N.
        key: PRNG key for the restart vectors.

    Returns:
        Tuple ``(basis, projection, residual)`` holding Q (N × m),
        T = Qᵀ A Q (m × m, symmetric) and the last residual
        w_m = (I − Q Qᵀ) A q_m (N,).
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
        # v − Q Qᵀ v, twice
        for _ in range(2):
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
        applied = matvec(vector)
        # column i of Qᵀ A Q (rows beyond i are zero)
        upper = upper.at[:, index].set(einsum(basis, applied, "n m, n -> m"))
        scale = jnp.maximum(scale, jnp.linalg.norm(applied))
        return basis, upper, orthogonalise(basis, applied), scale

    init = (basis, upper, start_vector, jnp.zeros((), dtype=dtype))
    basis, upper, residual, _ = jax.lax.fori_loop(0, depth, step, init)
    # T = triu(H) + triu(H, 1)ᵀ: the computed upper triangle of Qᵀ A Q, mirrored
    projection = jnp.triu(upper) + rearrange(jnp.triu(upper, 1), "a b -> b a")
    return basis, projection, residual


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
