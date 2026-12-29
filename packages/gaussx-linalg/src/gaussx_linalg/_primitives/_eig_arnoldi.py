"""The eigenvalues of largest magnitude of a real A that is not symmetric.

A is a real N × N operator, applied to vectors only. With m Arnoldi steps

    A Q = Q H + w e_mᵀ,   H y_j = θ_j y_j,

the pairs (θ_j, Q y_j) approximate the outer eigenpairs of A, and

    ‖A Q y_j − θ_j Q y_j‖₂ = ‖w‖₂ |[y_j]_m|

needs no product. A residual that small means that θ_j is an eigenvalue of
a matrix that close to A. It bounds the error of θ_j itself only for a
normal A (Saad, Numerical Methods for Large Eigenvalue Problems, 2011).
"""

from __future__ import annotations

from typing import NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array

from gaussx_linalg._einx import einsum
from gaussx_linalg._primitives._lanczos import (
    arnoldi_projection,
    oversampled_depths,
    with_restarts,
)


class ArnoldiPairs(NamedTuple):
    """K Ritz pairs of largest |θ|, and how the run ended.

    Attributes:
        values: θ (K,), complex, by decreasing magnitude.
        vectors: U (N × K), complex, with unit columns.
        depth: The Krylov depth m of the run.
        residual_norms: ‖A u_j − θ_j u_j‖₂ (K,).
        converged: Every residual is at most rtol · max |θ|.
    """

    values: Array
    vectors: Array
    depth: Array
    residual_norms: Array
    converged: Array


def eig_arnoldi(
    operator: lx.AbstractLinearOperator,
    rank: int,
    key: jax.Array | None,
    *,
    rtol: float | None,
    oversample: int | None,
    max_oversample: int | None,
) -> ArnoldiPairs:
    """The K eigenpairs of largest |θ|; differentiating them raises.

    Args:
        operator: The real square operator A.
        rank: Number of pairs K, clamped to N.
        key: PRNG key for the start vector; ``None`` uses ``PRNGKey(0)``.
        rtol: Relative residual tolerance; ``None`` gives √ε.
        oversample: Extra Krylov depth of the first run.
        max_oversample: Largest extra depth a restart tries.

    Returns:
        The `ArnoldiPairs`.
    """
    return _pairs(
        operator, _settings(operator, rank, rtol, oversample, max_oversample, key)
    )


def eigvals_arnoldi(
    operator: lx.AbstractLinearOperator,
    rank: int,
    key: jax.Array | None,
    *,
    rtol: float | None,
    oversample: int | None,
    max_oversample: int | None,
) -> ArnoldiPairs:
    """`eig_arnoldi` with a derivative of the values, and none of the vectors.

        dθ = zᵀ dA u / (zᵀ u),   A u = θ u,   Aᵀ z = θ z

    The left vectors z come from a second run on Aᵀ, in the derivative only.
    Autodiff through the loop would need the Krylov space to hold z as well.

    Args:
        operator: The real square operator A.
        rank: Number of values K, clamped to N.
        key: PRNG key for the start vector; ``None`` uses ``PRNGKey(0)``.
        rtol: Relative residual tolerance; ``None`` gives √ε.
        oversample: Extra Krylov depth of the first run.
        max_oversample: Largest extra depth a restart tries.

    Returns:
        The `ArnoldiPairs`, of which only ``values`` carry a derivative.
    """
    settings = _settings(operator, rank, rtol, oversample, max_oversample, key)
    return _pairs_with_value_derivative(operator, settings)


class _Settings(NamedTuple):
    """What a run needs besides A; no field is differentiated."""

    count: int
    depths: tuple[int, ...]
    rtol: float
    key: jax.Array


def _settings(
    operator: lx.AbstractLinearOperator,
    rank: int,
    rtol: float | None,
    oversample: int | None,
    max_oversample: int | None,
    key: jax.Array | None,
) -> _Settings:
    """Clamp K, choose the depths and fill in the defaults.

    Args:
        operator: The operator A.
        rank: Number of pairs K.
        rtol: Relative residual tolerance, or ``None``.
        oversample: Extra Krylov depth of the first run, or ``None``.
        max_oversample: Largest extra depth, or ``None``.
        key: PRNG key, or ``None``.

    Returns:
        The settings.

    Raises:
        ValueError: If A is complex.
    """
    dtype = operator.in_structure().dtype
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise ValueError(
            "eig and eigvals with rank= need a real operator when it is not "
            "symmetric; leave rank out, which decomposes the whole matrix."
        )
    size = operator.in_size()
    count = min(rank, size)
    depths = oversampled_depths(count, size, oversample, max_oversample)
    if rtol is None:
        rtol = float(jnp.finfo(dtype).eps) ** 0.5
    return _Settings(count, depths, rtol, jr.PRNGKey(0) if key is None else key)


def _run(operator: lx.AbstractLinearOperator, settings: _Settings) -> ArnoldiPairs:
    """The Arnoldi run, deeper while a residual is too large.

    Args:
        operator: The operator A.
        settings: Count, depths, tolerance and key.

    Returns:
        The `ArnoldiPairs`.
    """
    size = operator.in_size()
    dtype = operator.in_structure().dtype
    count = settings.count
    if count == 0:
        complex_dtype = jnp.result_type(dtype, jnp.complex64)
        return ArnoldiPairs(
            jnp.zeros((0,), complex_dtype),
            jnp.zeros((size, 0), complex_dtype),
            jnp.zeros((), jnp.int32),
            jnp.zeros((0,), dtype),
            jnp.asarray(True),
        )
    start_key, restart_key = jr.split(settings.key)
    start_vector = jr.normal(start_key, (size,), dtype=dtype)

    def attempt(depth: int) -> tuple:
        basis, hessenberg, residual = arnoldi_projection(
            operator.mv, start_vector, depth, restart_key
        )
        # H Y = Y diag(θ), with unit columns y_j
        ritz_values, small = jnp.linalg.eig(hessenberg)
        magnitudes = jnp.abs(ritz_values)
        # stable, so a conjugate pair stays together
        order = jnp.argsort(-magnitudes)[:count]
        small = small[:, order]
        # u_j = Q y_j
        vectors = einsum(basis.astype(small.dtype), small, "n m, m k -> n k")
        # ‖w‖ |[y_j]_m|; the Krylov space is everything at m = N
        left_over = jnp.linalg.norm(residual) if depth < size else jnp.zeros((), dtype)
        residual_norms = left_over * jnp.abs(small[-1])
        converged = jnp.all(residual_norms <= settings.rtol * jnp.max(magnitudes))
        depth_used = jnp.asarray(depth, dtype=jnp.int32)
        return ritz_values[order], vectors, depth_used, residual_norms, converged

    return ArnoldiPairs(*with_restarts(attempt, settings.depths))


@eqx.filter_custom_jvp
def _pairs(operator: lx.AbstractLinearOperator, settings: _Settings) -> ArnoldiPairs:
    """`_run`, with a derivative that raises.

    Args:
        operator: The operator A.
        settings: Count, depths, tolerance and key.

    Returns:
        The `ArnoldiPairs`.
    """
    return _run(operator, settings)


@_pairs.def_jvp
def _pairs_jvp(primals: tuple, tangents: tuple) -> tuple:
    """Refuse: the derivative of a vector needs all the other ones."""
    raise NotImplementedError(
        "eig with rank= has no derivative for an operator that is not symmetric. "
        "eigvals(A, rank=K) has one for the eigenvalues, and eig(A) without rank "
        "for the eigenvectors too."
    )


@eqx.filter_custom_jvp
def _pairs_with_value_derivative(
    operator: lx.AbstractLinearOperator, settings: _Settings
) -> ArnoldiPairs:
    """`_run`, with the derivative of the eigenvalues.

    Args:
        operator: The operator A.
        settings: Count, depths, tolerance and key.

    Returns:
        The `ArnoldiPairs`.
    """
    return _run(operator, settings)


@_pairs_with_value_derivative.def_jvp
def _pairs_with_value_derivative_jvp(primals: tuple, tangents: tuple) -> tuple:
    """dθ_j = z_jᵀ dA u_j / (z_jᵀ u_j), with z_j from a run on Aᵀ."""
    operator, settings = primals
    operator_dot, _ = tangents
    pairs = _run(operator, settings)
    # Aᵀ z = θ z, in the order of the right ones: the nearest left value
    # two more of them, since a tie in |θ| at the cut may fall either way
    wanted = min(settings.count + 2, settings.depths[0])
    left = _run(operator.transpose(), settings._replace(count=wanted))
    distances = jnp.abs(einx.subtract("i, j -> i j", pairs.values, left.values))
    nearest = jax.vmap(jnp.argmin)(distances)
    left_vectors = left.vectors[:, nearest]
    # converged, and to the same eigenvalue
    dtype = left.residual_norms.dtype
    size_of_a = jnp.max(jnp.abs(left.values), initial=0)
    loose = 100 * jnp.maximum(settings.rtol, jnp.sqrt(jnp.finfo(dtype).eps))
    found = left.residual_norms[nearest] <= settings.rtol * size_of_a
    found = found & (jax.vmap(jnp.min)(distances) <= loose * size_of_a)
    # a wrong left vector would give a wrong derivative without a sign of it
    left_vectors = eqx.error_if(
        left_vectors,
        ~(pairs.converged & jnp.all(found)),
        "eigvals: Arnoldi did not converge, so the derivative of the eigenvalues "
        "would be wrong; raise oversample or max_oversample.",
    )

    def products(operator: lx.AbstractLinearOperator, columns: Array) -> Array:
        return jax.vmap(operator.mv, in_axes=1, out_axes=1)(columns)

    # dA u_j, real and imaginary part
    _, real = eqx.filter_jvp(
        lambda op: products(op, pairs.vectors.real), (operator,), (operator_dot,)
    )
    _, imaginary = eqx.filter_jvp(
        lambda op: products(op, pairs.vectors.imag), (operator,), (operator_dot,)
    )
    moved = real + 1j * imaginary
    # zᵀ dA u and zᵀ u, without a conjugate
    numerator = einsum(left_vectors, moved, "n k, n k -> k")
    overlap = einsum(left_vectors, pairs.vectors, "n k, n k -> k")
    values_dot = (numerator / overlap).astype(pairs.values.dtype)
    none = jax.tree.map(lambda leaf: None, pairs)
    return pairs, none._replace(values=values_dot)
