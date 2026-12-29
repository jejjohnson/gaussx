"""Cholesky factor L Lᵀ = A + β I with an adaptive diagonal jitter β.

A is a square positive-definite N × N operator, L its lower Cholesky factor
and β ≥ 0 the jitter added to the diagonal when the plain factorisation
fails.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_linalg._einx import rearrange
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._primitives._cholesky import cholesky


class SafeCholeskyInfo(NamedTuple):
    """How a jittered Cholesky ended, from `safe_cholesky_with_info`.

    Attributes:
        jitter: The β in L Lᵀ = A + β I; 0 when A factored as it is.
        converged: The returned factor is finite.

    Examples:
        >>> import gaussx_linalg
        >>> gaussx_linalg.SafeCholeskyInfo._fields
        ('jitter', 'converged')
    """

    jitter: Float[Array, ""]
    converged: Bool[Array, ""]


# First relative jitter by the width of the dtype, in bytes, and the largest
# one. Rounding in a Cholesky factorisation is N ε times the diagonal, with
# ε = 1e-7 in float32 and 2e-16 in float64.
_FIRST_RELATIVE_JITTER = {4: 1e-6, 2: 1e-3}
_MAX_RELATIVE_JITTER = 1e-2


@eqx.filter_custom_jvp
def _chol_matrix(operator: lx.AbstractLinearOperator) -> Float[Array, "N N"]:
    """Dense Cholesky factor L of A, through the structured primitive.

    A failed attempt (a factor with ``NaN``s) has a zero derivative: its
    value is thrown away, and without the rule the zero cotangent it gets
    would still come out of the triangular solves as ``NaN``.

    Args:
        operator: The operator A.

    Returns:
        The lower-triangular factor L as a dense matrix.
    """
    return cholesky(operator).as_matrix()


@_chol_matrix.def_jvp
def _chol_matrix_jvp(primals, tangents):
    (operator,), (operator_dot,) = primals, tangents
    factor = _chol_matrix(operator)
    failed = jnp.any(jnp.isnan(factor))
    if isinstance(operator, lx.MatrixLinearOperator):
        return factor, _dense_factor_dot(factor, failed, operator_dot.matrix)

    # A structured operator is differentiated along its own path. Under a
    # batched ``vmap`` the ``cond`` runs both branches, so a failed attempt on
    # a batch of structured operators still gives NaN there.
    def _factor_dot(_):
        return eqx.filter_jvp(
            lambda op: cholesky(op).as_matrix(), (operator,), (operator_dot,)
        )[1]

    factor_dot = jax.lax.cond(
        failed, lambda _: jnp.zeros_like(factor), _factor_dot, None
    )
    return factor, factor_dot


def _dense_factor_dot(
    factor: Float[Array, "N N"],
    failed: Bool[Array, ""],
    matrix_dot: Float[Array, "N N"] | None,
) -> Float[Array, "N N"]:
    """Tangent of a dense Cholesky factor, zero where the attempt failed.

        L̇ = L Φ(L⁻¹ Ȧ L⁻ᵀ),   Φ: the lower triangle with half the diagonal

    The solves use L = I after a failure, so no NaN enters them, also when
    ``vmap`` turns a ``cond`` into a ``select``.
    """
    if matrix_dot is None:
        return jnp.zeros_like(factor)
    identity = jnp.eye(factor.shape[0], dtype=factor.dtype)
    lower = jnp.where(failed, identity, factor)
    half = jax.scipy.linalg.solve_triangular(lower, symmetrize(matrix_dot), lower=True)
    # L⁻¹ Ȧ L⁻ᵀ, which is symmetric
    both = jax.scipy.linalg.solve_triangular(
        lower, rearrange(half, "i j -> j i"), lower=True
    )
    phi = jnp.tril(both) - 0.5 * jnp.diag(jnp.diag(both))
    return jnp.where(failed, 0.0, lower @ phi)


def relative_jitter(diagonal: Float[Array, " N"]) -> tuple[Array, Array]:
    """The first and the largest default jitter for a matrix with this diagonal.

        β₀ = ε₀ d̄,   β_max = 10⁻² d̄,   d̄ = (1 / N) ∑ₙ |dₙ|

    Args:
        diagonal: The diagonal d of the matrix.

    Returns:
        β₀ and β_max, which carry no gradient. d̄ counts as 1 when it is zero.
    """
    dtype = diagonal.dtype
    scale = jnp.mean(jnp.abs(jax.lax.stop_gradient(diagonal)))
    scale = jnp.where(scale > 0, scale, jnp.ones_like(scale))
    first = _FIRST_RELATIVE_JITTER.get(dtype.itemsize, 1e-8)
    return first * scale, _MAX_RELATIVE_JITTER * scale


def safe_cholesky(
    operator: lx.AbstractLinearOperator,
    *,
    initial_jitter: float | Float[Array, ""] | None = None,
    max_jitter: float | Float[Array, ""] | None = None,
    max_retries: int = 5,
    growth_factor: float = 10.0,
) -> Float[Array, "N N"]:
    """Cholesky factor with adaptive diagonal jitter for near-singular matrices.

        L Lᵀ = A + β I,   β ∈ {0, β₀, g β₀, g² β₀, …},   β ≤ β_max

    By default the jitter follows the size of A: with d̄ the mean of the
    diagonal, β₀ is 1e-8 d̄ (1e-6 d̄ in float32) and β_max is 1e-2 d̄. So
    the factor of c A is √c times that of A, whatever the units of the data.
    One β serves the whole diagonal: when its entries have very different
    sizes (a position in metres next to a velocity), scale A to a unit
    diagonal first, or give an absolute jitter.

    The first attempt (β = 0) routes through `gaussx_linalg.cholesky`, so
    structured operators (``DiagonalLinearOperator``, ``BlockDiag``,
    ``Kronecker``, ``BlockTriDiag``) keep their structure on the happy path.
    Jitter destroys structure in general, so the retries factor the dense
    matrix.

    The retry loop is a ``jax.lax.fori_loop`` with static bounds
    (``max_retries`` is a Python int), so the function is both
    JIT-compatible and reverse-mode differentiable; ``lax.while_loop``
    would forbid the latter. Each iteration is a ``lax.cond`` that becomes
    a no-op once the factor is clean, so a matrix that succeeds on attempt
    k still pays for exactly k factorisations.

    Algorithm:
        1. Factor A through the structured primitive.
        2. While the factor holds a ``NaN`` and retries remain, factor the
           dense A + β I and grow the jitter, β ← min(g β, β_max).

    Args:
        operator: Square positive-definite operator A whose Cholesky factor
            is wanted.
        initial_jitter: First jitter β₀ added to the diagonal, as an absolute
            number. ``None`` makes it relative to the mean diagonal.
        max_jitter: Upper bound β_max on the jitter, as an absolute number.
            ``None`` makes it relative to the mean diagonal.
        max_retries: Maximum number of jittered retries after the first
            attempt. It must be a static Python int, since it sets the
            loop's trip count; a traced value (a jitted function's argument,
            say) raises.
        growth_factor: Factor g that multiplies the jitter on each retry.

    Returns:
        The lower-triangular factor L as a dense matrix. If every attempt
        fails it holds ``NaN``s, on purpose: JAX cannot raise inside
        ``jit``, so callers check for ``NaN`` when robustness matters.

    Examples:
        A positive-definite matrix factors on the first attempt:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = jnp.array([[4.0, 2.0], [2.0, 3.0]])
        >>> operator = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
        >>> L = gaussx_linalg.safe_cholesky(operator)
        >>> bool(jnp.allclose(L @ L.T, A))
        True

        A singular matrix gets jitter instead of ``NaN``:

        >>> singular = lx.MatrixLinearOperator(
        ...     jnp.ones((2, 2)), lx.positive_semidefinite_tag
        ... )
        >>> L = gaussx_linalg.safe_cholesky(singular)
        >>> bool(jnp.all(jnp.isfinite(L)))
        True
    """
    factor, _ = safe_cholesky_with_info(
        operator,
        initial_jitter=initial_jitter,
        max_jitter=max_jitter,
        max_retries=max_retries,
        growth_factor=growth_factor,
    )
    return factor


def safe_cholesky_with_info(
    operator: lx.AbstractLinearOperator,
    *,
    initial_jitter: float | Float[Array, ""] | None = None,
    max_jitter: float | Float[Array, ""] | None = None,
    max_retries: int = 5,
    growth_factor: float = 10.0,
) -> tuple[Float[Array, "N N"], SafeCholeskyInfo]:
    """The factor of `safe_cholesky`, and how much jitter it took; never raises.

        L Lᵀ = A + β I

    Args:
        operator: Square positive-definite operator A.
        initial_jitter: As in `safe_cholesky`.
        max_jitter: As in `safe_cholesky`.
        max_retries: As in `safe_cholesky`.
        growth_factor: As in `safe_cholesky`.

    Returns:
        L, and a `SafeCholeskyInfo` with the jitter β that was added and
        whether the factor is finite.

    Examples:
        A singular matrix with entries of size 1e6 needs a jitter of that
        size:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> singular = lx.MatrixLinearOperator(
        ...     1e6 * (jnp.ones((3, 3)) - 1e-7 * jnp.eye(3)),
        ...     lx.positive_semidefinite_tag,
        ... )
        >>> L, info = gaussx_linalg.safe_cholesky_with_info(singular)
        >>> bool(info.converged), bool(info.jitter < 1e4)
        (True, True)
    """
    # A traced max_retries would silently turn the fori_loop into a
    # dynamic-bound loop, which reverse-mode AD forbids; fail loudly
    # instead (int() on a tracer raises ConcretizationTypeError).
    max_retries = int(max_retries)

    # L Lᵀ = A, structured where the operator allows
    first_factor = _chol_matrix(operator)
    first_failed = jnp.any(jnp.isnan(first_factor))

    # State: (L, the β inside L, number of retries, still failing)
    initial_state = (
        first_factor,
        jnp.zeros((), dtype=first_factor.dtype),
        jnp.zeros((), dtype=int),
        first_failed,
    )

    def _retry(state):
        _, _, retry, _ = state
        # The dense operator is built only on the (rare) retry branch, so the
        # happy path of a structured operator never materialises it (gh-365).
        dense = operator.as_matrix()
        first_jitter, largest_jitter = relative_jitter(jnp.diag(dense))
        if initial_jitter is not None:
            first_jitter = initial_jitter
            # an explicit first jitter is never cut by the relative bound
            largest_jitter = jnp.maximum(largest_jitter, first_jitter)
        if max_jitter is not None:
            largest_jitter = max_jitter
        # β = min(gᵏ β₀, β_max)
        jitter = jnp.minimum(first_jitter * growth_factor**retry, largest_jitter)
        jitter = jnp.asarray(jitter, dtype=dense.dtype)
        identity = jnp.eye(dense.shape[0], dtype=dense.dtype)
        # A + β I
        jittered = lx.MatrixLinearOperator(
            dense + jitter * identity, lx.positive_semidefinite_tag
        )
        # L Lᵀ = A + β I
        factor = _chol_matrix(jittered)
        failed = jnp.any(jnp.isnan(factor))
        return (factor, jitter, retry + 1, failed)

    def _body(_, state):
        still_failing = state[-1]
        return jax.lax.cond(still_failing, _retry, lambda s: s, state)

    factor, jitter, _, _ = jax.lax.fori_loop(0, max_retries, _body, initial_state)
    return factor, SafeCholeskyInfo(
        jitter=jitter, converged=jnp.all(jnp.isfinite(factor))
    )
