"""Exact solve and log-determinant of a Toeplitz covariance in O(N²).

A = toeplitz(t), N × N and positive definite, is the covariance of a
stationary series read at even steps: one altimeter pass, a tide gauge, a
mooring. Durbin's recursion runs along the series and keeps the best linear
prediction of each reading from the ones before it,

    ŷ_k = −∑_{j=1}^{k} a_j y_{k−j},   e_k = Var(y_k − ŷ_k),

so that log det A = ∑_k log e_k; Levinson's extends the solution of the
leading k × k system with it. Both take N steps of O(N) and O(N) memory, and
no N × N array is formed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._operators._sum_rules import fold_diagonal
from gaussx_linalg._operators._toeplitz import Toeplitz, _toeplitz_mv


def definite_toeplitz(operator: lx.AbstractLinearOperator) -> Toeplitz | None:
    """The operator as one positive definite `Toeplitz`, if it is one.

    Args:
        operator: The operator A: a `Toeplitz`, tagged positive semidefinite
            on itself or outside, with or without a multiple of the identity
            added.

    Returns:
        A as a tagged `Toeplitz`, or ``None``. The recursions divide by the
        leading minors, so a Toeplitz matrix not known to be definite is
        left to a pivoted factorisation.
    """
    inner = operator
    while isinstance(inner, lx.TaggedLinearOperator):
        inner = inner.operator
    if not isinstance(inner, Toeplitz | lx.AddLinearOperator):
        return None
    if not lx.is_positive_semidefinite(operator):
        return None
    if isinstance(inner, lx.AddLinearOperator):
        inner = fold_diagonal(inner)
    if not isinstance(inner, Toeplitz):
        return None
    return Toeplitz(inner.column, tags=lx.positive_semidefinite_tag)


def solve_toeplitz(
    column: Float[Array, " N"], vector: Float[Array, " N"]
) -> Float[Array, " N"]:
    """Solve A x = b for a positive definite A = toeplitz(t).

        x ← L(b),   x ← x + L(b − A x),   L = Levinson's recursion

    The second pass removes the rounding error that the recursion gathers on
    an ill-conditioned A. The derivative is the implicit one,
    dx = A⁻¹ (db − dA x), by one more solve.

    Args:
        column: First column t of A.
        vector: Right-hand side b.

    Returns:
        The solution x; NaN where A is not positive definite.

    References:
        - Levinson, N. (1946). The Wiener RMS error criterion in filter
          design and prediction. Journal of Mathematics and Physics 25.
        - Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations (4th
          ed.), §4.7. Johns Hopkins University Press.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg._primitives._levinson import solve_toeplitz
        >>> t = jnp.array([2.0, 0.5, 0.25])
        >>> A = jnp.array([[2.0, 0.5, 0.25], [0.5, 2.0, 0.5], [0.25, 0.5, 2.0]])
        >>> b = jnp.array([1.0, 2.0, 3.0])
        >>> bool(jnp.allclose(A @ solve_toeplitz(t, b), b, atol=1e-5))
        True
    """
    dtype = jnp.result_type(column, vector)
    column, vector = column.astype(dtype), vector.astype(dtype)

    def matvec(solution: Float[Array, " N"]) -> Float[Array, " N"]:
        return _toeplitz_mv(column, solution)

    def solve(_, rhs: Float[Array, " N"]) -> Float[Array, " N"]:
        solution = _levinson(column, rhs)
        # x + L(b − A x)
        return solution + _levinson(column, rhs - matvec(solution))

    return jax.lax.custom_linear_solve(matvec, vector, solve, symmetric=True)


@jax.custom_jvp
def logdet_toeplitz(column: Float[Array, " N"]) -> Float[Array, ""]:
    """log det A of a positive definite A = toeplitz(t), by Durbin's recursion.

        log det A = ∑_{k=0}^{N−1} log e_k
        ∂ log det A / ∂t_k = (2 − δ_k0) ∑_i [A⁻¹]_i,i+k

    with e_k the variance of the error of predicting reading k from the ones
    before it. The diagonal sums of A⁻¹ follow from its first column x alone,
    by the Gohberg-Semencul formula,

        ∑_i [A⁻¹]_i,i+k = (1 / x_0) ∑_p (N − k − 2 p) x_p x_p+k,

    two correlations by the FFT, so a gradient takes one more solve and no
    N × N array.

    Args:
        column: First column t of A.

    Returns:
        The scalar log det A; NaN where A is not positive definite.

    References:
        - Durbin, J. (1960). The fitting of time-series models. Revue de
          l'Institut International de Statistique 28(3).
        - Gohberg, I., & Semencul, A. (1972). On the inversion of finite
          Toeplitz matrices and their continuous analogs. Matematicheskie
          Issledovaniya 7(2).

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg._primitives._levinson import logdet_toeplitz
        >>> value = logdet_toeplitz(jnp.array([2.0, 1.0]))  # det = 4 − 1
        >>> bool(jnp.allclose(value, jnp.log(3.0), atol=1e-6))
        True
    """
    _, (first, errors) = _recursion(column, None)
    # ∑_k log e_k
    return jnp.log(first) + jnp.sum(jnp.log(errors))


@logdet_toeplitz.defjvp
def _logdet_toeplitz_jvp(primals, tangents):
    """The derivative of log det A along dt, from the first column of A⁻¹.

    Args:
        primals: ``(t,)``.
        tangents: ``(dt,)``.

    Returns:
        ``(log det A, tr(A⁻¹ toeplitz(dt)))``.
    """
    (column,), (tangent,) = primals, tangents
    size = column.shape[0]
    first_unit = jnp.zeros_like(column).at[0].set(1)
    # x = A⁻¹ e_0
    first = solve_toeplitz(column, first_unit)
    lags = jnp.arange(size, dtype=column.dtype)
    # ∑_p (N − k − 2 p) x_p x_p+k
    sums = (size - lags) * _correlate(first, first)
    sums = (sums - 2 * _correlate(lags * first, first)) / first[0]
    # both triangles
    weights = 2 * sums.at[0].multiply(0.5)
    return logdet_toeplitz(column), weights @ tangent


def _correlate(
    left: Float[Array, " N"], right: Float[Array, " N"]
) -> Float[Array, " N"]:
    """∑_p u_p v_p+k for k = 0, …, N−1, by the FFT.

    Args:
        left: The vector u.
        right: The vector v.

    Returns:
        The correlation at the lags k ≥ 0.
    """
    size = left.shape[0]
    spectrum = jnp.conj(jnp.fft.rfft(left, 2 * size)) * jnp.fft.rfft(right, 2 * size)
    return jnp.fft.irfft(spectrum, 2 * size)[:size]


def _levinson(
    column: Float[Array, " N"], vector: Float[Array, " N"]
) -> Float[Array, " N"]:
    """One pass of Levinson's recursion for A x = b.

    Args:
        column: First column t of A.
        vector: Right-hand side b.

    Returns:
        The solution x.
    """
    solution, _ = _recursion(column, vector)
    assert solution is not None
    return solution


def _recursion(
    column: Float[Array, " N"], vector: Float[Array, " N"] | None
) -> tuple[Float[Array, " N"] | None, tuple[Float[Array, ""], Float[Array, " K"]]]:
    """Durbin's recursion, and Levinson's when there is a right-hand side.

        r_k = −(∑_{j=0}^{k−1} a_j t_k−j) / e_k−1
        a_j ← a_j + r_k a_k−j,   e_k = (1 − r_k²) e_k−1
        x_j ← x_j + a_k−j (b_k − ∑_{i<k} t_k−i x_i) / e_k

    Args:
        column: First column t of A.
        vector: Right-hand side b, or ``None`` for the variances alone.

    Returns:
        Tuple ``(x, (e_0, [e_1, …, e_N−1]))``, with ``None`` for x without a
        right-hand side. The variances are NaN from the first one that is
        not positive.
    """
    size = column.shape[0]
    zeros = jnp.zeros_like(column)
    lags_reversed = jnp.concatenate([column[::-1], zeros])

    def turned(padded: Float[Array, " M"], step) -> Float[Array, " N"]:
        # v_k−j for j ≤ k and 0 after it, from [v_N−1, …, v_0, 0, …, 0]
        return jax.lax.dynamic_slice(padded, (size - 1 - step,), (size,))

    def reverse(values: Float[Array, " N"], step) -> Float[Array, " N"]:
        return turned(jnp.concatenate([values[::-1], zeros]), step)

    def advance(carry, step):
        predictor, variance, solution = carry
        # t_k−j
        window = turned(lags_reversed, step)
        # r_k, the k-th partial correlation
        reflection = -(predictor @ window) / variance
        predictor = predictor + reflection * reverse(predictor, step)
        # e_k
        variance = (1 - reflection) * (1 + reflection) * variance
        variance = jnp.where(variance > 0, variance, jnp.nan)
        if vector is not None:
            # (b_k − ∑_i t_k−i x_i) / e_k
            gain = (vector[step] - solution @ window) / variance
            solution = solution + gain * reverse(predictor, step)
        return (predictor, variance, solution), variance

    first = jnp.where(column[0] > 0, column[0], jnp.nan)
    unit = zeros.at[0].set(1)
    start = None if vector is None else unit * vector[0] / first
    (_, _, solution), errors = jax.lax.scan(
        advance, (unit, first, start), jnp.arange(1, size)
    )
    return solution, (first, errors)
