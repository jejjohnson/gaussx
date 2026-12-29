"""Quadratic form xᵀ A⁻¹ x and diagonal jitter A + β I of an operator A.

A is a generic non-singular operator, x a vector and β ≥ 0 a diagonal jitter.
"""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
from jax.core import Tracer
from jaxtyping import Array, Float

from gaussx_linalg._operators._definite import (
    concretely_at_least_zero,
    is_known_definite,
)
from gaussx_linalg._operators._low_rank_update import scaled_identity_like
from gaussx_linalg._operators._sum_rules import fold_diagonal
from gaussx_linalg._strategies._base import AbstractSolveStrategy
from gaussx_linalg._strategies._dispatch import dispatch_solve


def quadratic_form(
    operator: lx.AbstractLinearOperator,
    x: Float[Array, " N"],
    *,
    solver: AbstractSolveStrategy | None = None,
) -> Float[Array, ""]:
    """Quadratic form xᵀ A⁻¹ x through a single solve.

        q(x) = xᵀ A⁻¹ x

    Args:
        operator: Non-singular operator A.
        x: Vector x.
        solver: Solve strategy for A; ``None`` uses structural dispatch.

    Returns:
        The scalar xᵀ A⁻¹ x.

    Examples:
        A diagonal operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> operator = lx.DiagonalLinearOperator(jnp.array([2.0, 4.0]))
        >>> x = jnp.array([2.0, 2.0])
        >>> round(float(gaussx_linalg.quadratic_form(operator, x)), 4)
        3.0

        A dense PSD operator agrees with the dense inverse:

        >>> matrix = jnp.array([[2.0, 1.0], [1.0, 2.0]])
        >>> dense = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> expected = x @ jnp.linalg.solve(matrix, x)
        >>> bool(jnp.allclose(gaussx_linalg.quadratic_form(dense, x), expected))
        True
    """
    # A⁻¹ x
    solution = dispatch_solve(operator, x, solver)
    # xᵀ A⁻¹ x
    return x @ solution


def add_jitter(
    operator: lx.AbstractLinearOperator,
    jitter: float | Float[Array, ""] | Float[Array, " N"] = 1e-6,
) -> lx.AbstractLinearOperator:
    """Add a non-negative diagonal, A + β I or A + diag(β).

        A + β I,   β ≥ 0

    Use it for a noise variance as well as for jitter. The caller promises
    β ≥ 0, so a positive semidefinite A gives a sum tagged positive
    semidefinite, also when β is traced; ``A + β * I`` written by hand gets
    no tag then, because nothing says that β is not negative. A β that is
    not traced is checked. `solve`, `logdet` and `cholesky` keep the
    structure of A: a Kronecker product (for a scalar β), a
    `LowRankUpdate`, a `BlockTriDiag`, a `BlockDiag` or a diagonal.

    Args:
        operator: Square operator A.
        jitter: The scalar β, or one value per diagonal entry. Default
            ``1e-6``.

    Returns:
        The sum in the dtype of A, tagged positive semidefinite when A is: an
        operator of A's own structure where the sum has it, else a lineax
        ``AddLinearOperator``.

    Raises:
        ValueError: If β is concretely negative.

    Examples:
        Jitter a singular matrix:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> singular = lx.MatrixLinearOperator(jnp.ones((2, 2)))
        >>> jittered = gaussx_linalg.add_jitter(singular, jitter=0.5)
        >>> expected = jnp.ones((2, 2)) + 0.5 * jnp.eye(2)
        >>> bool(jnp.allclose(jittered.as_matrix(), expected))
        True

        The jitter takes the operator's dtype:

        >>> single = lx.MatrixLinearOperator(jnp.eye(2, dtype=jnp.float32))
        >>> gaussx_linalg.add_jitter(single).as_matrix().dtype
        dtype('float32')

        A traced variance keeps the tag:

        >>> import jax
        >>> psd = lx.positive_semidefinite_tag
        >>> K = lx.MatrixLinearOperator(jnp.ones((2, 2)), psd)
        >>> def solve(variance):
        ...     A = gaussx_linalg.add_jitter(K, variance)
        ...     return gaussx_linalg.CGSolver().solve(A, jnp.ones(2))
        >>> [round(float(x), 3) for x in jax.jit(solve)(2.0)]
        [0.25, 0.25]
    """
    dtype = operator.out_structure().dtype
    jitter = jnp.asarray(jitter, dtype=dtype)
    if not isinstance(jitter, Tracer) and not concretely_at_least_zero(jitter):
        raise ValueError("add_jitter needs a jitter that is >= 0 and not nan.")
    if jitter.size == 1:
        # β I
        shift = scaled_identity_like(operator, jitter.reshape(()))
    else:
        # diag(β)
        shift = lx.DiagonalLinearOperator(jitter)
    jittered = operator + shift
    # A chain or a low-rank update keeps its type, since β ≥ 0 is promised here.
    jittered = fold_diagonal(jittered, nonnegative=True) or jittered
    if is_known_definite(operator):
        return lx.TaggedLinearOperator(jittered, lx.positive_semidefinite_tag)
    return jittered
