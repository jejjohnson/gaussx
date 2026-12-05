"""Quadratic form xᵀ A⁻¹ x and diagonal jitter A + β I of an operator A.

A is a generic non-singular operator, x a vector and β ≥ 0 a diagonal jitter.
"""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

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
    jitter: float = 1e-6,
) -> lx.AbstractLinearOperator:
    """Diagonal jitter A + β I for numerical stability.

        A + β I

    Args:
        operator: Square operator A.
        jitter: Jitter β added to every diagonal entry. Default ``1e-6``.

    Returns:
        A + β I as a lineax ``AddLinearOperator``, in the dtype of A.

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
    """
    size = operator.in_size()
    dtype = operator.out_structure().dtype
    # β I, in the dtype of A
    jitter_operator = lx.DiagonalLinearOperator(jnp.full(size, jitter, dtype=dtype))
    # A + β I
    return operator + jitter_operator
