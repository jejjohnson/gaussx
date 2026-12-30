"""When an operator should stay a product, and its square root as one.

A is a symmetric positive semi-definite N × N operator that is only known by
its products. A dense square root would form N² numbers; a Krylov space of m
steps holds N m, and

    A^±½ b ≈ ‖b‖₂ Q T^±½ e₁,   A Q ≈ Q T.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._primitives._matrix_function import matrix_function_with_info


def is_large_matrix_free(operator: lx.AbstractLinearOperator) -> bool:
    """Whether forming A would cost memory that A itself does not take.

    Args:
        operator: The operator A.

    Returns:
        ``True`` when N exceeds the size above which `AutoSolver` iterates
        and no array inside A has as many entries as A. A block-diagonal A
        is as large as its largest matrix-free block.
    """
    if isinstance(operator, lx.TaggedLinearOperator):
        return is_large_matrix_free(operator.operator)
    if isinstance(operator, lx.MulLinearOperator | lx.DivLinearOperator):
        return is_large_matrix_free(operator.operator)
    if isinstance(operator, BlockDiag):
        return any(is_large_matrix_free(block) for block in operator.operators)
    # lazy import, cycle: _strategies._auto -> _primitives._sqrt_matmul
    from gaussx_linalg._strategies._auto import AutoSolver

    large = operator.in_size() > AutoSolver().size_threshold
    return large and not holds_full_matrix(operator)


def holds_full_matrix(operator: lx.AbstractLinearOperator) -> bool:
    """Whether A already stores an array with as many entries as A.

    Args:
        operator: The operator A, N × N.

    Returns:
        ``True`` when some array inside has N² entries or more.
    """
    leaves = jax.tree.leaves(eqx.filter(operator, eqx.is_array))
    largest = max((math.prod(leaf.shape) for leaf in leaves), default=0)
    return largest >= operator.in_size() ** 2


def _root(value: Array) -> Array:
    """√γ, and 0 with a zero slope where rounding made γ ≤ 0.

    Args:
        value: Eigenvalues γ.

    Returns:
        Their roots.
    """
    positive = value > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1)), 0)


def _inverse_root(value: Array) -> Array:
    """γ^−½.

    Args:
        value: Eigenvalues γ > 0.

    Returns:
        Their inverse roots.
    """
    return 1 / jnp.sqrt(value)


def _rounding_of_root(
    operator: lx.AbstractLinearOperator,
    column: Float[Array, " N"],
    value: Float[Array, " N"],
) -> Float[Array, ""]:
    """The relative error of A^½ b that rounding alone makes.

    An eigenvalue γ ≈ 0 of A comes out as anything up to ε ‖A‖₂, and its root
    as √(ε ‖A‖₂). In float32 that is about 1 % for a smooth covariance of a
    few thousand points, and more steps do not reduce it.

    Args:
        operator: The positive semi-definite operator A.
        column: The vector b.
        value: The product y = A^½ b.

    Returns:
        2 √(ε λ) ‖b‖₂ / ‖y‖₂ with λ = yᵀ A y / yᵀ y ≤ ‖A‖₂.
    """
    column, value = jax.lax.stop_gradient((column, value))
    value_size = jnp.linalg.norm(value)
    size = jnp.where(value_size == 0, 1, value_size)
    unit = value / size
    image = jax.lax.stop_gradient(operator.mv(unit))
    largest = jnp.maximum(jnp.sum(unit * image), 0)
    rounding = 2 * jnp.sqrt(jnp.finfo(value.dtype).eps * largest)
    return jnp.where(value_size == 0, 0, rounding * jnp.linalg.norm(column) / size)


def krylov_root_apply(
    operator: lx.AbstractLinearOperator,
    rhs: Float[Array, "N C"],
    *,
    inverse: bool,
    lanczos_order: int,
    rtol: float | None,
    batch_size: int | None = None,
    used: Bool[Array, ""] | bool = True,
) -> Float[Array, "N C"]:
    """A^½ B or A^−½ B by m Lanczos steps from each column of B.

    Args:
        operator: The positive (semi-)definite operator A.
        rhs: The matrix B.
        inverse: Whether to apply A^−½, which needs A definite.
        lanczos_order: The number of steps m, clamped to N.
        rtol: Largest estimated relative error of a column, over which the
            call raises; ``None`` checks nothing. A^½ B is allowed its
            rounding error on top, see `_rounding_of_root`.
        batch_size: How many columns to do at a time, each with N m numbers
            of its own; ``None`` does all at once.
        used: Whether the caller uses the result. Under `jax.vmap` both
            branches of a `jax.lax.cond` run, and the one that is not taken
            must not raise.

    Returns:
        The product, N × C.
    """
    # positive definite by assumption, as for the contour
    symmetric = lx.TaggedLinearOperator(operator, lx.symmetric_tag)

    def apply(column: Array) -> tuple[Array, Array]:
        value, info = matrix_function_with_info(
            _inverse_root if inverse else _root,
            symmetric,
            column,
            lanczos_order=lanczos_order,
        )
        if inverse or rtol is None:
            return value, info.error
        return value, info.error - _rounding_of_root(symmetric, column, value)

    # jnp, not einx: B may have no columns
    if batch_size is None:
        values, errors = jax.vmap(apply)(rhs.T)
    else:
        values, errors = jax.lax.map(apply, rhs.T, batch_size=batch_size)
    if rtol is not None:
        values = eqx.error_if(
            values,
            used & ~jnp.all(errors <= rtol),
            "a matrix square root by Lanczos did not reach its tolerance; raise "
            "lanczos_order, or form the matrix.",
        )
    return values.T
