"""The preconditioner `AutoSolver` attaches when it is not given one.

It reads A = K + diag(d) from the type of the operator and never guesses a
noise variance from the values: a preconditioner with a shift above the true
one can cost steps instead of saving them.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int

from gaussx_linalg._operators import (
    BlockDiag,
    Kronecker,
    MaskedOperator,
    SparseOperator,
)
from gaussx_linalg._operators._split import split_diagonal
from gaussx_linalg._operators._utils import split_scalar
from gaussx_linalg._preconditioners._base import AbstractPreconditioner
from gaussx_linalg._preconditioners._kronecker_noise import KroneckerNoisePreconditioner
from gaussx_linalg._preconditioners._operator import OperatorPreconditioner
from gaussx_linalg._preconditioners._partial_cholesky import (
    PartialCholeskyPreconditioner,
)
from gaussx_linalg._primitives._diag import diag, diagonal_is_exact
from gaussx_linalg._primitives._levinson import definite_toeplitz
from gaussx_linalg._primitives._submatrix import has_submatrix_rule, submatrix
from gaussx_linalg._strategies._base import stop_gradient


# The rest of K at which more pivots stop paying, as a multiple of the noise:
# the condition number is then at most 1.1.
_TRACE_RTOL = 0.1


def automatic_preconditioner(
    operator: lx.AbstractLinearOperator,
    rank: int,
    pivoting: Literal["random", "greedy"],
    key: jax.Array | None,
) -> AbstractPreconditioner | None:
    """A preconditioner for A = K + diag(d), or ``None`` when none is cheap.

    Args:
        operator: The large positive definite system A.
        rank: Largest rank k of a partial Cholesky factor.
        pivoting: How its pivots are chosen.
        key: PRNG key of random pivots; ``None`` is a fixed one.

    Returns:
        T. Chan's circulant for a `Toeplitz` system;
        `KroneckerNoisePreconditioner` when K is a Kronecker product, on all
        cells of a grid or on some; `PartialCholeskyPreconditioner` when K
        gives its diagonal and its columns without a full product; else
        ``None``, as for a matrix-free K, where every pivot would cost as
        much as a step of CG, and for a sparse one, which is mostly a
        precision and hard at the other end of its spectrum.
    """
    toeplitz = definite_toeplitz(operator)
    if toeplitz is not None:
        return _circulant_preconditioner(stop_gradient(toeplitz.column))
    split = split_diagonal(operator)
    if split is None:
        return None
    # the build is not differentiated, and x does not depend on it
    base, noise = stop_gradient((split.base, split.diagonal))
    grid = _grid_kernel(base)
    if grid is not None:
        kernel, mask = grid
        noise = _positive(noise, diag(base))
        return KroneckerNoisePreconditioner.from_operator(kernel, noise, mask)
    if (
        _contains(base, SparseOperator | BlockDiag)
        or not has_submatrix_rule(base)
        or not diagonal_is_exact(base)
    ):
        return None
    rows, kernel_diagonal = jnp.arange(base.in_size()), diag(base)

    def column(index: Int[Array, ""]) -> Float[Array, " N"]:
        return submatrix(base, rows, jnp.atleast_1d(index))[:, 0]

    return PartialCholeskyPreconditioner.from_operator(
        base,
        rank,
        shift=_positive(noise, kernel_diagonal),
        pivoting=pivoting,
        key=key,
        diagonal=kernel_diagonal,
        column=column,
        trace_rtol=_TRACE_RTOL,
    )


def _circulant_preconditioner(column: Float[Array, " N"]) -> OperatorPreconditioner:
    """The inverse of the circulant closest to toeplitz(t).

        c_j = ((N − j) t_j + j t_N−j) / N,   M⁻¹ v = DFT⁻¹(DFT(v) / DFT(c))

    It minimises ‖C − A‖_F over the circulants C, and has eigenvalues within
    the range of A's. The steps of CG then hardly depend on N.

    Args:
        column: First column t of the positive definite A.

    Returns:
        The preconditioner M⁻¹.

    References:
        - Chan, T. F. (1988). An optimal circulant preconditioner for
          Toeplitz systems. SIAM J. Sci. Stat. Comput. 9(4).
    """
    size = column.shape[0]
    index = jnp.arange(size)
    # c, with t_N−j for j ≥ 1
    wrapped = ((size - index) * column + index * jnp.roll(column[::-1], 1)) / size
    values = jnp.fft.rfft(wrapped).real
    floor = 100 * jnp.finfo(values.dtype).eps * jnp.max(jnp.abs(values))
    values = jnp.maximum(values, floor)

    def apply(vector: Float[Array, " N"]) -> Float[Array, " N"]:
        return jnp.fft.irfft(jnp.fft.rfft(vector) / values, size)

    return OperatorPreconditioner(apply)


def _positive(
    noise: Float[Array, " N"], kernel_diagonal: Float[Array, " N"]
) -> Float[Array, " N"]:
    """The variances, with a zero or tiny one raised.

    Any positive shift gives a valid preconditioner, and the build divides by
    it: far below the rounding of K it only adds noise.

    Args:
        noise: The variances d.
        kernel_diagonal: The diagonal of K.

    Returns:
        Positive variances.
    """
    floor = 100 * jnp.finfo(noise.dtype).eps * jnp.max(jnp.abs(kernel_diagonal))
    return jnp.maximum(noise, jnp.where(floor > 0, floor, 1.0))


def _grid_kernel(
    base: lx.AbstractLinearOperator,
) -> tuple[Kronecker, Bool[Array, " N"] | None] | None:
    """K_1 ⊗ … ⊗ K_D and the observed cells, for a kernel part that is one.

    Args:
        base: The kernel part K.

    Returns:
        The product with any scalar in its first factor, and the mask or
        ``None`` for a full grid; ``None`` for any other K, and where one
        axis is so long that its eigendecomposition costs more than CG.
    """
    scale, base = split_scalar(base, through_tags=True)
    if isinstance(base, MaskedOperator) and base._is_principal:
        inner = _grid_kernel(base.base)
        if inner is None or inner[1] is not None:
            return None
        first, *others = inner[0].operators
        return Kronecker(first * scale, *others), base.row_mask
    if not isinstance(base, Kronecker):
        return None
    sizes = [factor.in_size() for factor in base.operators]
    # about 25 N_a³ for the axes, against 100 products of 2 N ∑ N_a
    if 25 * sum(size**3 for size in sizes) > 200 * base.in_size() * sum(sizes):
        return None
    first, *others = base.operators
    return Kronecker(first * scale, *others), None


def _contains(operator: lx.AbstractLinearOperator, kinds) -> bool:
    """Whether an operator of these types is inside ``operator``.

    Args:
        operator: The operator to look through.
        kinds: The types.

    Returns:
        ``True`` if there is one.
    """
    leaves = jax.tree.leaves(operator, is_leaf=lambda node: isinstance(node, kinds))
    return any(isinstance(leaf, kinds) for leaf in leaves)
