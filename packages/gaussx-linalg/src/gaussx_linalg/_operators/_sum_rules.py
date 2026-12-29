"""Fold the diagonal part of a sum into the structured operator next to it.

A = K + diag(d) is the matrix of almost every Gaussian model: a prior
covariance or precision K plus the variances d of the noise. For the
operators here the sum has K's own structure, so `solve`, `logdet` and
`cholesky` dispatch on the folded operator instead of forming A.

| K | K + diag(d) |
|---|---|
| diagonal | diagonal |
| `LowRankUpdate` A₀ + U D Vᵀ | (A₀ + diag(d)) + U D Vᵀ |
| `BlockTriDiag` | d in the diagonal blocks; also K + a `BlockDiag` |
| `BlockDiag` | each block with its piece of d |
| `SparseOperator` | the same pattern |
| `Toeplitz`, `KroneckerSum`, `DiagonalizedOperator` | the same type, for d = c 1 |

A Kronecker product plus c I is not here: its joint eigenbasis is
`_sum_kronecker`'s.
"""

from __future__ import annotations

import functools as ft
import operator as _op

import einx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.core import Tracer
from jaxtyping import Array, Float

from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._block_tridiag import BlockTriDiag
from gaussx_linalg._operators._definite import (
    concretely_at_least_zero,
    is_known_definite,
)
from gaussx_linalg._operators._diagonalised import DiagonalizedOperator
from gaussx_linalg._operators._kronecker_sum import KroneckerSum
from gaussx_linalg._operators._low_rank_update import (
    LowRankUpdate,
    scaled_identity_like,
)
from gaussx_linalg._operators._sparse import SparseOperator
from gaussx_linalg._operators._split import _summand_diagonal, _summands
from gaussx_linalg._operators._sum_kronecker import _scaled_identity, _unwrap_tagged
from gaussx_linalg._operators._toeplitz import Toeplitz
from gaussx_linalg._operators._utils import split_scalar


def fold_diagonal(
    operator: lx.AbstractLinearOperator, *, nonnegative: bool = False
) -> lx.AbstractLinearOperator | None:
    """The sum K + diag(d) as one structured operator, or ``None``.

    Nothing is densified. A symmetric `BlockTriDiag` is solved by a block
    Cholesky, so it only takes a shift that is known not to be negative: by
    a positive semidefinite tag on the sum, by concrete values, or by
    ``nonnegative``. Any other shift keeps the dense LU.

    Args:
        operator: A lineax sum, possibly tagged.
        nonnegative: The caller knows that everything added to K is ⪰ 0.

    Returns:
        The folded operator, or ``None`` when the operator is not a sum of
        one structured operator and diagonals.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> from gaussx_linalg._operators._sum_rules import fold_diagonal
        >>> K = gaussx_linalg.low_rank_plus_diag(jnp.ones(3), jnp.ones((3, 1)))
        >>> A = K + 0.5 * lx.IdentityLinearOperator(K.in_structure())
        >>> folded = fold_diagonal(A)
        >>> type(folded).__name__, folded.base.diagonal.tolist()
        ('LowRankUpdate', [1.5, 1.5, 1.5])
    """
    summed = _unwrap_tagged(operator)
    if not isinstance(summed, lx.AddLinearOperator):
        return None
    structure = summed.in_structure()
    if (
        not isinstance(structure, jax.ShapeDtypeStruct)
        or len(structure.shape) != 1
        or summed.out_structure() != structure
        or structure.shape[0] == 0
    ):
        return None
    dtype = structure.dtype
    with jax.ensure_compile_time_eval():
        # concrete values stay concrete under jit, so they can be checked there
        return _fold(operator, summed, dtype, nonnegative)


def _fold(
    operator: lx.AbstractLinearOperator,
    summed: lx.AddLinearOperator,
    dtype: jnp.dtype,
    nonnegative: bool,
) -> lx.AbstractLinearOperator | None:
    """`fold_diagonal` of a sum on a flat space.

    Args:
        operator: The sum with its tags.
        summed: The sum without them.
        dtype: Its dtype.
        nonnegative: The caller knows that everything added to K is ⪰ 0.

    Returns:
        The folded operator, or ``None``.
    """
    kernels: list[lx.AbstractLinearOperator] = []
    diagonals: list[Float[Array, " N"]] = []
    constants: list[Float[Array, ""] | None] = []
    for summand in _summands(summed):
        diagonal = _summand_diagonal(summand)
        if diagonal is None:
            kernels.append(summand)
        else:
            diagonals.append(diagonal)
            constants.append(_scaled_identity(summand))
    definite = nonnegative or is_known_definite(operator)
    if len(kernels) == 2 and not diagonals:
        first, second = kernels
        return _add_block_diagonal(first, second, definite) or _add_block_diagonal(
            second, first, definite
        )
    if len(kernels) > 1 or not diagonals:
        return None
    # d = ∑ dᵢ, and c with d = c 1 when every part is a multiple of I
    diagonal = ft.reduce(_op.add, diagonals).astype(dtype)
    if not kernels:
        return lx.DiagonalLinearOperator(diagonal)
    constant = None
    known = [part for part in constants if part is not None]
    if len(known) == len(constants):
        constant = jnp.asarray(ft.reduce(_op.add, known), dtype=dtype)
    definite = definite or concretely_at_least_zero(diagonal)
    folded = _add_diagonal(kernels[0], diagonal, constant, definite)
    if isinstance(folded, SparseOperator) and is_known_definite(operator):
        # a large sparse solve picks CG by this tag
        tags = folded.tags | {lx.positive_semidefinite_tag}
        return SparseOperator(folded.values, folded.pattern, tags=tags)
    return folded


def _add_diagonal(
    kernel: lx.AbstractLinearOperator,
    diagonal: Float[Array, " N"],
    constant: Float[Array, ""] | None,
    definite: bool,
) -> lx.AbstractLinearOperator | None:
    """K + diag(d) for one structured K, or ``None``.

    Args:
        kernel: The operator K, possibly tagged or scaled.
        diagonal: The diagonal d.
        constant: The scalar c when d = c 1 is known by type, else ``None``.
        definite: Whether d ≥ 0 is known.

    Returns:
        The sum as an operator of K's own type, or ``None``.
    """
    scalar, inner = split_scalar(kernel, through_tags=True)
    if jnp.iscomplexobj(scalar) and not jnp.iscomplexobj(diagonal):
        return None
    scalar = jnp.asarray(scalar, dtype=diagonal.dtype)
    if isinstance(inner, LowRankUpdate):
        if inner.in_size() != inner.out_size():
            return None
        summed = scalar * inner.base + lx.DiagonalLinearOperator(diagonal)
        base = fold_diagonal(summed, nonnegative=definite) or summed
        if _has_concrete_zero(base):
            # The capacitance method inverts the base; A itself may be regular.
            return None
        # s (A₀ + U D Vᵀ) + diag(d) = (s A₀ + diag(d)) + U (s D) Vᵀ
        return LowRankUpdate(
            base,
            inner.U,
            scalar * inner.d,
            None if inner.symmetric_factors else inner.V,
            orthonormal=inner.orthonormal,
        )
    if isinstance(inner, BlockTriDiag):
        if not _takes_a_shift(inner, jnp.asarray(scalar), definite):
            return None
        size = inner.diagonal.shape[1]
        pieces = rearrange(diagonal, "(b i) -> b i", i=size)
        eye = jnp.eye(size, dtype=diagonal.dtype)
        added = einx.multiply("b i, i j -> b i j", pieces, eye)
        return BlockTriDiag(
            scalar * inner.diagonal + added,
            scalar * inner.sub_diagonal,
            symmetric=inner.symmetric,
        )
    if isinstance(inner, BlockDiag):
        return _add_to_blocks(inner, scalar, diagonal, constant, definite)
    if isinstance(inner, SparseOperator):
        scaled = SparseOperator(
            scalar * inner.values, inner.pattern, tags=inner.tags & {lx.symmetric_tag}
        )
        return scaled.add_diagonal(diagonal)
    if constant is None:
        return None
    if isinstance(inner, Toeplitz):
        return Toeplitz((scalar * inner.column).at[0].add(constant))
    if isinstance(inner, DiagonalizedOperator):
        # W⁻¹ diag(γ) W + c I = W⁻¹ diag(γ + c) W
        return inner.with_eigenvalues(scalar * inner.eigenvalues + constant)
    if isinstance(inner, KroneckerSum):
        # (A_1 + c I) ⊕ A_2
        first = scalar * inner.A + scaled_identity_like(inner.A, constant)
        first = fold_diagonal(first, nonnegative=definite) or first
        return KroneckerSum(first, scalar * inner.B)
    return None


def _takes_a_shift(
    chain: BlockTriDiag, scalar: Float[Array, ""], definite: bool
) -> bool:
    """Whether s K + (something ⪰ 0) may go to the chain's own rules.

    Args:
        chain: The block-tridiagonal K.
        scalar: The scalar s.
        definite: Whether the added part is known to be ⪰ 0.

    Returns:
        ``True`` for a non-symmetric K, which has no Cholesky, and for a real
        symmetric one when s ≥ 0 and the added part ⪰ 0 are known.
    """
    if not chain.symmetric:
        return True
    if jnp.iscomplexobj(chain.diagonal):
        return False
    if concretely_at_least_zero(lx.diagonal(chain), negated=True):
        # −K is a chain too, and not positive definite
        return False
    return definite and concretely_at_least_zero(scalar)


def _has_concrete_zero(base: lx.AbstractLinearOperator) -> bool:
    """Whether a diagonal base has an entry known to be zero."""
    if not isinstance(base, lx.DiagonalLinearOperator):
        return False
    diagonal = base.diagonal
    return not isinstance(diagonal, Tracer) and bool(jnp.any(diagonal == 0))


def _add_to_blocks(
    kernel: BlockDiag,
    scalar: Float[Array, ""],
    diagonal: Float[Array, " N"],
    constant: Float[Array, ""] | None,
    definite: bool,
) -> BlockDiag | None:
    """s blockdiag(A_1, …, A_D) + diag(d), block by block.

    Args:
        kernel: The block-diagonal operator.
        scalar: The scalar s.
        diagonal: The diagonal d.
        constant: The scalar c when d = c 1 is known by type, else ``None``.
        definite: Whether d ≥ 0 is known.

    Returns:
        The sum, or ``None`` when a block is not square.
    """
    if any(block.in_size() != block.out_size() for block in kernel.operators):
        return None
    blocks, start = [], 0
    for block in kernel.operators:
        stop = start + block.in_size()
        if constant is None:
            shift = lx.DiagonalLinearOperator(diagonal[start:stop])
        else:
            shift = scaled_identity_like(block, constant)
        summed = scalar * block + shift
        blocks.append(fold_diagonal(summed, nonnegative=definite) or summed)
        start = stop
    return BlockDiag(*blocks)


def _add_block_diagonal(
    kernel: lx.AbstractLinearOperator,
    blocks: lx.AbstractLinearOperator,
    definite: bool,
) -> BlockTriDiag | None:
    """`BlockTriDiag` plus a `BlockDiag` of the same blocks, or ``None``.

    Args:
        kernel: A block-tridiagonal operator, possibly tagged or scaled.
        blocks: A block-diagonal operator, possibly tagged or scaled.
        definite: Whether the sum, or the added part, is known to be ⪰ 0.

    Returns:
        The sum, or ``None`` for other types or other block sizes.
    """
    scalar, inner = split_scalar(kernel, through_tags=True)
    block_scalar, added = split_scalar(blocks, through_tags=True)
    if not (isinstance(inner, BlockTriDiag) and isinstance(added, BlockDiag)):
        return None
    count, size, _ = inner.diagonal.shape
    shapes = {(block.out_size(), block.in_size()) for block in added.operators}
    if len(added.operators) != count or shapes != {(size, size)}:
        return None
    symmetric = inner.symmetric and all(
        lx.is_symmetric(block) for block in added.operators
    )
    if inner.symmetric and not symmetric:
        # the flag also covers the blocks above the diagonal; leave it dense
        return None
    dtype = inner.diagonal.dtype
    if any(jnp.iscomplexobj(s) for s in (scalar, block_scalar)) and not (
        jnp.issubdtype(dtype, jnp.complexfloating)
    ):
        return None
    definite = definite or is_known_definite(blocks)
    if not _takes_a_shift(inner, jnp.asarray(scalar), definite):
        return None
    scalar = jnp.asarray(scalar, dtype)
    stacked = jnp.stack([block.as_matrix() for block in added.operators])
    diagonal = scalar * inner.diagonal + jnp.asarray(block_scalar, dtype) * stacked
    return BlockTriDiag(diagonal, scalar * inner.sub_diagonal, symmetric=symmetric)
