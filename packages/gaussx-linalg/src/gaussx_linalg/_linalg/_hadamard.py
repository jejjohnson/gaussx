"""Elementwise product of two operators, with the structure that survives it."""

from __future__ import annotations

import lineax as lx

from gaussx_linalg._operators._definite import is_known_definite
from gaussx_linalg._operators._hadamard_product import HadamardProduct
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._primitives._cholesky import warn_dense_fallback
from gaussx_linalg._primitives._diag import diag


def hadamard_product(
    A: lx.AbstractLinearOperator, B: lx.AbstractLinearOperator
) -> lx.AbstractLinearOperator:
    """The elementwise product A ∘ B of two operators, keeping structure.

        [A ∘ B]_mn = A_mn B_mn

    Dispatches on structure before the dense fallback:

    - A diagonal A or B gives diag(diag(A) ∘ diag(B)).
    - `gaussx_linalg.Kronecker` products with factors of the same sizes:
      (A_1 ⊗ A_2) ∘ (B_1 ⊗ B_2) = (A_1 ∘ B_1) ⊗ (A_2 ∘ B_2).
    - A `gaussx_linalg.LowRankUpdate` B = B₀ + U diag(d) Vᵀ:
      A ∘ B₀ plus a `gaussx_linalg.HadamardProduct`, which costs one product
      with A per column of U.

    Any other pair is formed as a dense matrix, with a
    `gaussx_linalg.DenseFallbackWarning` unless both already are. If one of
    them is close to a low-rank matrix R Rᵀ (see `gaussx_linalg.root_decomposition`),
    ``HadamardProduct(A, R)`` avoids that.

    The result is tagged symmetric, and positive semidefinite, when both
    operators are (Schur's product theorem). Not to be confused with the
    Walsh-Hadamard transform, `gaussx_sketch.hadamard_transform`.

    Args:
        A: The first operator, M × N.
        B: The second operator, M × N.

    Returns:
        The operator A ∘ B.

    Raises:
        ValueError: If the operators differ in shape.

    Examples:
        A space × time covariance times another stays a Kronecker product:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> psd = lx.positive_semidefinite_tag
        >>> space = lx.MatrixLinearOperator(jnp.array([[1.0, 0.5], [0.5, 1.0]]), psd)
        >>> time = lx.MatrixLinearOperator(jnp.array([[1.0, 0.2], [0.2, 1.0]]), psd)
        >>> A = gaussx_linalg.Kronecker(space, time)
        >>> P = gaussx_linalg.hadamard_product(A, A)
        >>> type(P).__name__, lx.is_positive_semidefinite(P)
        ('Kronecker', True)
        >>> round(float(P.as_matrix()[0, 2]), 4)
        0.25
    """
    shape_a = (A.out_size(), A.in_size())
    shape_b = (B.out_size(), B.in_size())
    if shape_a != shape_b:
        raise ValueError(
            "hadamard_product needs operators of one shape, got "
            f"{shape_a} and {shape_b}."
        )
    tags = _product_tags(A, B)
    product = _structured_product(_without_tags(A), _without_tags(B))
    if product is None:
        if not (_is_stored(A) and _is_stored(B)):
            warn_dense_fallback(
                "hadamard_product(A, B) has no structure to keep here and forms "
                "both matrices; HadamardProduct(A, R) takes a low-rank B = R Rᵀ "
                "without that."
            )
        # A ∘ B, dense
        return lx.MatrixLinearOperator(A.as_matrix() * B.as_matrix(), tags)
    # a Kronecker product already knows them from its factors
    if lx.is_positive_semidefinite(product) or not tags:
        return product
    return lx.TaggedLinearOperator(product, tags)


def _structured_product(
    A: lx.AbstractLinearOperator, B: lx.AbstractLinearOperator
) -> lx.AbstractLinearOperator | None:
    """A ∘ B by the first structural rule that matches, or ``None``.

    Args:
        A: The first operator, without its outer tags.
        B: The second operator, likewise.

    Returns:
        The structured product, untagged.
    """
    square = A.in_size() == A.out_size()
    if square and (lx.is_diagonal(A) or lx.is_diagonal(B)):
        # diag(A) ∘ diag(B)
        return lx.DiagonalLinearOperator(diag(A) * diag(B))
    if (
        isinstance(A, Kronecker)
        and isinstance(B, Kronecker)
        and _factor_shapes(A) == _factor_shapes(B)
    ):
        # (A_1 ∘ B_1) ⊗ … ⊗ (A_D ∘ B_D)
        return Kronecker(
            *(
                hadamard_product(a, b)
                for a, b in zip(A.operators, B.operators, strict=True)
            )
        )
    if isinstance(A, LowRankUpdate) and not isinstance(B, LowRankUpdate):
        A, B = B, A
    if isinstance(B, LowRankUpdate):
        # A ∘ B₀
        base = hadamard_product(A, B.base)
        # A ∘ (U diag(d) Vᵀ)
        return base + HadamardProduct(A, B.U * B.d, B.V)
    return None


def _without_tags(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    """The operator inside any number of ``TaggedLinearOperator`` wrappers.

    Args:
        operator: The operator.

    Returns:
        The wrapped operator. One tagged diagonal is returned as it is, so
        that the tag is not lost.
    """
    while isinstance(operator, lx.TaggedLinearOperator) and not (
        lx.is_diagonal(operator) and not lx.is_diagonal(operator.operator)
    ):
        operator = operator.operator
    return operator


def _is_stored(operator: lx.AbstractLinearOperator) -> bool:
    """Whether the operator is a stored dense matrix, possibly tagged.

    Args:
        operator: The operator.

    Returns:
        ``True`` when ``as_matrix`` forms nothing new.
    """
    return isinstance(_without_tags(operator), lx.MatrixLinearOperator)


def _factor_shapes(operator: Kronecker) -> list[tuple[int, int]]:
    """Shapes of the factors of a Kronecker product, in order.

    Args:
        operator: The Kronecker product.

    Returns:
        ``(rows, columns)`` per factor.
    """
    return [(factor.out_size(), factor.in_size()) for factor in operator.operators]


def _product_tags(
    A: lx.AbstractLinearOperator, B: lx.AbstractLinearOperator
) -> frozenset[object]:
    """Tags that hold for A ∘ B because they hold for both.

    Args:
        A: The first operator.
        B: The second operator.

    Returns:
        The symmetric and positive semidefinite tags, where they apply.
    """
    rules = (
        (lx.is_symmetric, lx.symmetric_tag),
        (is_known_definite, lx.positive_semidefinite_tag),
    )
    return frozenset(tag for query, tag in rules if query(A) and query(B))
