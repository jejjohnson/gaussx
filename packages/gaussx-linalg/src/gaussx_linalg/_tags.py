"""Structural tags for gaussx operators.

Extends lineax's tag system with tags for Kronecker, block diagonal,
and low-rank structure. These tags enable isinstance-based dispatch
in primitives like ``solve``, ``logdet``, and ``cholesky``.
"""

from __future__ import annotations

import functools as ft

import jax
import jax.numpy as jnp
import lineax as lx


# ---------------------------------------------------------------------------
# GaussX tags — same pattern as lineax._tags._HasRepr
# ---------------------------------------------------------------------------


class _Tag:
    """Singleton tag with a readable repr.

    Args:
        name: The text ``repr`` shows, the tag's public name.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


kronecker_tag = _Tag("kronecker_tag")
"""Operator is a Kronecker product."""

block_diagonal_tag = _Tag("block_diagonal_tag")
"""Operator is block diagonal."""

low_rank_tag = _Tag("low_rank_tag")
"""Operator has low-rank structure (e.g. A₀ + U D Vᵀ)."""

kronecker_sum_tag = _Tag("kronecker_sum_tag")
"""Operator is a Kronecker sum A ⊕ B = A ⊗ I_b + I_a ⊗ B."""

block_tridiagonal_tag = _Tag("block_tridiagonal_tag")
"""Operator is block tridiagonal."""

orthonormal_tag = _Tag("orthonormal_tag")
"""Operator has orthonormal columns, Qᵀ Q = I. A wrong tag is not detected."""

# Q has orthonormal rows, Q Qᵀ = I: what the transpose of a tagged Q has.
_orthonormal_rows_tag = _Tag("_orthonormal_rows_tag")

# Tags that a sum, a shift or a scaling loses.
ORTHONORMAL_TAGS = frozenset({orthonormal_tag, _orthonormal_rows_tag})


@lx.transpose_tags_rules.append
def _(tags: frozenset[object]) -> object | None:
    return _orthonormal_rows_tag if orthonormal_tag in tags else None


@lx.transpose_tags_rules.append
def _(tags: frozenset[object]) -> object | None:
    return orthonormal_tag if _orthonormal_rows_tag in tags else None


# ---------------------------------------------------------------------------
# Re-export lineax tags for unified import
# ---------------------------------------------------------------------------

symmetric_tag = lx.symmetric_tag
diagonal_tag = lx.diagonal_tag
tridiagonal_tag = lx.tridiagonal_tag
unit_diagonal_tag = lx.unit_diagonal_tag
lower_triangular_tag = lx.lower_triangular_tag
upper_triangular_tag = lx.upper_triangular_tag
positive_semidefinite_tag = lx.positive_semidefinite_tag
negative_semidefinite_tag = lx.negative_semidefinite_tag


# ---------------------------------------------------------------------------
# GaussX tag queries
# ---------------------------------------------------------------------------


@ft.singledispatch
def is_kronecker(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` carries the Kronecker tag.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the operator carries the Kronecker tag, else ``False``.

    Examples:
        A Kronecker product A ⊗ A, then a plain dense operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(jnp.eye(2))
        >>> gaussx_linalg.is_kronecker(gaussx_linalg.Kronecker(A, A))
        True
        >>> gaussx_linalg.is_kronecker(A)
        False
    """
    return False


@ft.singledispatch
def is_block_diagonal(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` carries the block-diagonal tag.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the operator carries the block-diagonal tag, else ``False``.

    Examples:
        A block-diagonal operator diag(A, A), then a plain dense operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(jnp.eye(2))
        >>> gaussx_linalg.is_block_diagonal(gaussx_linalg.BlockDiag(A, A))
        True
        >>> gaussx_linalg.is_block_diagonal(A)
        False
    """
    return False


@ft.singledispatch
def is_low_rank(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` carries the low-rank tag.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the operator carries the low-rank tag, else ``False``.

    Examples:
        A low-rank update A₀ + U Uᵀ, then a plain dense operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(jnp.eye(2))
        >>> gaussx_linalg.is_low_rank(gaussx_linalg.LowRankUpdate(A, jnp.ones((2, 1))))
        True
        >>> gaussx_linalg.is_low_rank(A)
        False
    """
    return False


@ft.singledispatch
def is_kronecker_sum(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` carries the Kronecker sum tag.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the operator carries the Kronecker sum tag, else ``False``.

    Examples:
        A Kronecker sum A ⊕ A, then a plain dense operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(jnp.eye(2))
        >>> gaussx_linalg.is_kronecker_sum(gaussx_linalg.KroneckerSum(A, A))
        True
        >>> gaussx_linalg.is_kronecker_sum(A)
        False
    """
    return False


@ft.singledispatch
def is_block_tridiagonal(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` carries the block-tridiagonal tag.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the operator carries the block-tridiagonal tag, else
        ``False``.

    Examples:
        Two 2 × 2 diagonal blocks coupled by one sub-diagonal block, then a plain
        dense operator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> blocks = jnp.stack([jnp.eye(2), jnp.eye(2)])
        >>> operator = gaussx_linalg.BlockTriDiag(blocks, jnp.zeros((1, 2, 2)))
        >>> gaussx_linalg.is_block_tridiagonal(operator)
        True
        >>> gaussx_linalg.is_block_tridiagonal(lx.MatrixLinearOperator(jnp.eye(2)))
        False
    """
    return False


@ft.singledispatch
def is_orthonormal(operator: lx.AbstractLinearOperator) -> bool:
    """Check whether ``operator`` is known to have orthonormal columns.

        Qᵀ Q = I

    Known from ``orthonormal_tag``, or from the parts: a product, a Kronecker
    product and a block-diagonal operator of orthonormal parts are
    orthonormal, and so are −Q and, for a square Q, Qᵀ. Only a **square** Q
    also has Q Qᵀ = I. Then `gaussx_linalg.solve` applies Qᵀ,
    `gaussx_linalg.inv` returns it and `gaussx_linalg.logdet` is 0, none of
    them with a factorisation; a tall Q changes nothing there.

    Q is real: for a complex Q the tag says QᵀQ = I, not QᴴQ = I, and the
    primitives do not use it.

    The tag is a promise that nobody checks at run time. In a test, compare
    ``Q.T.as_matrix() @ Q.as_matrix()`` with the identity. Gradients follow
    the promise too: ``logdet`` has gradient 0 in the entries of Q and
    ``solve`` that of Qᵀ b, both exact for changes that keep Q orthonormal.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` if the columns are known to be orthonormal, else ``False``.

    Examples:
        The eigenvectors of a symmetric matrix:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(
        ...     jnp.array([[2.0, 1.0], [1.0, 2.0]]), lx.symmetric_tag
        ... )
        >>> _, vectors = gaussx_linalg.eig(A)
        >>> Q = lx.MatrixLinearOperator(vectors, gaussx_linalg.orthonormal_tag)
        >>> gaussx_linalg.is_orthonormal(Q), gaussx_linalg.is_orthonormal(A)
        (True, False)
        >>> gaussx_linalg.logdet(Q).item()
        0.0
    """
    return _has_orthonormal_tag(operator)


def _has_orthonormal_tag(operator: lx.AbstractLinearOperator) -> bool:
    """Whether the operator's own tags say that its columns are orthonormal.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` with ``orthonormal_tag``, or for a square operator that is
        the transpose of a tagged one.
    """
    tags = getattr(operator, "tags", frozenset())
    return orthonormal_tag in tags or (
        _orthonormal_rows_tag in tags and operator.in_size() == operator.out_size()
    )


def is_orthogonal(operator: lx.AbstractLinearOperator) -> bool:
    """Whether ``operator`` is real, square and orthonormal, Q⁻¹ = Qᵀ.

    Args:
        operator: Linear operator to inspect.

    Returns:
        ``True`` when solves with it are products with its transpose.
    """
    if operator.in_size() != operator.out_size() or not is_orthonormal(operator):
        return False
    # a complex unitary Q has Q⁻¹ = Qᴴ, not Qᵀ
    leaves = jax.tree.leaves((operator.in_structure(), operator.out_structure()))
    return not any(jnp.issubdtype(leaf.dtype, jnp.complexfloating) for leaf in leaves)


@is_orthonormal.register(lx.IdentityLinearOperator)
def _(operator: lx.IdentityLinearOperator) -> bool:
    # a rectangular identity pads or cuts, and only padding keeps the columns
    return operator.in_size() <= operator.out_size()


@is_orthonormal.register(lx.TaggedLinearOperator)
def _(operator: lx.TaggedLinearOperator) -> bool:
    return _has_orthonormal_tag(operator) or is_orthonormal(operator.operator)


@is_orthonormal.register(lx.NegLinearOperator)
def _(operator: lx.NegLinearOperator) -> bool:
    return is_orthonormal(operator.operator)


@is_orthonormal.register(lx.ComposedLinearOperator)
def _(operator: lx.ComposedLinearOperator) -> bool:
    return is_orthonormal(operator.operator1) and is_orthonormal(operator.operator2)


# ---------------------------------------------------------------------------
# Re-export lineax tag queries for unified import
# ---------------------------------------------------------------------------

is_symmetric = lx.is_symmetric
is_diagonal = lx.is_diagonal
is_tridiagonal = lx.is_tridiagonal
is_lower_triangular = lx.is_lower_triangular
is_upper_triangular = lx.is_upper_triangular
is_positive_semidefinite = lx.is_positive_semidefinite
is_negative_semidefinite = lx.is_negative_semidefinite
