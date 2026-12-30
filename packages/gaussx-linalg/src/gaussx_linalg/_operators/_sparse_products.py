"""Products and stacks of sparse matrices, and the entries of structured operators.

A sparse matrix is held as its entries (i, j, [A]_ij). The positions (i, j) of a
product, a power or a stack follow from the positions of the inputs, so they are
found once on the host (NumPy), and only the values are traced:

    [A diag(w) B]_ij = ∑_k [A]_ik w_k [B]_kj

An assembled precision therefore keeps one `SparsityPattern` for every value of its
hyperparameters, and one symbolic Cholesky serves them all.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int

from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._block_tridiag import BlockTriDiag, LowerBlockTriDiag
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._kronecker_sum import KroneckerSum
from gaussx_linalg._operators._sparse import (
    _PLAN_CACHE_SIZE,
    SparseOperator,
    SparsityPattern,
    _canonicalise,
    _pair_with_row,
    _positions,
)
from gaussx_linalg._operators._utils import split_scalar


_Entries = tuple[Int[np.ndarray, " k"], Int[np.ndarray, " k"], Float[Array, " k"]]


def sparse_entries(
    operator: lx.AbstractLinearOperator, *, densify: bool = False
) -> _Entries:
    """Entries (i, j, v) of a structured operator A, read from its structure.

        [A]_ij = ∑ of the values v listed at (i, j)

    The positions depend on the operator's type and shapes only, so they are host
    arrays, and the values may be traced. Both triangles of a symmetric operator are
    listed. The entries are not merged or sorted: a position can appear more than
    once, and then its values sum. `SparseOperator.from_coo` merges them.

    Read without densifying: `SparseOperator`, `BlockDiag`, `BlockTriDiag`,
    `LowerBlockTriDiag`, `Kronecker`, `KroneckerSum`, lineax's diagonal, identity and
    tridiagonal operators, and sums, scalar multiples and tagged versions of these. A
    ``lx.MatrixLinearOperator`` already is dense, so all its entries are listed.

    Args:
        operator: The operator A, of shape (M, N).
        densify: Build A with ``as_matrix()`` and list all M N entries when its
            type is not one of the above.

    Returns:
        Tuple ``(rows, cols, values)`` of the k listed entries.

    Raises:
        TypeError: If the structure of A, or of a part of it, cannot be read and
            ``densify`` is ``False``.

    Examples:
        A Kronecker sum of two path-graph Laplacians on two nodes, the 5-point
        Laplacian of a 2 × 2 raster:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> L = lx.TridiagonalLinearOperator(jnp.ones(2), -jnp.ones(1), -jnp.ones(1))
        >>> laplacian = gaussx_linalg.KroneckerSum(L, L)
        >>> rows, cols, values = gaussx_linalg.sparse_entries(laplacian)
        >>> R = gaussx_linalg.SparseOperator.from_coo(rows, cols, values, (4, 4))
        >>> R.pattern.nnz
        12
        >>> bool(jnp.allclose(R.as_matrix(), laplacian.as_matrix()))
        True
    """
    read = ft.partial(sparse_entries, densify=densify)
    if isinstance(operator, lx.TaggedLinearOperator):
        return read(operator.operator)
    if isinstance(
        operator, lx.MulLinearOperator | lx.DivLinearOperator | lx.NegLinearOperator
    ):
        # c B
        scale, base = split_scalar(operator)
        rows, cols, values = read(base)
        return rows, cols, jnp.asarray(scale * values)
    if isinstance(operator, lx.AddLinearOperator):
        # A + B: both lists, equal positions sum
        return _concatenate([read(operator.operator1), read(operator.operator2)])
    if isinstance(operator, SparseOperator):
        rows, cols, _ = operator.pattern._full
        return rows, cols, operator._full_values()
    if isinstance(operator, lx.DiagonalLinearOperator | lx.IdentityLinearOperator):
        # lineax accepts a rectangular identity
        index = np.arange(min(operator.out_size(), operator.in_size()))
        # lx.diagonal(I) has the default dtype, not the dtype of I
        dtype = jnp.result_type(*jax.tree.leaves(operator.out_structure()))
        return index, index, lx.diagonal(operator)[: index.size].astype(dtype)
    if isinstance(operator, lx.TridiagonalLinearOperator):
        index = np.arange(operator.in_size())
        above, below = index[:-1], index[1:]
        return _concatenate(
            [
                (index, index, operator.diagonal),
                (below, above, operator.lower_diagonal),
                (above, below, operator.upper_diagonal),
            ]
        )
    if isinstance(operator, BlockTriDiag | LowerBlockTriDiag):
        return _block_band_entries(operator)
    if isinstance(operator, BlockDiag):
        return _concatenate(_offset_blocks(operator.operators, densify, by_row=True))
    if isinstance(operator, Kronecker):
        # A_1 ⊗ … ⊗ A_D, folded from the left
        first, *rest = operator.operators
        entries = read(first)
        for factor in rest:
            entries = _kron_entries(entries, read(factor), factor)
        return entries
    if isinstance(operator, KroneckerSum):
        # A ⊗ I + I ⊗ B
        eye_a = lx.IdentityLinearOperator(operator.A.in_structure())
        eye_b = lx.IdentityLinearOperator(operator.B.in_structure())
        return _concatenate(
            [
                _kron_entries(read(operator.A), read(eye_b), eye_b),
                _kron_entries(read(eye_a), read(operator.B), operator.B),
            ]
        )
    if isinstance(operator, lx.MatrixLinearOperator) or densify:
        shape = (operator.out_size(), operator.in_size())
        rows, cols = np.divmod(np.arange(shape[0] * shape[1]), shape[1])
        return rows, cols, operator.as_matrix()[rows, cols]
    raise TypeError(
        f"sparse_entries cannot read the entries of a {type(operator).__name__} "
        "without building it densely. Pass densify=True to allow that."
    )


def sparse_matmul(
    A: SparseOperator,
    B: SparseOperator,
    *,
    weights: Float[Array, " K"] | None = None,
    symmetric: bool = False,
) -> SparseOperator:
    """Sparse product A B, or A diag(w) B with weights.

        [A diag(w) B]_ij = ∑_k [A]_ik w_k [B]_kj

    The pattern of the product and the pairs of entries that meet in it are found on
    the host, once per pair of patterns, and cached; the values are one
    ``segment_sum``. An entry that is zero by cancellation stays in the pattern,
    since the pattern never looks at the values.

    Algorithm:
        1. Pair every entry (i, k) of A with every entry (k, j) of B (host).
        2. Multiply the paired values, and w_k with weights.
        3. Sum the terms that land on the same (i, j).

    Args:
        A: The left factor, of shape (M, K).
        B: The right factor, of shape (K, N).
        weights: The diagonal w. ``None`` means ones.
        symmetric: State that the product is symmetric, such as K diag(w) K for a
            symmetric K, and store its lower triangle only. This is not checked. The
            product of two symmetric matrices is in general not symmetric.

    Returns:
        The product, of shape (M, N). It carries no tag beyond the symmetric one.

    Raises:
        ValueError: If the inner sizes differ, if ``weights`` does not have shape
            (K,), or if ``symmetric=True`` and the product is not square.

    Examples:
        The biharmonic operator of a path of three nodes, L²:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> import gaussx_linalg
        >>> rows, cols = np.array([0, 1, 1, 2, 2]), np.array([0, 0, 1, 1, 2])
        >>> values = jnp.array([1.0, -1.0, 2.0, -1.0, 1.0])
        >>> L = gaussx_linalg.SparseOperator.from_coo(
        ...     rows, cols, values, (3, 3), symmetric=True
        ... )
        >>> gaussx_linalg.sparse_matmul(L, L, symmetric=True).as_matrix().tolist()
        [[2.0, -3.0, 1.0], [-3.0, 6.0, -3.0], [1.0, -3.0, 2.0]]
    """
    n_rows, inner = A.pattern.shape
    if B.pattern.shape[0] != inner:
        raise ValueError(
            f"A has {inner} columns and B has {B.pattern.shape[0]} rows; "
            "they must be equal."
        )
    if weights is not None and weights.shape != (inner,):
        raise ValueError(f"weights must have shape ({inner},), got {weights.shape}.")
    if symmetric and n_rows != B.pattern.shape[1]:
        raise ValueError(
            "symmetric=True needs a square product, got shape "
            f"({n_rows}, {B.pattern.shape[1]})."
        )
    plan = _product_plan(A.pattern, B.pattern, symmetric)
    pattern, a_entry, b_entry, middle, target = plan
    # [A]_ik
    terms = A._full_values()[a_entry]
    if weights is not None:
        # [A]_ik w_k
        terms = terms * weights[middle]
    # [A]_ik w_k [B]_kj
    terms = terms * B._full_values()[b_entry]
    # ∑_k [A]_ik w_k [B]_kj
    values = jax.ops.segment_sum(terms, target, num_segments=pattern.nnz)
    return SparseOperator(values, pattern)


def sparse_power(A: SparseOperator, power: int) -> SparseOperator:
    """Sparse matrix power A^p, by repeated `sparse_matmul`.

        A^p = A A ⋯ A   (p factors)

    On a mesh, the pattern of A^p joins each node to its neighbours up to p edges
    away, so the number of stored entries grows with p.

    Args:
        A: A square sparse matrix.
        power: The exponent p ≥ 1, a Python integer.

    Returns:
        A^p, in the storage of A: a symmetric A gives a symmetric power, stored as
        its lower triangle. It is tagged positive semidefinite when A is.

    Raises:
        ValueError: If A is not square or ``power`` is not a positive integer.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> import gaussx_linalg
        >>> shift = gaussx_linalg.SparseOperator.from_coo(
        ...     np.array([0, 1]), np.array([1, 2]), jnp.ones(2), (3, 3)
        ... )
        >>> gaussx_linalg.sparse_power(shift, 2).as_matrix().tolist()
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    """
    if A.pattern.shape[0] != A.pattern.shape[1]:
        raise ValueError(f"A must be square, got shape {A.pattern.shape}.")
    if not isinstance(power, int | np.integer) or power < 1:
        raise ValueError(f"power must be a positive integer, got {power!r}.")
    result = A
    for _ in range(int(power) - 1):
        # A^(p+1) = A^p A
        result = sparse_matmul(result, A, symmetric=A.pattern.symmetric)
    tags = _shared_psd_tag([A])
    return SparseOperator(result.values, result.pattern, tags=tags)


def sparse_block_diag(
    blocks: Sequence[lx.AbstractLinearOperator], *, densify: bool = False
) -> SparseOperator:
    """Sparse matrix with the given operators on its diagonal.

        blockdiag(A_1, …, A_D)

    Unlike `BlockDiag`, which keeps its blocks apart, this is one `SparseOperator`
    on one pattern, so it can be joined with terms that couple the blocks and
    factorised as a whole: the prior precision of a trend, a season and a map, next
    to the Aᵀ diag(w) A of the readings that see all three.

    Args:
        blocks: The operators A_1, …, A_D, of any type `sparse_entries` reads.
        densify: Passed to `sparse_entries`.

    Returns:
        The block-diagonal matrix. Its lower triangle is stored when every block is
        real and symmetric by ``lx.is_symmetric``; it is tagged positive semidefinite
        when every block is.

    Raises:
        ValueError: If ``blocks`` is empty.
        TypeError: If the structure of a block cannot be read and ``densify`` is
            ``False``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> trend = lx.DiagonalLinearOperator(jnp.array([2.0]))
        >>> chain = gaussx_linalg.BlockTriDiag(
        ...     jnp.array([[[2.0]], [[2.0]]]), jnp.array([[[-1.0]]])
        ... )
        >>> Q = gaussx_linalg.sparse_block_diag([trend, chain])
        >>> Q.as_matrix().tolist()
        [[2.0, 0.0, 0.0], [0.0, 2.0, -1.0], [0.0, -1.0, 2.0]]
        >>> Q.pattern
        SparsityPattern(shape=(3, 3), nnz=4, symmetric=True)
    """
    _require_blocks(blocks)
    rows, cols, values = _concatenate(_offset_blocks(blocks, densify, by_row=True))
    shape = (sum(b.out_size() for b in blocks), sum(b.in_size() for b in blocks))
    # one stored triangle mirrors as A = Aᵀ, which a complex Hermitian block is not
    symmetric = all(lx.is_symmetric(block) for block in blocks)
    symmetric = symmetric and not jnp.iscomplexobj(values)
    if symmetric:
        # both triangles are listed; keep i ≥ j
        keep = np.flatnonzero(rows >= cols)
        rows, cols, values = rows[keep], cols[keep], values[keep]
    return SparseOperator.from_coo(
        rows,
        cols,
        values,
        shape,
        symmetric=symmetric,
        tags=_shared_psd_tag(blocks),
    )


def sparse_hstack(
    blocks: Sequence[lx.AbstractLinearOperator], *, densify: bool = False
) -> SparseOperator:
    """Sparse matrix with the given operators side by side.

        [A_1 | A_2 | … | A_D]

    The observation operator of a sum of fields: with one projector A_d per field,
    [A_1 | … | A_D] maps the stacked fields to the readings, A_1 x_1 + … + A_D x_D.

    Args:
        blocks: The operators A_1, …, A_D, with the same number of rows, of any type
            `sparse_entries` reads.
        densify: Passed to `sparse_entries`.

    Returns:
        The stacked matrix, in general storage.

    Raises:
        ValueError: If ``blocks`` is empty or the numbers of rows differ.
        TypeError: If the structure of a block cannot be read and ``densify`` is
            ``False``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0]))
        >>> B = lx.MatrixLinearOperator(jnp.ones((2, 1)))
        >>> gaussx_linalg.sparse_hstack([A, B]).as_matrix().tolist()
        [[1.0, 0.0, 1.0], [0.0, 2.0, 1.0]]
    """
    _require_blocks(blocks)
    sizes = [block.out_size() for block in blocks]
    if len(set(sizes)) > 1:
        raise ValueError(f"every block must have the same number of rows, got {sizes}.")
    rows, cols, values = _concatenate(_offset_blocks(blocks, densify, by_row=False))
    shape = (sizes[0], sum(block.in_size() for block in blocks))
    return SparseOperator.from_coo(rows, cols, values, shape)


def _require_blocks(blocks: Sequence[lx.AbstractLinearOperator]) -> None:
    """Raise if there is no block to stack.

    Args:
        blocks: The operators to stack.

    Raises:
        ValueError: If ``blocks`` is empty.
    """
    if len(blocks) == 0:
        raise ValueError("at least one block is needed.")


def _shared_psd_tag(blocks: Sequence[lx.AbstractLinearOperator]) -> frozenset[object]:
    """The positive-semidefinite tag if every operator is positive semidefinite.

    Args:
        blocks: The operators.

    Returns:
        A set with the tag, or the empty set.
    """
    if all(lx.is_positive_semidefinite(block) for block in blocks):
        return frozenset({lx.positive_semidefinite_tag})
    return frozenset()


def _concatenate(parts: Sequence[_Entries]) -> _Entries:
    """Join lists of entries.

    Args:
        parts: The lists ``(rows, cols, values)``, one or more.

    Returns:
        One list, in the order given.
    """
    rows, cols, values = zip(*parts, strict=True)
    return np.concatenate(rows), np.concatenate(cols), jnp.concatenate(values)


def _offset_blocks(
    blocks: Sequence[lx.AbstractLinearOperator], densify: bool, *, by_row: bool
) -> list[_Entries]:
    """Entries of each block, moved to its place in the stacked matrix.

    Args:
        blocks: The operators to stack.
        densify: Passed to `sparse_entries`.
        by_row: Whether each block starts below the previous one (block diagonal) or
            level with it (side by side).

    Returns:
        The entries of each block.
    """
    parts, row_start, col_start = [], 0, 0
    for block in blocks:
        rows, cols, values = sparse_entries(block, densify=densify)
        # 64-bit positions: a large stack must not wrap before it is range-checked
        rows, cols = rows.astype(np.int64), cols.astype(np.int64)
        parts.append((rows + row_start, cols + col_start, values))
        row_start += block.out_size() if by_row else 0
        col_start += block.in_size()
    return parts


def _kron_entries(
    left: _Entries, right: _Entries, right_operator: lx.AbstractLinearOperator
) -> _Entries:
    """Entries of A ⊗ B from the entries of A and of B.

        [A ⊗ B]_(i P + r, j Q + s) = [A]_ij [B]_rs,   B of shape (P, Q)

    Args:
        left: Entries of A.
        right: Entries of B.
        right_operator: B, for its shape.

    Returns:
        The entries of A ⊗ B, one per pair.
    """
    a_rows, a_cols, a_values = left
    b_rows, b_cols, b_values = right
    a, b = np.divmod(np.arange(a_rows.size * b_rows.size), max(b_rows.size, 1))
    # 64-bit positions: a large product must not wrap before it is range-checked
    rows = a_rows[a].astype(np.int64) * right_operator.out_size() + b_rows[b]
    cols = a_cols[a].astype(np.int64) * right_operator.in_size() + b_cols[b]
    return rows, cols, a_values[a] * b_values[b]


def _block_band_entries(operator: BlockTriDiag | LowerBlockTriDiag) -> _Entries:
    """Entries of a block-(bi/tri)diagonal operator.

        diagonal blocks A_bb, sub-diagonal blocks A_b,b−1 and, for a
        `BlockTriDiag`, their transposes A_b−1,b = A_b,b−1ᵀ

    Args:
        operator: The operator, with B blocks of size d.

    Returns:
        Its entries, every element of every stored block.
    """
    n_blocks, size, _ = operator.diagonal.shape
    starts = np.arange(n_blocks) * size
    # (r, s) of each element of a block, row-major
    r, s = np.divmod(np.arange(size * size), size)

    def place(start: np.ndarray, within: np.ndarray) -> np.ndarray:
        return np.add.outer(start, within).ravel()

    parts = [
        (
            place(starts, r),
            place(starts, s),
            rearrange(operator.diagonal, "b r s -> (b r s)"),
        )
    ]
    if n_blocks > 1:
        below, above = starts[1:], starts[:-1]
        band = rearrange(operator.sub_diagonal, "b r s -> (b r s)")
        parts.append((place(below, r), place(above, s), band))
        if isinstance(operator, BlockTriDiag):
            parts.append((place(above, s), place(below, r), band))
    return _concatenate(parts)


@ft.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _product_plan(
    a: SparsityPattern, b: SparsityPattern, symmetric: bool
) -> tuple[SparsityPattern, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pattern of A diag(w) B and the pairs of entries that meet in it.

    Entry p = (i, k) of the full A meets every entry q = (k, j) of the full B in row
    k, contributing [A]_p w_k [B]_q to (i, j).

    Args:
        a: Pattern of A.
        b: Pattern of B.
        symmetric: Keep i ≥ j only, for a symmetric product.

    Returns:
        Tuple ``(pattern, p, q, k, target)``: the pattern of the product, the
        indices p, q and k of each contribution, and the stored position it lands
        on.
    """
    a_rows, a_cols, _ = a._full
    b_rows, b_cols, _ = b._full
    # one contribution per entry (i, k) of A and per entry of row k of B
    a_entry, b_entry = _pair_with_row(a_cols, b_rows, b.shape[0])
    row, col = a_rows[a_entry], b_cols[b_entry]
    if symmetric:
        keep = row >= col
        a_entry, b_entry = a_entry[keep], b_entry[keep]
        row, col = row[keep], col[keep]
    shape = (a.shape[0], b.shape[1])
    rows, cols, _ = _canonicalise(row, col, shape, symmetric)
    pattern = SparsityPattern._from_canonical(rows, cols, shape, symmetric)
    return (
        pattern,
        a_entry.astype(np.int32),
        b_entry.astype(np.int32),
        a_cols[a_entry].astype(np.int32),
        _positions(pattern, row, col),
    )
