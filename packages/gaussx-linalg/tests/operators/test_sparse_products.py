"""Products, powers and stacks of sparse matrices against dense algebra."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg import SparseOperator, SparsityPattern
from gaussx_linalg._einx import rearrange


def _random(seed: int, shape: tuple[int, int], density: float = 0.3) -> SparseOperator:
    """A random matrix with duplicate triplets, an empty row and an empty column."""
    rng = np.random.default_rng(seed)
    k = max(2, int(density * shape[0] * shape[1]))
    # row 1 and column 1 stay empty (up to the diagonal a square pattern adds)
    rows = rng.choice([i for i in range(shape[0]) if i != 1], k)
    cols = rng.choice([j for j in range(shape[1]) if j != 1], k)
    rows, cols = np.r_[rows, rows[:2]], np.r_[cols, cols[:2]]
    return SparseOperator.from_coo(
        rows, cols, jnp.asarray(rng.normal(size=k + 2)), shape
    )


def _random_symmetric(seed: int, n: int) -> SparseOperator:
    A = _random(seed, (n, n))
    return SparseOperator.from_coo(
        A.pattern.rows, A.pattern.cols, A.values, (n, n), symmetric=True
    )


def _dense_from_entries(op, **kwargs):
    rows, cols, values = gaussx_linalg.sparse_entries(op, **kwargs)
    assert isinstance(rows, np.ndarray) and isinstance(cols, np.ndarray)
    out = jnp.zeros((op.out_size(), op.in_size()), values.dtype)
    return out.at[rows, cols].add(values)


def _close(actual, expected):
    # sums of at most tens of terms of order 1 to 10, so tens of roundings of size eps
    eps = float(jnp.finfo(expected.dtype).eps)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=200 * eps)


@pytest.mark.parametrize("weighted", [False, True])
def test_matmul_matches_dense(weighted):
    A, B = _random(0, (5, 7)), _random(1, (7, 4))
    w = jnp.linspace(0.5, 2.0, 7) if weighted else None
    middle = jnp.eye(7) if w is None else jnp.diag(w)
    product = gaussx_linalg.sparse_matmul(A, B, weights=w)
    _close(product.as_matrix(), A.as_matrix() @ middle @ B.as_matrix())


def test_matmul_expands_symmetric_storage():
    """Each factor holds one triangle, and the product of the two is not symmetric."""
    A, B = _random_symmetric(2, 6), _random_symmetric(3, 6)
    product = gaussx_linalg.sparse_matmul(A, B)
    assert not product.pattern.symmetric
    _close(product.as_matrix(), A.as_matrix() @ B.as_matrix())


def test_symmetric_product_stores_one_triangle():
    A = _random_symmetric(4, 6)
    w = jnp.linspace(1.0, 2.0, 6)
    half = gaussx_linalg.sparse_matmul(A, A, weights=w, symmetric=True)
    full = gaussx_linalg.sparse_matmul(A, A, weights=w)
    assert half.pattern.symmetric and half.pattern.nnz < full.pattern.nnz
    _close(half.as_matrix(), full.as_matrix())


@pytest.mark.parametrize("symmetric", [False, True])
def test_gradient_and_jit_match_dense(symmetric):
    """d/dv of a scalar of A diag(w) A, with v the stored values of A."""
    A = _random_symmetric(5, 5) if symmetric else _random(5, (5, 5))
    w = jnp.linspace(0.5, 1.5, 5)
    target = jnp.asarray(np.random.default_rng(6).normal(size=(5, 5)))

    def sparse(values, w):
        op = SparseOperator(values, A.pattern)
        product = gaussx_linalg.sparse_matmul(op, op, weights=w, symmetric=symmetric)
        return jnp.sum(target * product.as_matrix())

    def dense(values, w):
        M = SparseOperator(values, A.pattern).as_matrix()
        return jnp.sum(target * (M @ jnp.diag(w) @ M))

    actual = jax.jit(jax.grad(sparse, argnums=(0, 1)))(A.values, w)
    expected = jax.jit(jax.grad(dense, argnums=(0, 1)))(A.values, w)
    jax.tree.map(_close, actual, expected)


@pytest.mark.parametrize("power", [1, 3])
@pytest.mark.parametrize("symmetric", [False, True])
def test_power_matches_dense(power, symmetric):
    A = _random_symmetric(7, 5) if symmetric else _random(7, (5, 5))
    result = gaussx_linalg.sparse_power(A, power)
    assert result.pattern.symmetric == symmetric
    expected = jnp.linalg.matrix_power(A.as_matrix(), power)
    # as `_close`, with two more products
    np.testing.assert_allclose(
        result.as_matrix(), expected, rtol=0, atol=1e3 * jnp.finfo(expected.dtype).eps
    )


def _path(n: int) -> SparseOperator:
    i = np.arange(n - 1)
    return SparseOperator.from_coo(
        np.r_[np.arange(n), i + 1],
        np.r_[np.arange(n), i],
        jnp.r_[jnp.full(n, 2.0), -jnp.ones(n - 1)],
        (n, n),
        symmetric=True,
        tags=lx.positive_semidefinite_tag,
    )


def _block_tridiag() -> gaussx_linalg.BlockTriDiag:
    rng = np.random.default_rng(8)
    # non-symmetric diagonal and sub-diagonal blocks: a transposed read shows
    return gaussx_linalg.BlockTriDiag(
        jnp.asarray(rng.normal(size=(3, 2, 2))),
        jnp.asarray(rng.normal(size=(2, 2, 2))),
        symmetric=False,
    )


STRUCTURED = {
    "diagonal": lambda: lx.DiagonalLinearOperator(jnp.arange(1.0, 4.0)),
    "identity": lambda: lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), float)),
    "tridiagonal": lambda: lx.TridiagonalLinearOperator(
        jnp.ones(4), jnp.arange(3.0), -jnp.arange(1.0, 4.0)
    ),
    "matrix": lambda: lx.MatrixLinearOperator(
        rearrange(jnp.arange(6.0), "(m n) -> m n", m=2)
    ),
    "symmetric_sparse": lambda: _path(4),
    "block_tridiag": _block_tridiag,
    "one_block": lambda: gaussx_linalg.BlockTriDiag(
        jnp.ones((1, 2, 2)), jnp.zeros((0, 2, 2))
    ),
    "lower_block_tridiag": lambda: gaussx_linalg.LowerBlockTriDiag(
        jnp.ones((3, 2, 2)), rearrange(jnp.arange(8.0), "(b r s) -> b r s", b=2, r=2)
    ),
    "block_diag": lambda: gaussx_linalg.BlockDiag(_random(9, (3, 2)), _path(3)),
    "kronecker": lambda: gaussx_linalg.Kronecker(
        _random(10, (3, 2)), _path(2), _random(11, (2, 4))
    ),
    "kronecker_sum": lambda: gaussx_linalg.KroneckerSum(_path(3), _block_tridiag()),
    "scaled": lambda: lx.TaggedLinearOperator(
        -(2.0 * _path(3)) / 4.0, lx.symmetric_tag
    ),
    "sum": lambda: _path(3) + lx.DiagonalLinearOperator(jnp.ones(3)),
}


@pytest.mark.parametrize("name", STRUCTURED)
def test_entries_match_as_matrix(name):
    op = STRUCTURED[name]()
    _close(_dense_from_entries(op), op.as_matrix())


def test_unreadable_structure_raises_unless_densified():
    op = lx.FunctionLinearOperator(lambda x: 2.0 * x, jax.ShapeDtypeStruct((2,), float))
    with pytest.raises(TypeError, match="densify=True"):
        gaussx_linalg.sparse_entries(op)
    # also when it sits inside a structure that can be read
    nested = gaussx_linalg.Kronecker(_path(2), op)
    with pytest.raises(TypeError, match="FunctionLinearOperator"):
        gaussx_linalg.sparse_block_diag([nested])
    _close(_dense_from_entries(nested, densify=True), nested.as_matrix())


def test_block_diag_is_symmetric_only_if_every_block_is():
    chain = gaussx_linalg.KroneckerSum(_path(2), _path(3))
    symmetric = gaussx_linalg.sparse_block_diag([_path(3), chain])
    assert symmetric.pattern.symmetric
    dense = jax.scipy.linalg.block_diag(_path(3).as_matrix(), chain.as_matrix())
    _close(symmetric.as_matrix(), dense)

    A = _random(12, (3, 2))
    general = gaussx_linalg.sparse_block_diag([_path(3), A])
    assert not general.pattern.symmetric
    dense = jax.scipy.linalg.block_diag(_path(3).as_matrix(), A.as_matrix())
    _close(general.as_matrix(), dense)


def test_block_diag_keeps_the_psd_tag_only_if_every_block_has_it():
    untagged = _random_symmetric(13, 3)
    both = gaussx_linalg.sparse_block_diag([_path(2), _path(3)])
    one = gaussx_linalg.sparse_block_diag([_path(2), untagged])
    assert lx.is_positive_semidefinite(both)
    assert not lx.is_positive_semidefinite(one)


def test_hermitian_block_is_not_mirrored():
    """A stored triangle mirrors without the conjugate, so both are stored."""
    H = jnp.array([[2.0, 1.0j], [-1.0j, 2.0]])
    rows, cols = np.divmod(np.arange(4), 2)
    A = SparseOperator.from_coo(
        rows, cols, H[rows, cols], (2, 2), tags=lx.positive_semidefinite_tag
    )
    _close(gaussx_linalg.sparse_block_diag([A]).as_matrix(), H)


def test_rectangular_identity_stays_in_its_block():
    small, large = (jax.ShapeDtypeStruct((n,), jnp.float32) for n in (3, 4))
    for eye in (
        lx.IdentityLinearOperator(large, small),
        lx.IdentityLinearOperator(small, large),
    ):
        stacked = gaussx_linalg.sparse_block_diag([eye, _path(2)])
        dense = jax.scipy.linalg.block_diag(eye.as_matrix(), _path(2).as_matrix())
        _close(stacked.as_matrix(), dense)


def test_shape_beyond_32_bit_indices_raises():
    wide = SparseOperator.from_coo([0], [5], jnp.ones(1), (1, 2**30))
    with pytest.raises(ValueError, match="32-bit"):
        gaussx_linalg.sparse_hstack([wide, wide, wide])


def test_hstack_matches_dense():
    A, B = _random(14, (4, 3)), lx.DiagonalLinearOperator(jnp.arange(4.0))
    stacked = gaussx_linalg.sparse_hstack([A, B])
    _close(stacked.as_matrix(), jnp.hstack([A.as_matrix(), B.as_matrix()]))


def test_assembled_pattern_does_not_depend_on_the_values():
    """One pattern for every hyperparameter, traced or not."""
    patterns = []

    @jax.jit
    def assembled(kappa):
        K = gaussx_linalg.KroneckerSum(_path(2), _path(3))
        Q = SparseOperator.from_coo(*gaussx_linalg.sparse_entries(kappa * K), (6, 6))
        Q = gaussx_linalg.sparse_block_diag([gaussx_linalg.sparse_power(Q, 2), K])
        patterns.append(Q.pattern)
        return jnp.sum(Q.as_matrix() ** 2)

    assembled(1.0)
    jax.jit(jax.grad(lambda kappa: assembled(kappa)))(0.0)
    assert all(isinstance(pattern, SparsityPattern) for pattern in patterns)
    assert len(set(patterns)) == 1


def test_float32_stays_float32():
    A = SparseOperator(_path(3).values.astype(jnp.float32), _path(3).pattern)
    w = jnp.ones(3, jnp.float32)
    chain = gaussx_linalg.KroneckerSum(A, A)
    assert gaussx_linalg.sparse_matmul(A, A, weights=w).values.dtype == jnp.float32
    assert gaussx_linalg.sparse_power(A, 2).values.dtype == jnp.float32
    assert gaussx_linalg.sparse_block_diag([A, 2.0 * chain]).values.dtype == jnp.float32


def test_bad_arguments_raise():
    A, B = _random(15, (3, 4)), _random(16, (3, 4))
    square = _path(3)
    with pytest.raises(ValueError, match="A has 4 columns"):
        gaussx_linalg.sparse_matmul(A, B)
    with pytest.raises(ValueError, match="weights must have shape"):
        gaussx_linalg.sparse_matmul(square, square, weights=jnp.ones(4))
    with pytest.raises(ValueError, match="square product"):
        gaussx_linalg.sparse_matmul(square, A, symmetric=True)
    with pytest.raises(ValueError, match="must be square"):
        gaussx_linalg.sparse_power(A, 2)
    with pytest.raises(ValueError, match="positive integer"):
        gaussx_linalg.sparse_power(square, 0)
    with pytest.raises(ValueError, match="same number of rows"):
        gaussx_linalg.sparse_hstack([A, _random(17, (5, 2))])
    with pytest.raises(ValueError, match="at least one block"):
        gaussx_linalg.sparse_block_diag([])
