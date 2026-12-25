"""Tests for the structured submatrix primitive."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import BlockDiag, Kronecker, LowRankUpdate, submatrix
from gaussx_linalg._primitives._submatrix import has_submatrix_rule
from gaussx_linalg._testing import random_pd_matrix, tree_allclose


class TestSubmatrixDiagonal:
    def test_matches_dense(self):
        d = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        op = lx.DiagonalLinearOperator(d)
        full = jnp.diag(d)
        rows = jnp.array([0, 2, 4])
        cols = jnp.array([0, 2, 4])
        assert jnp.allclose(submatrix(op, rows, cols), full[jnp.ix_(rows, cols)])

    def test_off_diagonal_indices_zero(self):
        # Indices chosen so no (row_idx[i], col_idx[j]) pair coincides.
        d = jnp.array([1.0, 2.0, 3.0, 4.0])
        op = lx.DiagonalLinearOperator(d)
        rows = jnp.array([0, 2])
        cols = jnp.array([1, 3])
        assert jnp.allclose(submatrix(op, rows, cols), jnp.zeros((2, 2)))


class TestSubmatrixBlockDiag:
    def test_within_single_block(self, getkey):
        a = random_pd_matrix(getkey(), 4)
        b = random_pd_matrix(getkey(), 3)
        block_diag = BlockDiag(
            lx.MatrixLinearOperator(a, lx.positive_semidefinite_tag),
            lx.MatrixLinearOperator(b, lx.positive_semidefinite_tag),
        )
        full = block_diag.as_matrix()
        rows = jnp.array([4, 5, 6])  # all in second block
        cols = jnp.array([4, 5, 6])
        assert jnp.allclose(
            submatrix(block_diag, rows, cols), full[jnp.ix_(rows, cols)]
        )


# ---------------------------------------------------------------------------
# JIT compatibility & negative indices
# ---------------------------------------------------------------------------


class TestSubmatrixJit:
    def test_block_diag_under_jit(self, getkey):
        import jax

        a = random_pd_matrix(getkey(), 3)
        b = random_pd_matrix(getkey(), 4)
        block_diag = BlockDiag(
            lx.MatrixLinearOperator(a, lx.positive_semidefinite_tag),
            lx.MatrixLinearOperator(b, lx.positive_semidefinite_tag),
        )
        rows = jnp.array([0, 4, 6])
        cols = jnp.array([1, 5, 6])

        jitted = jax.jit(submatrix)
        result = jitted(block_diag, rows, cols)
        expected = block_diag.as_matrix()[jnp.ix_(rows, cols)]
        assert jnp.allclose(result, expected)


class TestNegativeIndices:
    def test_dense_negative_indices_match_ix(self, getkey):
        n = 6
        A = random_pd_matrix(getkey(), n)
        op = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
        rows = jnp.array([-1, 0, -3])
        cols = jnp.array([-2, 1])
        normalized_rows = jnp.where(rows < 0, rows + n, rows)
        normalized_cols = jnp.where(cols < 0, cols + n, cols)
        expected = A[jnp.ix_(normalized_rows, normalized_cols)]
        assert jnp.allclose(submatrix(op, rows, cols), expected)

    def test_diagonal_negative_indices(self):
        d = jnp.array([1.0, 2.0, 3.0, 4.0])
        op = lx.DiagonalLinearOperator(d)
        rows = jnp.array([-1, -2])  # → (3, 2)
        cols = jnp.array([3, -3])  # → (3, 1)
        # (0,0): row=3, col=3 → 4.0 ; (0,1): 3 vs 1 → 0
        # (1,0): row=2, col=3 → 0   ; (1,1): 2 vs 1 → 0
        expected = jnp.array([[4.0, 0.0], [0.0, 0.0]])
        assert jnp.allclose(submatrix(op, rows, cols), expected)

    def test_block_diag_negative_indices_match_dense(self, getkey):
        a = random_pd_matrix(getkey(), 3)
        b = random_pd_matrix(getkey(), 4)
        block_diag = BlockDiag(
            lx.MatrixLinearOperator(a, lx.positive_semidefinite_tag),
            lx.MatrixLinearOperator(b, lx.positive_semidefinite_tag),
        )
        n = 7
        rows = jnp.array([-1, -7, 2])  # → (6, 0, 2)
        cols = jnp.array([-2, -5])  # → (5, 2)
        normalized_rows = jnp.where(rows < 0, rows + n, rows)
        normalized_cols = jnp.where(cols < 0, cols + n, cols)
        expected = block_diag.as_matrix()[jnp.ix_(normalized_rows, normalized_cols)]
        assert jnp.allclose(submatrix(block_diag, rows, cols), expected)


# ---------------------------------------------------------------------------
# LowRankUpdate and lineax wrappers keep structure (gh-379)
# ---------------------------------------------------------------------------

_ROWS = jnp.array([0, 5, 7, -1])
_COLS = jnp.array([1, 5, -2])


def _low_rank(key, *, general=False):
    k1, k2, k3 = jr.split(key, 3)
    U = jr.normal(k1, (9, 3))
    V = jr.normal(k2, (9, 3)) if general else None
    base = lx.DiagonalLinearOperator(jr.uniform(k3, (9,)) + 0.1)
    return LowRankUpdate(base, U, jnp.array([1.0, 0.5, 2.0]), V)


def _kron(key):
    k1, k2 = jr.split(key)
    return Kronecker(
        lx.MatrixLinearOperator(random_pd_matrix(k1, 3)),
        lx.MatrixLinearOperator(random_pd_matrix(k2, 3)),
    )


def _forbid_as_matrix(monkeypatch, *classes):
    for cls in classes:

        def _forbidden(self, cls=cls):
            raise AssertionError(f"{cls.__name__}.as_matrix called")

        monkeypatch.setattr(cls, "as_matrix", _forbidden)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda k: _low_rank(k), id="low_rank_symmetric"),
        pytest.param(lambda k: _low_rank(k, general=True), id="low_rank_general"),
        pytest.param(lambda k: 2.0 * _kron(k), id="mul"),
        pytest.param(lambda k: _kron(k) / 2.0, id="div"),
        pytest.param(lambda k: -_kron(k), id="neg"),
        pytest.param(
            lambda k: (
                _kron(k) + 0.5 * lx.IdentityLinearOperator(_kron(k).in_structure())
            ),
            id="add_identity",
        ),
    ],
)
def test_submatrix_structured_wrappers(monkeypatch, build):
    op = build(jr.key(0))
    expected = op.as_matrix()[jnp.ix_(_ROWS, _COLS)]
    _forbid_as_matrix(monkeypatch, LowRankUpdate, Kronecker)
    result = submatrix(op, _ROWS, _COLS)
    monkeypatch.undo()
    assert tree_allclose(result, expected)


def test_submatrix_traced_indices():
    op = _low_rank(jr.key(0))
    result = eqx.filter_jit(submatrix)(op, _ROWS, _COLS)
    assert tree_allclose(result, op.as_matrix()[jnp.ix_(_ROWS, _COLS)])


def test_submatrix_pytree_structures():
    """PyTree-structured operators: identity and empty selections still work."""
    struct = {
        "a": jax.ShapeDtypeStruct((2,), jnp.float32),
        "b": jax.ShapeDtypeStruct((1,), jnp.float32),
    }
    identity = lx.IdentityLinearOperator(struct)
    rows, cols = jnp.array([0, 2]), jnp.array([2, 1])
    assert jnp.array_equal(
        submatrix(identity, rows, cols), identity.as_matrix()[jnp.ix_(rows, cols)]
    )
    empty = submatrix(identity, jnp.array([], dtype=jnp.int32), cols)
    assert empty.shape == (0, 2)


class _ForeignKernel(lx.MatrixLinearOperator):
    """A matrix-free operator of another library: forming it is an error."""

    def as_matrix(self):
        raise AssertionError("as_matrix called on a registered operator")


class TestSubmatrixRegister:
    rows = jnp.array([4, 0, 3])
    cols = jnp.array([1, 4])

    def test_a_registered_rule_is_used_inside_a_composite(self):
        @submatrix.register(_ForeignKernel)
        def _(operator, row_idx, col_idx):
            return operator.matrix[jnp.ix_(row_idx, col_idx)]

        matrix = random_pd_matrix(jr.key(0), 5)
        noise = lx.DiagonalLinearOperator(jnp.arange(1.0, 6.0))
        operator = 2.0 * _ForeignKernel(matrix) + noise
        expected = 2.0 * matrix + jnp.diag(jnp.arange(1.0, 6.0))
        block = jax.jit(submatrix)(operator, self.rows, self.cols)
        assert tree_allclose(block, expected[jnp.ix_(self.rows, self.cols)])

    def test_has_submatrix_rule_looks_into_the_parts(self):
        dense = lx.MatrixLinearOperator(jnp.eye(4))
        product = lx.FunctionLinearOperator(lambda v: v, dense.in_structure())
        assert has_submatrix_rule(Kronecker(dense, dense))
        assert has_submatrix_rule(LowRankUpdate(-dense / 2.0, jnp.ones((4, 1))))
        assert not has_submatrix_rule(BlockDiag(dense, product))
        assert not has_submatrix_rule(
            lx.TaggedLinearOperator(product, lx.symmetric_tag)
        )
