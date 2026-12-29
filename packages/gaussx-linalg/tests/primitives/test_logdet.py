"""Tests for gaussx_linalg.logdet with structural dispatch."""

from __future__ import annotations

import re

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators import BlockDiag, Kronecker, KroneckerSum
from gaussx_linalg._primitives import logdet, solve
from gaussx_linalg._testing import dense_logdet, tree_allclose


def test_logdet_diagonal(getkey):
    d = jnp.abs(jr.normal(getkey(), (4,))) + 0.1
    op = lx.DiagonalLinearOperator(d)
    assert tree_allclose(logdet(op), dense_logdet(op))


def test_logdet_block_diag(getkey):
    A = lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2)) + 3 * jnp.eye(2))
    B = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3)) + 3 * jnp.eye(3))
    bd = BlockDiag(A, B)
    assert tree_allclose(logdet(bd), dense_logdet(bd))


def test_logdet_kronecker(getkey):
    A = lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2)) + 3 * jnp.eye(2))
    B = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3)) + 3 * jnp.eye(3))
    K = Kronecker(A, B)
    assert tree_allclose(logdet(K), dense_logdet(K), rtol=1e-4)


def test_logdet_kronecker_three_factors(getkey):
    A = lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2)) + 3 * jnp.eye(2))
    B = lx.DiagonalLinearOperator(jnp.abs(jr.normal(getkey(), (2,))) + 0.5)
    C = lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2)) + 3 * jnp.eye(2))
    K = Kronecker(A, B, C)
    assert tree_allclose(logdet(K), dense_logdet(K), rtol=1e-4)


def test_logdet_dense_fallback(getkey):
    mat = jr.normal(getkey(), (3, 3)) + 3 * jnp.eye(3)
    op = lx.MatrixLinearOperator(mat)
    assert tree_allclose(logdet(op), dense_logdet(op))


def test_logdet_filter_jit(getkey):
    d = jnp.abs(jr.normal(getkey(), (4,))) + 0.1
    op = lx.DiagonalLinearOperator(d)

    @eqx.filter_jit
    def f(op):
        return logdet(op)

    assert tree_allclose(f(op), dense_logdet(op))


def _kronecker_sum_factors(key, *tags):
    ka, kb = jr.split(key)
    A = jr.normal(ka, (3, 3)) + 3 * jnp.eye(3)
    B = jr.normal(kb, (4, 4)) + 4 * jnp.eye(4)
    if tags:
        A, B = A + A.T, B + B.T
    return lx.MatrixLinearOperator(A, tags), lx.MatrixLinearOperator(B, tags)


def test_logdet_kronecker_sum_untagged_nonsymmetric(getkey):
    """``eigh`` reads one triangle, so untagged factors take ``eigvals`` (gh-308)."""
    op = KroneckerSum(*_kronecker_sum_factors(getkey()))
    assert tree_allclose(logdet(op), dense_logdet(op))
    # logdet and solve agree on the operator they are given.
    v = jnp.arange(12.0)
    assert tree_allclose(solve(op, v), jnp.linalg.solve(op.as_matrix(), v))


def test_logdet_kronecker_sum_symmetric_keeps_eigh(getkey):
    op = KroneckerSum(*_kronecker_sum_factors(getkey(), lx.symmetric_tag))
    assert tree_allclose(logdet(op), dense_logdet(op))
    jaxpr = str(jax.make_jaxpr(logdet)(op))
    assert re.search(r"\beigh\[", jaxpr)
    assert not re.search(r"\beig\[", jaxpr)


def test_logdet_kronecker_sum_mixed_factors_per_factor(getkey, monkeypatch):
    """A diagonal factor keeps its O(n) path next to a non-symmetric one."""
    D = lx.DiagonalLinearOperator(jnp.arange(1.0, 5.0))
    B = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3)) + 3 * jnp.eye(3))
    op = KroneckerSum(D, B)
    expected = dense_logdet(op)

    def _forbidden(self):
        raise AssertionError("DiagonalLinearOperator.as_matrix called")

    monkeypatch.setattr(lx.DiagonalLinearOperator, "as_matrix", _forbidden)
    result = logdet(op)
    monkeypatch.undo()
    assert tree_allclose(result, expected)


# tags reach the dense fallback (gh-1033)
def _factorisations(function, *args):
    text = jax.jit(function).lower(*args).compile().as_text()
    return text.count("potrf"), text.count("getrf")


def test_tagged_sum_is_factored_once_with_solve():
    x = jnp.linspace(0.0, 1.0, 40)
    K = jnp.exp(-(einx.subtract("i, j -> i j", x, x) ** 2) / 0.02)
    b = jnp.ones(40)

    def tagged(K):
        noise = lx.DiagonalLinearOperator(jnp.full(40, 0.1))
        total = lx.MatrixLinearOperator(K) + noise
        return lx.TaggedLinearOperator(total, lx.positive_semidefinite_tag)

    def pair(K):
        return gaussx_linalg.solve(tagged(K), b), gaussx_linalg.logdet(tagged(K))

    if jax.default_backend() == "cpu":
        assert _factorisations(pair, K) == (1, 0)
    expected = jnp.linalg.slogdet(tagged(K).as_matrix())[1]
    assert jnp.allclose(pair(K)[1], expected, rtol=1e-4)


@pytest.mark.parametrize("tag", [lx.lower_triangular_tag, lx.upper_triangular_tag])
def test_triangular_matrix_needs_no_factorisation(tag):
    dense = rearrange(jnp.arange(16.0) - 5.5, "(i j) -> i j", i=4)
    tril = tag is lx.lower_triangular_tag
    matrix = jnp.tril(dense) if tril else jnp.triu(dense)

    def ours(matrix):
        return gaussx_linalg.logdet(lx.MatrixLinearOperator(matrix, tag))

    assert _factorisations(ours, matrix) == (0, 0)
    assert jnp.allclose(ours(matrix), jnp.linalg.slogdet(matrix)[1], atol=1e-5)
    # also through a wrapper that carries the tag
    wrapped = lx.TaggedLinearOperator(lx.MatrixLinearOperator(matrix), tag)
    assert jnp.allclose(gaussx_linalg.logdet(wrapped), ours(matrix))


def test_logdet_of_a_tagged_product_adds_the_factors():
    """Forming R Rᵀ for a Cholesky would square the condition number of R."""
    Q, _ = jnp.linalg.qr(jr.normal(jr.key(0), (20, 20)))
    root = Q @ jnp.diag(jnp.geomspace(1e-5, 1.0, 20)) @ Q.T
    R = lx.MatrixLinearOperator(root.astype(jnp.float32))
    A = lx.TaggedLinearOperator(R @ R.T, lx.positive_semidefinite_tag)
    expected = 2 * jnp.sum(jnp.log(jnp.geomspace(1e-5, 1.0, 20)))
    assert jnp.allclose(gaussx_linalg.logdet(A), expected, rtol=1e-2)


def test_logdet_of_a_tagged_large_sparse_operator_is_exact():
    """A tag from outside does not switch a sparse operator to an estimate."""
    size = 1100
    index = np.arange(size)
    A = gaussx_linalg.SparseOperator.from_coo(
        index, index, jnp.full(size, 2.0), (size, size)
    )
    tagged = lx.TaggedLinearOperator(A, lx.positive_semidefinite_tag)
    assert jnp.allclose(gaussx_linalg.logdet(tagged), size * jnp.log(2.0), rtol=1e-5)
