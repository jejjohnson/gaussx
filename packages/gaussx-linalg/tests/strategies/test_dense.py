"""Tests for DenseSolver strategy."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

from gaussx_linalg._operators import LowRankUpdate
from gaussx_linalg._strategies import DenseSolver
from gaussx_linalg._testing import tree_allclose


def test_solve_diagonal(getkey):
    ds = DenseSolver()
    d = jnp.abs(jr.normal(getkey(), (4,))) + 0.1
    op = lx.DiagonalLinearOperator(d)
    v = jr.normal(getkey(), (4,))
    expected = jnp.linalg.solve(op.as_matrix(), v)
    assert tree_allclose(ds.solve(op, v), expected)


def test_solve_low_rank(getkey):
    ds = DenseSolver()
    d = jnp.abs(jr.normal(getkey(), (5,))) + 1.0
    base = lx.DiagonalLinearOperator(d)
    U = jr.normal(getkey(), (5, 2)) * 0.1
    lr = LowRankUpdate(base, U)
    v = jr.normal(getkey(), (5,))
    expected = jnp.linalg.solve(lr.as_matrix(), v)
    assert tree_allclose(ds.solve(lr, v), expected, rtol=1e-4)


def test_logdet_diagonal(getkey):
    ds = DenseSolver()
    d = jnp.abs(jr.normal(getkey(), (4,))) + 0.1
    op = lx.DiagonalLinearOperator(d)
    expected = jnp.linalg.slogdet(op.as_matrix())[1]
    assert tree_allclose(ds.logdet(op), expected)


def test_filter_jit(getkey):
    ds = DenseSolver()
    d = jnp.abs(jr.normal(getkey(), (4,))) + 0.1
    op = lx.DiagonalLinearOperator(d)
    v = jr.normal(getkey(), (4,))

    @eqx.filter_jit
    def f(op, v):
        return ds.solve(op, v), ds.logdet(op)

    sol, ld = f(op, v)
    assert tree_allclose(sol, jnp.linalg.solve(op.as_matrix(), v))
    assert tree_allclose(ld, jnp.linalg.slogdet(op.as_matrix())[1])
