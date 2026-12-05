"""Tests for quadratic_form and add_jitter."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import lineax as lx

from gaussx_linalg import add_jitter, quadratic_form
from gaussx_linalg._testing import random_pd_matrix, tree_allclose


def test_quadratic_form_diagonal():
    d = jnp.array([2.0, 3.0, 4.0])
    x = jnp.array([1.0, 2.0, 3.0])
    op = lx.DiagonalLinearOperator(d)
    result = quadratic_form(op, x)
    expected = jnp.sum(x**2 / d)
    assert tree_allclose(result, expected)


def test_quadratic_form_dense(getkey):
    mat = random_pd_matrix(getkey(), 4)
    x = jr.normal(getkey(), (4,))
    op = lx.MatrixLinearOperator(mat)
    result = quadratic_form(op, x)
    expected = x @ jnp.linalg.solve(mat, x)
    assert tree_allclose(result, expected, rtol=1e-5)


def test_add_jitter(getkey):
    N = 4
    mat = random_pd_matrix(getkey(), N)
    op = lx.MatrixLinearOperator(mat)
    jittered = add_jitter(op, jitter=1e-3)
    expected = mat + 1e-3 * jnp.eye(N)
    assert tree_allclose(jittered.as_matrix(), expected, rtol=1e-6)


def test_add_jitter_default():
    d = jnp.array([1.0, 2.0, 3.0])
    op = lx.DiagonalLinearOperator(d)
    jittered = add_jitter(op)
    expected = jnp.diag(d) + 1e-6 * jnp.eye(3)
    assert tree_allclose(jittered.as_matrix(), expected, atol=1e-10)
