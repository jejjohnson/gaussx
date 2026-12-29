"""Tridiagonal operators through solve, logdet and cholesky (gh-1034)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg import LowerBlockTriDiag, cholesky, logdet, solve


def _operator(n=7, symmetric=False):
    keys = jr.split(jr.key(0), 3)
    diagonal = 4.0 + jr.normal(keys[0], (n,))
    lower = jr.normal(keys[1], (n - 1,))
    upper = lower if symmetric else jr.normal(keys[2], (n - 1,))
    return lx.TridiagonalLinearOperator(diagonal, lower, upper)


def _forms(operator):
    matrix = lx.MatrixLinearOperator(operator.as_matrix(), lx.tridiagonal_tag)
    identity = lx.IdentityLinearOperator(operator.in_structure())
    return {
        "operator": operator,
        "tagged": lx.TaggedLinearOperator(operator, lx.symmetric_tag),
        "matrix": matrix,
        "sum": operator + identity,
        "multiple": 2.0 * operator,
    }


@pytest.mark.parametrize("form", ["operator", "tagged", "matrix", "sum", "multiple"])
@pytest.mark.parametrize("symmetric", [True, False])
def test_equals_the_dense_reference(form, symmetric):
    operator = _forms(_operator(symmetric=symmetric))[form]
    matrix, b = operator.as_matrix(), jr.normal(jr.key(1), (7,))
    assert jnp.allclose(solve(operator, b), jnp.linalg.solve(matrix, b), atol=1e-5)
    assert jnp.allclose(logdet(operator), jnp.linalg.slogdet(matrix)[1], atol=1e-5)


@pytest.mark.parametrize("n", [1, 2])
def test_small_sizes(n):
    operator, b = _operator(n), jnp.ones(n)
    matrix = operator.as_matrix()
    assert jnp.allclose(solve(operator, b), jnp.linalg.solve(matrix, b), atol=1e-5)
    assert jnp.allclose(logdet(operator), jnp.linalg.slogdet(matrix)[1], atol=1e-5)


def test_zero_diagonal_needs_a_pivot():
    off = jnp.array([1.0, 2.0, 3.0])
    operator = lx.TridiagonalLinearOperator(jnp.zeros(4), off, 0.5 * off)
    matrix, b = operator.as_matrix(), jnp.arange(4.0)
    assert jnp.allclose(solve(operator, b), jnp.linalg.solve(matrix, b), atol=1e-5)
    assert jnp.allclose(logdet(operator), jnp.linalg.slogdet(matrix)[1], atol=1e-5)


def test_singular_operator_has_numpy_semantics():
    singular = lx.TridiagonalLinearOperator(jnp.zeros(3), jnp.zeros(2), jnp.ones(2))
    assert not jnp.all(jnp.isfinite(solve(singular, jnp.ones(3))))
    assert logdet(singular) == -jnp.inf


def test_gradients_under_vmap():
    operator, b = _operator(), jr.normal(jr.key(1), (7,))

    def density(diagonal, solver, logdeterminant):
        A = lx.TridiagonalLinearOperator(
            diagonal, operator.lower_diagonal, operator.upper_diagonal
        )
        return b @ solver(A, b) + logdeterminant(A)

    def ours(diagonal):
        return density(diagonal, solve, logdet)

    def dense(diagonal):
        return density(
            diagonal,
            lambda A, v: jnp.linalg.solve(A.as_matrix(), v),
            lambda A: jnp.linalg.slogdet(A.as_matrix())[1],
        )

    diagonals = jnp.stack([operator.diagonal, operator.diagonal + 1.0])
    got = jax.jit(jax.vmap(jax.grad(ours)))(diagonals)
    assert jnp.allclose(got, jax.jit(jax.vmap(jax.grad(dense)))(diagonals), atol=1e-4)


@pytest.mark.parametrize("n", [2, 7])
def test_cholesky_is_bidiagonal(n):
    operator = lx.TaggedLinearOperator(
        _operator(n, symmetric=True), lx.positive_semidefinite_tag
    )
    factor = cholesky(operator)
    assert isinstance(factor, LowerBlockTriDiag)
    expected = jnp.linalg.cholesky(operator.as_matrix())
    assert jnp.allclose(factor.as_matrix(), expected, atol=1e-5)


@pytest.mark.parametrize("function", ["solve", "logdet", "cholesky"])
def test_nothing_of_n_squared_entries(function):
    n = 1000

    def run(diagonal):
        off = jnp.ones(n - 1, diagonal.dtype)
        A = lx.TaggedLinearOperator(
            lx.TridiagonalLinearOperator(diagonal, off, off),
            lx.positive_semidefinite_tag,
        )
        if function == "solve":
            return solve(A, jnp.ones(n))
        if function == "logdet":
            return logdet(A)
        return cholesky(A).diagonal

    compiled = jax.jit(run).lower(jnp.full(n, 3.0)).compile()
    itemsize = jnp.zeros(()).dtype.itemsize
    assert compiled.memory_analysis().temp_size_in_bytes < n * n * itemsize / 10


def test_auto_solver_keeps_a_large_tridiagonal_system_direct():
    n = 1200
    operator = lx.TaggedLinearOperator(
        lx.TridiagonalLinearOperator(
            jnp.full(n, 2.0 + 1e-3), -jnp.ones(n - 1), -jnp.ones(n - 1)
        ),
        lx.positive_semidefinite_tag,
    )
    b = jnp.ones(n)
    _, info = gaussx_linalg.linear_solve_with_info(operator, b)
    assert info.iterations == 0 and info.converged


def _tagged(operator):
    tags = frozenset({lx.tridiagonal_tag, lx.positive_semidefinite_tag})
    return lx.TaggedLinearOperator(operator, tags)


@pytest.mark.parametrize("kind", ["toeplitz", "sparse", "low_rank", "kronecker"])
def test_a_tag_on_a_gaussx_operator(kind):
    """lineax cannot read the diagonals of these, so they keep their own rules."""
    column = jnp.array([3.0, -1.0, 0.0, 0.0])
    dense = jax.scipy.linalg.toeplitz(column)
    rows, columns = np.nonzero(np.asarray(dense))
    eye = lx.MatrixLinearOperator(jnp.eye(2), lx.positive_semidefinite_tag)
    pair = jnp.array([[2.0, 1.0], [1.0, 2.0]])
    operator = {
        "toeplitz": lambda: gaussx_linalg.Toeplitz(column),
        "sparse": lambda: gaussx_linalg.SparseOperator.from_coo(
            rows, columns, dense[rows, columns], (4, 4)
        ),
        "low_rank": lambda: gaussx_linalg.LowRankUpdate(
            lx.DiagonalLinearOperator(jnp.full(4, 3.0)), jnp.eye(4)[:, :1]
        ),
        "kronecker": lambda: gaussx_linalg.Kronecker(
            eye, lx.MatrixLinearOperator(pair, lx.positive_semidefinite_tag)
        ),
    }[kind]()
    A, dense = _tagged(operator), operator.as_matrix()
    b = jnp.arange(1.0, 5.0)
    assert jnp.allclose(solve(A, b), jnp.linalg.solve(dense, b), atol=1e-4)
    assert jnp.allclose(logdet(A), jnp.linalg.slogdet(dense)[1], atol=1e-4)
    if kind != "sparse":  # a permuted factor, not L itself
        L = cholesky(A).as_matrix()
        assert jnp.allclose(L @ L.T, dense, atol=1e-4)


@pytest.mark.parametrize("noise", ["identity", "diagonal"])
def test_adding_noise_keeps_float32(noise):
    """lineax fills the zeros of a diagonal in the default dtype."""
    T = lx.TridiagonalLinearOperator(
        jnp.full(5, 3.0, jnp.float32), *(-jnp.ones((2, 4), jnp.float32))
    )
    structure = jax.ShapeDtypeStruct((5,), jnp.float32)
    diagonal = {
        "identity": lx.IdentityLinearOperator(structure),
        "diagonal": lx.DiagonalLinearOperator(jnp.ones(5, jnp.float32)),
    }[noise]
    A = _tagged(T + diagonal)
    assert solve(A, jnp.ones(5, jnp.float32)).dtype == jnp.float32
    assert logdet(A).dtype == jnp.float32
    L = cholesky(A).as_matrix()
    assert L.dtype == jnp.float32
    assert jnp.allclose(L @ L.T, A.as_matrix(), atol=1e-5)


@pytest.mark.parametrize("scale", [1e-30, 1e25])
def test_logdet_gradient_at_any_scale(scale):
    diagonal = jnp.linspace(4.0, 4.4, 6)

    def f(diagonal, c=1.0):
        off = jnp.full(5, c)
        return logdet(lx.TridiagonalLinearOperator(diagonal, off, off / 2))

    gradient = scale * jax.grad(f)(scale * diagonal, scale)
    assert jnp.allclose(gradient, jax.grad(f)(diagonal), rtol=1e-4)


def test_cholesky_of_a_negated_tridiagonal_raises():
    T = lx.TridiagonalLinearOperator(jnp.full(3, 2.0), jnp.ones(2), jnp.ones(2))
    with pytest.raises(ValueError, match="positive semi-definite"):
        cholesky(-T)
