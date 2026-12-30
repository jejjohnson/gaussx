"""Toeplitz solve and log-determinant in O(N²) (gh-906).

The covariance is a Matérn-3/2 series with noise, and the reference the dense
one of the same dtype. The file is in the float32 lane.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

from gaussx_linalg import AutoSolver, Kronecker, Toeplitz, logdet, solve
from gaussx_linalg._primitives._levinson import (
    definite_toeplitz,
    logdet_toeplitz,
    solve_toeplitz,
)
from gaussx_linalg._testing import tree_allclose


_PSD = lx.positive_semidefinite_tag


def _x64() -> bool:
    return jnp.zeros(()).dtype == jnp.float64


def _column(size, noise=0.01, length=20.0):
    lags = jnp.arange(size) / length
    return ((1 + lags) * jnp.exp(-lags)).at[0].add(noise)


@pytest.mark.parametrize("size", [1, 2, 3, 256])
def test_solve_and_logdet_match_the_dense_ones(size):
    column = _column(size)
    dense = Toeplitz(column).as_matrix()
    rhs = jr.normal(jr.key(0), (size,))
    tolerance = 1e-9 if _x64() else 2e-3
    solution = solve_toeplitz(column, rhs)
    exact = jnp.linalg.solve(dense, rhs)
    assert jnp.linalg.norm(solution - exact) < tolerance * jnp.linalg.norm(exact)
    reference = jnp.linalg.slogdet(dense)[1]
    assert jnp.allclose(logdet_toeplitz(column), reference, rtol=tolerance)


_RHS = jr.normal(jr.key(0), (60,))


def _score(column):
    return logdet_toeplitz(column) + _RHS @ solve_toeplitz(column, _RHS)


def _dense_score(column):
    dense = Toeplitz(column).as_matrix()
    return jnp.linalg.slogdet(dense)[1] + _RHS @ jnp.linalg.solve(dense, _RHS)


def test_the_gradient_matches_the_dense_one():
    column = _column(60, noise=0.1)
    tolerance = 1e-9 if _x64() else 1e-2
    slope = jax.jit(jax.grad(_score))(column)
    reference = jax.jit(jax.grad(_dense_score))(column)
    assert jnp.linalg.norm(slope - reference) < tolerance * jnp.linalg.norm(reference)


@pytest.mark.x64_only(reason="a second derivative loses too many digits in float32")
def test_the_second_derivative_matches_the_dense_one():
    column, along = _column(60, noise=0.1), jnp.cos(jnp.arange(60.0))

    def curve(function):
        return jax.jit(lambda t: jax.jvp(jax.grad(function), (t,), (along,))[1])(column)

    assert tree_allclose(curve(_score), curve(_dense_score), rtol=1e-6)


def test_batches_and_jit():
    columns = jnp.stack([_column(40, 0.1), _column(40, 0.3, 5.0)])
    batch = jr.normal(jr.key(0), (2, 40))
    solutions = jax.jit(jax.vmap(solve_toeplitz))(columns, batch)
    tolerance = 1e-10 if _x64() else 1e-3
    for column, rhs, solution in zip(columns, batch, solutions, strict=True):
        assert jnp.allclose(solution, solve_toeplitz(column, rhs), atol=tolerance)


def test_batches_of_gradients():
    columns = jnp.stack([_column(40, 0.1), _column(40, 0.3, 5.0)])
    slope = jax.grad(logdet_toeplitz)
    batch = jax.jit(jax.vmap(slope))(columns)
    tolerance = 1e-8 if _x64() else 1e-1
    for column, expected in zip(columns, batch, strict=True):
        assert jnp.allclose(jax.jit(slope)(column), expected, atol=tolerance)


def _wrapped(name, column):
    plain = Toeplitz(column)
    noise = 0.5 * lx.IdentityLinearOperator(plain.in_structure())
    return {
        "tagged_itself": Toeplitz(column, tags=_PSD),
        "tagged_outside": lx.TaggedLinearOperator(plain, _PSD),
        "plus_noise": lx.TaggedLinearOperator(plain + noise, _PSD),
        "scaled": 3.0 * Toeplitz(column, tags=_PSD),
        "kronecker": Kronecker(Toeplitz(column, tags=_PSD), Toeplitz(jnp.ones(1))),
    }[name]


@pytest.mark.parametrize(
    "name", ["tagged_itself", "tagged_outside", "plus_noise", "scaled", "kronecker"]
)
def test_dispatch_forms_no_dense_matrix(name):
    size = 1001
    system = _wrapped(name, _column(size))
    rhs = jr.normal(jr.key(0), (size,))
    dense = system.as_matrix()
    tolerance = 1e-9 if _x64() else 3e-3
    exact = jnp.linalg.solve(dense, rhs)
    error = jnp.linalg.norm(solve(system, rhs) - exact) / jnp.linalg.norm(exact)
    assert error < tolerance
    assert jnp.allclose(logdet(system), jnp.linalg.slogdet(dense)[1], rtol=tolerance)
    text = str(jax.make_jaxpr(lambda b: (solve(system, b), logdet(system)))(rhs))
    assert f"[{size},{size}]" not in text


def test_an_indefinite_toeplitz_keeps_the_pivoted_solve():
    column = jnp.array([0.0, 1.0, 0.0, 0.0])  # a zero leading minor
    system = Toeplitz(column)
    assert definite_toeplitz(Toeplitz(jnp.zeros(2000))) is None
    rhs = jnp.arange(4.0)
    exact = jnp.linalg.solve(system.as_matrix(), rhs)
    assert jnp.allclose(solve(system, rhs), exact, atol=1e-5)


def test_not_positive_definite_raises():
    with pytest.raises(Exception, match="not positive definite"):
        logdet_toeplitz(jnp.array([1.0, 2.0, 0.0]))
    with pytest.raises(Exception, match="not positive definite"):
        # singular, and b is not in its range
        solve_toeplitz(jnp.array([1.0, 1.0]), jnp.array([1.0, 2.0]))


def test_a_periodic_series_is_solved_or_raises():
    """Many partial correlations near ±1: Levinson's recursion alone is lost."""
    # by NumPy: a phase rounded to float32 makes the matrix indefinite
    phase = np.pi * np.arange(1500) / 50
    tide = jnp.asarray(np.exp(-2 * np.sin(phase) ** 2))
    rhs = jr.normal(jr.key(0), (1500,))
    # the recursion breaks down here, and CG solves it from zero
    column = tide.at[0].add(1e-10 if _x64() else 1e-4)
    factor = jnp.linalg.cholesky(Toeplitz(column).as_matrix())
    exact = jax.scipy.linalg.cho_solve((factor, True), rhs)
    error = jnp.linalg.norm(solve_toeplitz(column, rhs) - exact)
    # the condition number is 7e6 in float32 and 7e12 in float64
    assert error < (1e-2 if _x64() else 0.2) * jnp.linalg.norm(exact)
    with pytest.raises(Exception, match="too close to singular"):
        logdet_toeplitz(column)
    # with more noise it does not, and is as good as a dense factor
    column = tide.at[0].add(1e-6 if _x64() else 1e-2)
    factor = jnp.linalg.cholesky(Toeplitz(column).as_matrix())
    exact = 2 * jnp.sum(jnp.log(jnp.diagonal(factor)))
    assert jnp.allclose(logdet_toeplitz(column), exact, atol=1e-4 if _x64() else 0.2)


def test_a_short_series_keeps_the_dense_factor():
    assert definite_toeplitz(Toeplitz(jnp.ones(1000), tags=_PSD)) is None
    assert definite_toeplitz(Toeplitz(jnp.ones(1001), tags=_PSD)) is not None


def test_a_long_series_goes_to_preconditioned_cg(monkeypatch):
    from gaussx_linalg._strategies import _auto

    column = _column(1500, noise=0.02, length=50.0)
    system = Toeplitz(column, tags=_PSD)
    rhs = jr.normal(jr.key(0), (1500,))
    short = AutoSolver()
    assert type(short._get_strategy(system)).__name__ == "DenseSolver"
    exact = short.solve(system, rhs)
    monkeypatch.setattr(_auto, "_LONG_SERIES", 1000)
    stats = short._solve_with_stats(system, rhs)
    assert stats.success
    # the issue: 18 steps instead of 676
    assert stats.num_steps < 30
    error = jnp.linalg.norm(stats.value - exact) / jnp.linalg.norm(exact)
    assert error < (1e-3 if _x64() else 1e-2)
