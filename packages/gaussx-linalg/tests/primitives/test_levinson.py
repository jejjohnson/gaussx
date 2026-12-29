"""Exact Toeplitz solve and log-determinant in O(N²) (gh-906).

The covariance is a Matérn-3/2 series with noise, and the reference the dense
one of the same dtype. The file is in the float32 lane.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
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


def test_the_gradients_match_the_dense_ones():
    column = _column(60, noise=0.1)
    rhs = jr.normal(jr.key(0), (60,))

    def score(column):
        return logdet_toeplitz(column) + rhs @ solve_toeplitz(column, rhs)

    def exact(column):
        dense = Toeplitz(column).as_matrix()
        return jnp.linalg.slogdet(dense)[1] + rhs @ jnp.linalg.solve(dense, rhs)

    tolerance = 1e-9 if _x64() else 1e-2
    slope, reference = jax.grad(score)(column), jax.grad(exact)(column)
    assert jnp.linalg.norm(slope - reference) < tolerance * jnp.linalg.norm(reference)
    if _x64():
        along = jnp.cos(jnp.arange(60.0))
        curve, curve_exact = (
            jax.jvp(jax.grad(function), (column,), (along,))[1]
            for function in (score, exact)
        )
        assert tree_allclose(curve, curve_exact, rtol=1e-6)


def test_batches_and_jit():
    columns = jnp.stack([_column(40, 0.1), _column(40, 0.3, 5.0)])
    batch = jr.normal(jr.key(0), (2, 40))
    solutions = jax.jit(jax.vmap(solve_toeplitz))(columns, batch)
    values = jax.jit(jax.vmap(jax.grad(logdet_toeplitz)))(columns)
    for index in range(2):
        single = solve_toeplitz(columns[index], batch[index])
        slope = jax.grad(logdet_toeplitz)(columns[index])
        tolerance = 1e-10 if _x64() else 1e-3
        assert jnp.allclose(solutions[index], single, atol=tolerance)
        assert jnp.allclose(values[index], slope, atol=100 * tolerance)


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
    size = 48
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
    assert definite_toeplitz(system) is None
    rhs = jnp.arange(4.0)
    exact = jnp.linalg.solve(system.as_matrix(), rhs)
    assert jnp.allclose(solve(system, rhs), exact, atol=1e-5)


def test_not_positive_definite_is_nan():
    column = jnp.array([1.0, 2.0, 0.0])
    assert jnp.isnan(logdet_toeplitz(column))
    assert jnp.any(jnp.isnan(solve_toeplitz(column, jnp.ones(3))))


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
