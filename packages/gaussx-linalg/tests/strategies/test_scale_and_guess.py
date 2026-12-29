"""Relative stopping (gh-1030), first guesses (gh-1041), probe tolerance (gh-1036)."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import (
    AutoSolver,
    BBMMSolver,
    CGSolver,
    ComposedSolver,
    DenseSolver,
    KeyedSolver,
    LineaxSolver,
    MINRESSolver,
    SLQLogdet,
    inv_quad_logdet,
    linear_solve,
    linear_solve_with_info,
)
from gaussx_linalg._einx import rearrange, reduce


PSD = lx.positive_semidefinite_tag
ITERATIVE = [CGSolver(), BBMMSolver(), MINRESSolver()]
IDS = ["cg", "bbmm", "minres"]


def _kernel(length, noise=0.05, n=60):
    x = jnp.linspace(0.0, 1.0, n)
    distances = einx.subtract("i, j -> i j", x, x) ** 2
    return jnp.exp(-distances / (2 * length**2)) + noise * jnp.eye(n)


def _rhs(n=60):
    return jr.normal(jr.key(0), (n,))


def _relative_residual(matrix, x, b):
    return jnp.linalg.norm(matrix @ x - b) / jnp.linalg.norm(b)


# -- gh-1030 --


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
@pytest.mark.parametrize("c", [1e-30, 1e-12, 1e-5, 1.0, 1e12, 1e30])
def test_relative_residual_does_not_depend_on_the_size_of_b(solver, c):
    matrix, b = _kernel(0.2), c * _rhs()
    x, info = linear_solve_with_info(
        lx.MatrixLinearOperator(matrix, PSD), b, solver=solver
    )
    assert info.converged
    # every default is at most tol_abs + tol_rel = 2e-3 per entry (float32)
    limit = 3e-3 if b.dtype == jnp.float32 else 5e-4
    # on x / c: the norm of b itself leaves float32's range
    assert _relative_residual(matrix, x / c, _rhs()) <= limit


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
@pytest.mark.parametrize("c", [1e-24, 1e-10, 1e8])
def test_gradient_does_not_depend_on_the_scale_of_the_loss(solver, c):
    b = _rhs()

    def loss(length):
        op = lx.MatrixLinearOperator(_kernel(length), PSD)
        return c * (b @ solver.solve(op, b))

    exact = jax.grad(lambda length: b @ jnp.linalg.solve(_kernel(length), b))(0.2)
    assert jax.grad(loss)(0.2) / c == pytest.approx(float(exact), rel=1e-2)


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
def test_zero_right_hand_side(solver):
    op = lx.MatrixLinearOperator(_kernel(0.2), PSD)
    zero = jnp.zeros(60)
    x, info = linear_solve_with_info(op, zero, solver=solver)
    assert info.converged and jnp.all(x == 0.0)
    gradient = jax.grad(lambda v: jnp.sum(solver.solve(op, v) ** 2))(zero)
    assert jnp.all(gradient == 0.0)


@pytest.mark.parametrize("cls", [CGSolver, BBMMSolver])
def test_an_explicit_atol_stays_absolute(cls):
    op = lx.MatrixLinearOperator(_kernel(0.2), PSD)
    x = cls(atol=1.0).solve(op, 1e-3 * _rhs())
    # |b| < tol_abs everywhere, so the first iterate is accepted
    assert _relative_residual(op.matrix, x, 1e-3 * _rhs()) > 1e-2


# -- gh-1041 --

WITH_GUESS = [
    *ITERATIVE,
    ComposedSolver(CGSolver(), SLQLogdet()),
    KeyedSolver(CGSolver(), jr.key(0)),
    AutoSolver(size_threshold=1),
]


@pytest.mark.parametrize(
    "solver", WITH_GUESS, ids=[*IDS, "composed", "keyed", "auto-cg"]
)
def test_a_good_guess_saves_steps_and_keeps_the_solution(solver):
    op, b = lx.MatrixLinearOperator(_kernel(0.2), PSD), _rhs()
    exact = jnp.linalg.solve(op.matrix, b)
    _, cold = linear_solve_with_info(op, b, solver=solver)
    x, warm = linear_solve_with_info(op, b, solver=solver, initial_guess=1.001 * exact)
    assert warm.converged and warm.iterations < cold.iterations
    assert jnp.linalg.norm(x - exact) <= 2e-2 * jnp.linalg.norm(exact)
    _, done = linear_solve_with_info(op, b, solver=solver, initial_guess=exact)
    assert done.converged and done.iterations <= 1


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
def test_a_bad_guess_is_dropped(solver):
    op, b = lx.MatrixLinearOperator(_kernel(0.2), PSD), _rhs()
    cold = linear_solve(op, b, solver=solver)
    x = linear_solve(op, b, solver=solver, initial_guess=jnp.full(60, 1e6))
    assert jnp.allclose(x, cold)


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
def test_guess_gradients_under_jit_and_vmap(solver):
    b = _rhs()
    guess = 0.99 * jnp.linalg.solve(_kernel(0.2), b)

    def loss(length, v, start):
        op = lx.MatrixLinearOperator(_kernel(length), PSD)
        return b @ linear_solve(op, v, solver=solver, initial_guess=start)

    def dense(length, v):
        return b @ jnp.linalg.solve(_kernel(length), v)

    lengths = jnp.array([0.2, 0.21])
    value = eqx.filter_jit(
        jax.vmap(jax.grad(loss, argnums=(0, 1, 2)), in_axes=(0, None, None))
    )(lengths, b, guess)
    expected = jax.vmap(jax.grad(dense, argnums=(0, 1)), in_axes=(0, None))(lengths, b)
    # BBMM's default tolerance is 1e-4 in float64, 1e-3 in float32
    assert jnp.allclose(value[0], expected[0], rtol=1e-2)
    error = jnp.linalg.norm(value[1] - expected[1]) / jnp.linalg.norm(expected[1])
    assert error <= 2e-2
    assert jnp.all(value[2] == 0.0)


def test_guess_with_a_negative_definite_operator():
    b = _rhs()
    op = lx.MatrixLinearOperator(-_kernel(0.2), lx.negative_semidefinite_tag)
    exact = jnp.linalg.solve(op.matrix, b)
    # through the front door, and straight to lineax's CG, which stores −A
    _, info = linear_solve_with_info(op, b, solver=CGSolver(), initial_guess=exact)
    assert info.iterations <= 1
    stats = CGSolver()._solve_with_stats(op, b, exact)
    assert stats.num_steps <= 1
    assert jnp.allclose(stats.value, exact, rtol=1e-3)


def test_strategies_without_a_first_guess():
    op, b = lx.MatrixLinearOperator(_kernel(0.2), PSD), _rhs()
    for solver in DenseSolver(), LineaxSolver(lx.Cholesky()):
        with pytest.raises(ValueError, match="initial_guess"):
            linear_solve(op, b, solver=solver, initial_guess=b)
    # a direct solve picked by the default strategy ignores it
    x = linear_solve(op, b, initial_guess=b)
    assert jnp.allclose(x, linear_solve(op, b))


@pytest.mark.parametrize("solver", ITERATIVE, ids=IDS)
def test_guess_takes_the_dtype_of_b(solver):
    matrix = _kernel(0.2).astype(jnp.float32)
    b = _rhs().astype(jnp.float32)
    op = lx.MatrixLinearOperator(matrix, PSD)
    x = linear_solve(op, b, solver=solver, initial_guess=jnp.zeros(60))
    assert x.dtype == jnp.float32


# -- gh-1036 --


@pytest.mark.slow  # compiles two gradients under two vmaps
def test_probe_rtol_stays_within_the_spread_between_seeds():
    b = rearrange(_rhs(30), "n -> n 1")
    keys = jr.split(jr.key(1), 8)

    def spread(probe_rtol):
        def logdet(length, noise, key):
            op = lx.MatrixLinearOperator(_kernel(length, noise, 30), PSD)
            solver = BBMMSolver(probe_rtol=probe_rtol)
            return inv_quad_logdet(op, b, strategy=solver, key=key)[1]

        per_key = jax.vmap(jax.value_and_grad(logdet), in_axes=(None, None, 0))
        per_noise = jax.vmap(per_key, in_axes=(None, 0, None))
        return jax.jit(per_noise)(0.1, jnp.array([0.1, 0.01, 0.001]), keys)

    for loose, strict in zip(spread(1e-3), spread(None), strict=True):
        difference = reduce(jnp.abs(loose - strict), "noise seed -> noise", "max")
        assert jnp.all(difference <= 0.1 * jax.vmap(jnp.std)(strict))


def test_probe_rtol_leaves_the_data_solve_alone():
    op, b = lx.MatrixLinearOperator(_kernel(0.2), PSD), rearrange(_rhs(), "n -> n 1")
    run = eqx.filter_jit(inv_quad_logdet)
    strict, reference = run(op, b, strategy=BBMMSolver())
    loose, logdet = run(op, b, strategy=BBMMSolver(probe_rtol=0.1))
    assert jnp.allclose(strict, loose, rtol=1e-6)
    assert jnp.allclose(logdet, reference, rtol=1e-2)
    override = run(op, b, strategy=BBMMSolver(), probe_rtol=0.1)[1]
    assert jnp.allclose(override, logdet, rtol=1e-6)


def test_probe_rtol_out_of_range():
    with pytest.raises(ValueError, match="probe_rtol"):
        BBMMSolver(probe_rtol=2.0)
    # 0 stops at breakdown, as None does, not in the rounding noise after it
    op, b = lx.MatrixLinearOperator(_kernel(0.2), PSD), rearrange(_rhs(), "n -> n 1")
    run = eqx.filter_jit(inv_quad_logdet)
    zero = run(op, b, strategy=BBMMSolver(probe_rtol=0.0))[1]
    assert zero == run(op, b, strategy=BBMMSolver())[1]


# -- gh-1018 --


def _gradient_memory(n):
    x = jnp.linspace(0.0, 1.0, n)

    def loss(length):
        def mv(v):
            # one row at a time, so a product needs O(N) memory
            @jax.checkpoint
            def row(point):
                return jnp.exp(-((point - x) ** 2) / length) @ v

            return jax.lax.map(row, x) + v

        op = lx.FunctionLinearOperator(mv, jax.eval_shape(lambda: x), PSD)
        return SLQLogdet(num_probes=2, lanczos_order=5).logdet(op, key=jr.key(0))

    compiled = jax.jit(jax.grad(loss)).lower(0.1).compile()
    return compiled.memory_analysis().temp_size_in_bytes


def test_slq_gradient_memory_grows_linearly():
    # an N × N table would make it grow four times per doubling
    assert _gradient_memory(2000) <= 2.5 * _gradient_memory(1000)
