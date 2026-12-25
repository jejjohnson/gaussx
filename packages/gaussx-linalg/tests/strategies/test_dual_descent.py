"""Tests for stochastic dual descent (Lin et al., 2024).

`test_strategy_contract` holds the checks every strategy passes: gradients,
vmap, float32 and running out of passes. Here: what only this method claims.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._testing import psd_operator, tree_allclose


_N = 240
_NOISE = 0.1
_X = jnp.linspace(0.0, 12.0, _N)
_B = jnp.sin(_X)


def _gram(lengthscale=1.0):
    gaps = einx.subtract("i, j -> i j", _X, _X)
    return jnp.exp(-0.5 * (gaps / lengthscale) ** 2)


def _system():
    return psd_operator(_gram() + _NOISE * jnp.eye(_N))


def _run(**options):
    options = {"key": jr.key(0), "passes": 60, "batch_size": 20} | options
    return gaussx_linalg.stochastic_dual_descent(_system(), _B, **options)


def test_converges_to_the_dense_solution():
    result = _run(passes=500)
    exact = jnp.linalg.solve(_system().as_matrix(), _B)
    # the float32 lane stops at rounding, near 1e-4 on this κ ≈ 500 system
    assert tree_allclose(result.value, exact, rtol=1e-3, atol=1e-3)
    assert result.residuals[-1] < 1e-3


def test_the_residual_estimate_matches_the_residual():
    result = _run(passes=8)
    residual = jnp.linalg.norm(_system().mv(result.value) - _B) / jnp.linalg.norm(_B)
    # The estimate averages over the pass in which the residual still falls,
    # so with this key it is above the residual, within a factor of ten.
    assert residual < result.residuals[-1] < 10.0 * residual


@pytest.mark.parametrize("batch_size", [3, 20, 120, 240, 1000])
@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_the_chosen_step_length_does_not_diverge(batch_size, momentum):
    # from 80 steps a pass down to one; a diverging run ends far above 1
    result = _run(batch_size=batch_size, momentum=momentum)
    assert result.residuals[-1] < 0.5 * result.residuals[0]


def test_a_step_length_far_above_the_limit_diverges_and_raises():
    step_size = 40.0 * float(_run(passes=1).step_size)
    result = _run(step_size=step_size)
    assert not result.residuals[-1] < 1.0
    solver = gaussx_linalg.StochasticDualDescentSolver(
        jr.key(0), passes=60, batch_size=20, step_size=step_size
    )
    with pytest.raises(eqx.EquinoxRuntimeError):
        solver.solve(_system(), _B)


@pytest.mark.parametrize("seed", range(5))
def test_every_row_is_read_in_every_pass(seed):
    # 240 = 150 + 90: a pass that left 90 rows out would miss the one row that
    # holds the residual, and call x = 0 converged
    unit = jnp.zeros(_N).at[3].set(1.0)
    system = psd_operator(2.0 * jnp.eye(_N))
    result = gaussx_linalg.stochastic_dual_descent(
        system, unit, key=jr.key(seed), passes=3, batch_size=150
    )
    residual = jnp.linalg.norm(system.mv(result.value) - unit)
    # the misses are those of the look-ahead point, not of the average, so a
    # small factor may lie between them; an unread row would make it infinite
    assert residual < 10.0 * result.residuals[-1]


@pytest.mark.parametrize("outlier", [10.0, 1000.0])
def test_one_noisy_reading_does_not_make_it_diverge(outlier):
    noise = jnp.full(_N, _NOISE).at[100].set(outlier)
    system = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(_gram()) + lx.DiagonalLinearOperator(noise),
        lx.positive_semidefinite_tag,
    )
    for seed in range(3):
        result = gaussx_linalg.stochastic_dual_descent(
            system, _B, key=jr.key(seed), passes=20, batch_size=10
        )
        assert result.residuals[-1] < 0.5


@pytest.mark.parametrize("scale", [1e-23, 1e20])
def test_the_scale_of_the_right_hand_side_does_not_matter(scale):
    # squares of these over- or underflow in float32
    vector = (scale * _B).astype(jnp.float32)
    system = psd_operator(_system().as_matrix().astype(jnp.float32))
    result = gaussx_linalg.stochastic_dual_descent(
        system, vector, key=jr.key(0), passes=10, batch_size=20
    )
    unscaled = gaussx_linalg.stochastic_dual_descent(
        system, _B.astype(jnp.float32), key=jr.key(0), passes=10, batch_size=20
    )
    assert jnp.allclose(result.residuals, unscaled.residuals, rtol=1e-2)


def test_a_split_diagonal_gives_the_same_iterates():
    kernel = lx.MatrixLinearOperator(_gram())
    noise = lx.DiagonalLinearOperator(jnp.full(_N, _NOISE))
    system = lx.TaggedLinearOperator(kernel + noise, lx.positive_semidefinite_tag)
    split = gaussx_linalg.stochastic_dual_descent(
        system, _B, key=jr.key(0), passes=5, batch_size=20
    )
    joint = _run(passes=5, step_size=float(split.step_size))
    # the same steps; only the rounding of K v + d v differs
    assert tree_allclose(split.value, joint.value, rtol=1e-3, atol=1e-4)


class _WatchedKernel(lx.MatrixLinearOperator):
    """A kernel operator with a rule of its own for reading entries."""


def test_an_operator_without_readable_rows_is_refused():
    dense = _system()
    products_only = lx.FunctionLinearOperator(
        dense.mv, dense.in_structure(), lx.positive_semidefinite_tag
    )
    with pytest.raises(NotImplementedError, match="FunctionLinearOperator"):
        gaussx_linalg.stochastic_dual_descent(products_only, _B, key=jr.key(0))


def test_vmap_reads_each_batch_once_for_all_right_hand_sides():
    tracers = []

    @gaussx_linalg.submatrix.register(_WatchedKernel)
    def _(operator, row_idx, col_idx):
        # a batched `row_idx` would show as a BatchTracer here
        tracers.append(type(row_idx).__name__)
        return operator.matrix[row_idx][:, col_idx]

    system = _WatchedKernel(
        _gram() + _NOISE * jnp.eye(_N), lx.positive_semidefinite_tag
    )
    solver = gaussx_linalg.StochasticDualDescentSolver(
        jr.key(0), passes=3, batch_size=20, throw=False
    )
    sides = jnp.stack([_B, 2.0 * _B, _B**2])
    solutions = gaussx_linalg.solve_rows(system, sides, solver=solver)
    assert solutions.shape == sides.shape
    assert tracers and "BatchTracer" not in tracers


def test_a_zero_right_hand_side_gives_zero():
    solver = gaussx_linalg.StochasticDualDescentSolver(jr.key(0), passes=2)
    assert tree_allclose(solver.solve(_system(), jnp.zeros(_N)), jnp.zeros(_N))


def test_an_untagged_operator_is_refused():
    solver = gaussx_linalg.StochasticDualDescentSolver(jr.key(0), passes=2)
    untagged = lx.MatrixLinearOperator(_system().as_matrix())
    with pytest.raises(ValueError, match="positive definite"):
        solver.solve(untagged, _B)


def test_it_refuses_a_preconditioner():
    solver = gaussx_linalg.StochasticDualDescentSolver(jr.key(0))
    with pytest.raises(ValueError, match="JacobiPreconditioner"):
        solver.with_preconditioner(gaussx_linalg.JacobiPreconditioner())


def test_compose_solver_adds_a_log_determinant():
    solver = gaussx_linalg.compose_solver(
        gaussx_linalg.StochasticDualDescentSolver(jr.key(0), passes=60, batch_size=20),
        logdet=gaussx_linalg.DenseLogdet(),
    )
    exact = jnp.linalg.slogdet(_system().as_matrix())[1]
    assert jnp.allclose(solver.logdet(_system()), exact, rtol=1e-3)
    weights = jax.jit(lambda s, b: s.solve(_system(), b))(solver, _B)
    # the residual norm is within 1e-2 ‖b‖₂ ≈ 0.11, so no entry is off by more
    assert tree_allclose(_system().mv(weights), _B, atol=0.11)


@pytest.mark.parametrize(
    "options", [{"passes": 0}, {"batch_size": 0}, {"momentum": 1.0}, {"momentum": -0.1}]
)
def test_bad_options_raise(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        _run(**options)
