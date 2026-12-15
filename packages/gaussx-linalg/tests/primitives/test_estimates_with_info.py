"""diag_inv_with_info, diag_with_info and trace_with_info (gh-957)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import (
    BlockDiag,
    diag,
    diag_inv,
    diag_inv_with_info,
    diag_with_info,
    trace,
    trace_with_info,
)
from gaussx_linalg._einx import reduce
from gaussx_linalg._testing import random_pd_matrix


def _matrix_free(matrix: jax.Array) -> lx.AbstractLinearOperator:
    structure = jax.ShapeDtypeStruct((matrix.shape[0],), matrix.dtype)
    return lx.FunctionLinearOperator(lambda v: matrix @ v, structure)


def _spd(size: int, seed: int) -> jax.Array:
    return random_pd_matrix(jr.key(seed), size) + size * jnp.eye(size)


def _sample_sd(values: jax.Array) -> jax.Array:
    """Sample standard deviation over the first (seed) axis."""
    count = values.shape[0]
    mean = reduce(values, "s ... -> ...", "mean")
    return jnp.sqrt(reduce((values - mean) ** 2, "s ... -> ...", "sum") / (count - 1))


def _batched(fn, seeds: int):
    """Run ``fn(key)`` over many keys with one vmap."""
    return jax.vmap(fn)(jr.split(jr.key(123), seeds))


@pytest.mark.slow
@pytest.mark.parametrize(
    "estimator",
    [
        lambda op, key: diag_with_info(op, stochastic=True, num_probes=40, key=key),
        lambda op, key: trace_with_info(op, stochastic=True, num_probes=40, key=key),
        lambda op, key: diag_inv_with_info(
            op, method="hutchinson", num_probes=40, key=key
        ),
    ],
    ids=["diag", "trace", "diag_inv"],
)
def test_stderr_matches_the_spread_of_estimates(estimator):
    """Mean reported stderr ≈ empirical sd of the estimates over 100 seeds."""
    operator = _matrix_free(_spd(12, 0))
    values, info = _batched(lambda key: estimator(operator, key), 100)
    ratio = reduce(info.stderr, "s ... -> ...", "mean") / _sample_sd(values)
    # the sd of a sample sd over 100 seeds is ~7% per entry
    assert abs(float(jnp.mean(ratio)) - 1.0) < 0.15
    assert bool(jnp.all(jnp.abs(ratio - 1.0) < 0.3))


@pytest.mark.slow
def test_stderr_matches_the_spread_over_200_seeds():
    operator = _matrix_free(_spd(12, 1))
    values, info = _batched(
        lambda key: diag_with_info(operator, stochastic=True, num_probes=40, key=key),
        200,
    )
    ratio = reduce(info.stderr, "s ... -> ...", "mean") / _sample_sd(values)
    # ~5% per entry over 200 seeds; the mean over 12 entries is tighter
    assert abs(float(jnp.mean(ratio)) - 1.0) < 0.1
    assert bool(jnp.all(jnp.abs(ratio - 1.0) < 0.2))


@pytest.mark.slow
def test_rtol_bounds_the_true_error_in_most_seeds():
    matrix = _spd(16, 2)
    operator = _matrix_free(matrix)
    rtol = 0.02
    values, info = _batched(
        lambda key: diag_with_info(
            operator, stochastic=True, rtol=rtol, max_probes=4000, key=key
        ),
        200,
    )
    truth = jnp.diag(matrix)
    error = reduce(jnp.abs(values - truth), "s n -> s", "max") / jnp.max(truth)
    assert bool(jnp.all(info.converged))
    assert float(jnp.mean(error < 4 * rtol)) >= 0.95


def test_rtol_mode_converges_and_counts_whole_blocks():
    operator = _matrix_free(_spd(20, 3))
    value, info = trace_with_info(
        operator, stochastic=True, rtol=0.01, block_size=8, key=jr.key(0)
    )
    assert bool(info.converged)
    assert int(info.num_probes) % 8 == 0
    assert float(info.stderr) <= 0.01 * abs(float(value)) + 1e-6


def test_rtol_mode_stops_at_the_budget():
    operator = _matrix_free(_spd(20, 4))
    _, info = diag_with_info(
        operator,
        stochastic=True,
        rtol=1e-8,
        max_probes=30,
        block_size=10,
        key=jr.key(0),
    )
    assert not bool(info.converged)
    assert int(info.num_probes) == 30


def test_rtol_mode_never_exceeds_a_nondivisible_budget():
    """max_probes = 25 with blocks of 10 draws two blocks, not three."""
    operator = _matrix_free(_spd(20, 4))
    _, info = diag_with_info(
        operator,
        stochastic=True,
        rtol=1e-8,
        max_probes=25,
        block_size=10,
        key=jr.key(0),
    )
    assert not bool(info.converged)
    assert int(info.num_probes) == 20


def test_rtol_mode_on_a_complex_operator():
    """A complex mean keeps the probe count and the squared deviations real."""
    dtype = jnp.result_type(1j)
    matrix = _spd(6, 2).astype(dtype) * (1.0 + 0.5j)
    structure = jax.ShapeDtypeStruct((6,), dtype)
    operator = lx.FunctionLinearOperator(lambda v: matrix @ v, structure)
    value, info = trace_with_info(
        operator, stochastic=True, sampler="normal", rtol=0.5, key=jr.key(1)
    )
    assert jnp.iscomplexobj(value)
    assert not jnp.iscomplexobj(info.stderr)
    assert float(info.stderr) > 0


@pytest.mark.slow
def test_fixed_mode_reproduces_the_plain_estimators():
    matrix = _spd(15, 5)
    operator = _matrix_free(matrix)
    key = jr.key(7)
    value, _ = diag_with_info(operator, stochastic=True, num_probes=12, key=key)
    assert jnp.allclose(value, diag(operator, stochastic=True, num_probes=12, key=key))
    value, _ = trace_with_info(operator, stochastic=True, num_probes=12, key=key)
    assert jnp.allclose(value, trace(operator, stochastic=True, num_probes=12, key=key))
    value, _ = diag_inv_with_info(operator, method="hutchinson", num_probes=12, key=key)
    reference = diag_inv(operator, method="hutchinson", num_probes=12, key=key)
    assert jnp.allclose(value, reference)


@pytest.mark.parametrize(
    "call",
    [
        lambda: diag_with_info(lx.DiagonalLinearOperator(jnp.arange(1.0, 5.0))),
        lambda: diag_with_info(
            BlockDiag(
                lx.DiagonalLinearOperator(jnp.ones(2)),
                lx.IdentityLinearOperator(
                    jax.ShapeDtypeStruct((3,), jnp.ones(2).dtype)
                ),
            ),
            stochastic=True,
        ),
        lambda: trace_with_info(lx.DiagonalLinearOperator(jnp.arange(1.0, 5.0))),
        lambda: diag_inv_with_info(lx.DiagonalLinearOperator(jnp.arange(1.0, 5.0))),
        lambda: diag_inv_with_info(
            lx.MatrixLinearOperator(_spd(5, 6), lx.positive_semidefinite_tag)
        ),
    ],
    ids=["diag", "diag-blockdiag", "trace", "diag_inv-structured", "diag_inv-cholesky"],
)
def test_exact_paths_report_no_error(call):
    _, info = call()
    assert jnp.all(info.stderr == 0)
    assert int(info.num_probes) == 0
    assert bool(info.converged)


def test_structure_with_a_matrix_free_part_is_estimated_whole():
    free = _matrix_free(_spd(4, 8))
    operator = BlockDiag(
        lx.DiagonalLinearOperator(jnp.ones(3, dtype=free.in_structure().dtype)), free
    )
    value, info = diag_with_info(operator, stochastic=True, num_probes=8, key=jr.key(0))
    assert value.shape == (7,)
    assert int(info.num_probes) == 8
    assert bool(jnp.all(info.stderr[3:] > 0))


@pytest.mark.slow
def test_hutchpp_and_xtrace_report_a_stderr():
    operator = _matrix_free(_spd(30, 9))
    for algorithm, sampler in (("hutchpp", None), ("xtrace", "normal")):
        value, info = trace_with_info(
            operator,
            stochastic=True,
            num_probes=12,
            algorithm=algorithm,
            sampler=sampler,
            key=jr.key(1),
        )
        assert jnp.isfinite(value)
        assert float(info.stderr) > 0
        assert int(info.num_probes) == 12


def test_xdiag_reports_a_stderr():
    operator = lx.MatrixLinearOperator(_spd(10, 10), lx.positive_semidefinite_tag)
    value, info = diag_inv_with_info(
        operator, method="xdiag", num_probes=6, key=jr.key(2)
    )
    assert value.shape == info.stderr.shape == (10,)
    assert bool(jnp.all(jnp.isfinite(info.stderr)))
    reference = diag_inv(operator, method="xdiag", num_probes=6, key=jr.key(2))
    assert jnp.allclose(value, reference)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda op: diag_with_info(op, stochastic=True, num_probes=1), "num_probes"),
        (lambda op: diag_with_info(op, stochastic=True, block_size=1), "block_size"),
        (lambda op: trace_with_info(op, stochastic=True, rtol=0.0), "rtol"),
        (
            lambda op: trace_with_info(
                op, stochastic=True, rtol=0.1, algorithm="xtrace"
            ),
            "rtol needs",
        ),
        (
            lambda op: trace_with_info(
                op, stochastic=True, num_probes=3, algorithm="hutchpp"
            ),
            "num_probes >= 4",
        ),
        (
            lambda op: diag_inv_with_info(op, method="xdiag", rtol=0.1, num_probes=4),
            "rtol needs",
        ),
        (
            lambda op: diag_with_info(
                op, stochastic=True, rtol=0.1, block_size=10, max_probes=5
            ),
            "max_probes",
        ),
    ],
)
def test_invalid_options_raise(call, message):
    with pytest.raises(ValueError, match=message):
        call(_matrix_free(_spd(8, 11)))


def test_both_modes_jit():
    operator = _matrix_free(_spd(10, 12))

    @jax.jit
    def run(key):
        fixed = trace_with_info(operator, stochastic=True, num_probes=10, key=key)
        stopping = trace_with_info(operator, stochastic=True, rtol=0.05, key=key)
        return fixed, stopping

    (fixed, _), (stopping, stopping_info) = run(jr.key(0))
    assert jnp.isfinite(fixed) and jnp.isfinite(stopping)
    assert bool(stopping_info.converged)


def test_gradient_flows_through_the_fixed_mode():
    matrix = _spd(6, 13)

    def estimate(scale):
        operator = _matrix_free(scale * matrix)
        value, _ = trace_with_info(
            operator, stochastic=True, num_probes=8, key=jr.key(0)
        )
        return value

    scale = jnp.asarray(2.0, dtype=matrix.dtype)
    gradient = jax.grad(estimate)(scale)
    # the estimate is linear in the scale: d/ds = estimate(1)
    assert jnp.allclose(gradient, estimate(jnp.asarray(1.0, dtype=matrix.dtype)))
