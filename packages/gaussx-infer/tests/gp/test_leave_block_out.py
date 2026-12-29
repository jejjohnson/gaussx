"""Tests for leave_block_out_cv, against refits without the block."""

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
from jax.scipy.stats import multivariate_normal

from gaussx_infer import leave_block_out_cv, leave_one_out_cv
from gaussx_linalg import CGSolver
from gaussx_linalg._testing import psd_operator, random_kronecker_pd, random_pd_matrix


# Scattered blocks of 4, 1 and 3 targets.
BLOCKS = jnp.array([0, 2, 0, 1, 2, 0, 2, 0])


def _refit(K, y, left_out):
    """Mean, covariance and log-density of the block from the other targets."""
    # numpy: the indices are constants, also under jit
    left_out = np.asarray(left_out)
    b, r = np.nonzero(left_out)[0], np.nonzero(~left_out)[0]
    gain = jnp.linalg.solve(K[np.ix_(r, r)], K[np.ix_(r, b)]).T
    mean = gain @ y[r]
    cov = K[np.ix_(b, b)] - gain @ K[np.ix_(r, b)]
    return b, mean, cov, multivariate_normal.logpdf(y[b], mean, cov)


def _problem():
    K = random_pd_matrix(jr.key(0), 8, jitter=1.0)
    return K, jr.normal(jr.key(1), (8,), K.dtype)


# Tolerance: cond(K) ~ 1e2 leaves about 1e-4 in float32.
@pytest.mark.parametrize("solver", [None, CGSolver()])
def test_matches_a_refit(solver):
    K, y = _problem()

    @jax.jit
    def ours(K, y):
        return leave_block_out_cv(
            psd_operator(K), y, BLOCKS, num_blocks=3, max_block_size=4, solver=solver
        )

    @jax.jit
    def refits(K, y):
        return [_refit(K, y, left) for left in masks]

    masks = [np.asarray(b == BLOCKS) for b in range(3)]
    result = ours(K, y)
    for block, (b, mean, cov, logpdf) in enumerate(refits(K, y)):
        assert jnp.allclose(result.means[b], mean, atol=1e-3)
        assert jnp.allclose(result.variances[b], jnp.diag(cov), rtol=1e-3)
        assert jnp.allclose(result.log_likelihoods[block], logpdf, atol=1e-3)
    assert result.means.dtype == y.dtype


def test_blocks_of_one_are_leave_one_out():
    K, y = _problem()
    result = leave_block_out_cv(psd_operator(K), y, jnp.arange(8))
    single = leave_one_out_cv(psd_operator(K), y)
    assert jnp.allclose(result.means, single.loo_means, atol=1e-4)
    assert jnp.allclose(result.variances, single.loo_variances, rtol=1e-4)
    assert jnp.allclose(
        jnp.sum(result.log_likelihoods), single.loo_log_likelihood, atol=1e-3
    )


def test_structured_operator():
    operator = random_kronecker_pd(jr.key(3), (4, 2))
    y = jr.normal(jr.key(4), (8,))
    result = leave_block_out_cv(operator, y, BLOCKS)
    b, mean, _, _ = _refit(operator.as_matrix(), y, BLOCKS == 2)
    assert jnp.allclose(result.means[b], mean, atol=1e-3)


def test_jit_needs_sizes_and_pads():
    K, y = _problem()

    def total(K, blocks, **sizes):
        result = leave_block_out_cv(psd_operator(K), y, blocks, **sizes)
        return jnp.sum(result.log_likelihoods)

    with pytest.raises(ValueError, match="num_blocks and max_block_size"):
        jax.jit(total)(K, BLOCKS)
    # an empty block and a larger pad change nothing
    padded = jax.jit(lambda K, b: total(K, b, num_blocks=4, max_block_size=6))
    assert jnp.allclose(padded(K, BLOCKS), total(K, BLOCKS), atol=1e-4)


def test_gradient_matches_refits():
    K, y = _problem()

    masks = [np.asarray(b == BLOCKS) for b in range(3)]

    def ours(s):
        operator = psd_operator(K + s * jnp.eye(8))
        result = leave_block_out_cv(operator, y, BLOCKS, num_blocks=3, max_block_size=4)
        return jnp.sum(result.log_likelihoods)

    def refits(s):
        return sum(_refit(K + s * jnp.eye(8), y, left)[-1] for left in masks)

    # jit: op by op, the many small shapes take seconds to compile
    gradient, expected = jax.jit(jax.grad(ours))(0.5), jax.jit(jax.grad(refits))(0.5)
    assert jnp.allclose(gradient, expected, rtol=1e-3)


@pytest.mark.parametrize("sizes", [(3, 3), (2, 4)])
def test_wrong_sizes_raise(sizes):
    K, y = _problem()
    with pytest.raises(Exception, match="max_block_size targets"):
        leave_block_out_cv(
            psd_operator(K), y, BLOCKS, num_blocks=sizes[0], max_block_size=sizes[1]
        )


def test_integer_targets_and_a_sum_operator():
    K, _ = _problem()
    y = jnp.arange(8)
    result = leave_block_out_cv(psd_operator(K), y, BLOCKS)
    assert jnp.issubdtype(result.means.dtype, jnp.floating)
    summed = psd_operator(K - jnp.eye(8)) + psd_operator(jnp.eye(8))
    again = leave_block_out_cv(summed, y, BLOCKS)
    assert jnp.allclose(again.means, result.means, atol=1e-3)


def test_iterative_route_never_holds_an_n_by_n_array():
    n = 2000
    op = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(jnp.linspace(1.0, 2.0, n)),
        lx.positive_semidefinite_tag,
    )

    def run(y):
        return leave_block_out_cv(
            op, y, jnp.arange(n), num_blocks=n, max_block_size=1, solver=CGSolver()
        ).means

    compiled = jax.jit(run).lower(jnp.ones(n)).compile()
    entry = jnp.zeros(()).dtype.itemsize
    assert compiled.memory_analysis().temp_size_in_bytes < n * n * entry / 10
