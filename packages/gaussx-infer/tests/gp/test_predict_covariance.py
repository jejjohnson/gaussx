"""Tests for predict_covariance and extend_prediction_cache."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_infer import (
    PredictionCache,
    build_prediction_cache,
    extend_prediction_cache,
    partial_inverse,
    predict_covariance,
    predict_mean,
    predict_variance,
)
from gaussx_linalg import CGSolver, PaddedCholesky
from gaussx_linalg._testing import psd_operator, random_kronecker_pd, random_pd_matrix


def _problem(N=10, Nt=4):
    """Dense Σ_y (cond ~1e2, so 1e-4 holds in float32), targets, cross-covariance."""
    keys = jr.split(jr.key(0), 3)
    K = random_pd_matrix(keys[0], N, jitter=1.0)
    return K, jr.normal(keys[1], (N,), K.dtype), jr.normal(keys[2], (Nt, N), K.dtype)


class TestPredictCovariance:
    def _dense(self, K, K_cross, K_test):
        return K_test - K_cross @ jnp.linalg.solve(K, K_cross.T)

    @pytest.mark.parametrize("solver", [None, CGSolver()])
    def test_matches_dense_and_variance(self, solver):
        K, y, K_cross = _problem()
        K_test = random_pd_matrix(jr.key(7), 4, jitter=30.0)
        cache = build_prediction_cache(psd_operator(K), y, solver=solver)
        got = predict_covariance(cache, K_cross, K_test, solver=solver)
        assert jnp.allclose(got, self._dense(K, K_cross, K_test), atol=1e-4)
        assert jnp.array_equal(got, got.T)
        variance = predict_variance(cache, K_cross, jnp.diag(K_test), solver=solver)
        assert jnp.allclose(jnp.diag(got), variance, atol=1e-4)

    def test_partial_inverse_complete_and_stopped(self):
        K, y, K_cross = _problem()
        K_test = 30.0 * jnp.eye(4)
        exact = self._dense(K, K_cross, K_test)
        full = partial_inverse(psd_operator(K), y, readings=10)
        assert jnp.allclose(predict_covariance(full, K_cross, K_test), exact, atol=1e-4)
        # a stopped solve never claims to know more than the exact one
        stopped = partial_inverse(psd_operator(K), y, steps=3)
        excess = predict_covariance(stopped, K_cross, K_test) - exact
        assert jnp.linalg.eigvalsh(excess).min() > -1e-4

    def test_structured_factor_jit_and_grad(self):
        operator = random_kronecker_pd(jr.key(1), (3, 2))
        y, K_cross = jnp.ones(6), jr.normal(jr.key(2), (3, 6))
        cache = build_prediction_cache(operator, y)
        expected = self._dense(operator.as_matrix(), K_cross, jnp.eye(3))
        got = jax.jit(predict_covariance)(cache, K_cross, jnp.eye(3))
        assert jnp.allclose(got, expected, atol=1e-4)

        def loss(c, f):
            return jnp.sum(jnp.sin(f(c * K_cross)))

        g = jax.grad(loss)(1.0, lambda C: predict_covariance(cache, C, jnp.eye(3)))
        h = jax.grad(loss)(
            1.0, lambda C: self._dense(operator.as_matrix(), C, jnp.eye(3))
        )
        assert jnp.allclose(g, h, rtol=1e-3)

    def test_alpha_only_raises(self):
        with pytest.raises(ValueError, match="only alpha"):
            predict_covariance(PredictionCache(jnp.ones(2)), jnp.eye(2), jnp.eye(2))


class TestExtendPredictionCache:
    def test_in_pieces_equals_one_cache(self):
        K, y, K_cross = _problem(N=12)
        cache = build_prediction_cache(psd_operator(K[:5, :5]), y[:5])
        cache = extend_prediction_cache(cache, K[5:8, :5], K[5:8, 5:8], y[5:8])
        cache = extend_prediction_cache(cache, K[8:, :8], K[8:, 8:], y[8:])
        full = build_prediction_cache(psd_operator(K), y)
        kd = jnp.full(4, 30.0)
        assert jnp.allclose(cache.alpha, full.alpha, atol=1e-4)
        assert jnp.allclose(
            predict_mean(cache, K_cross), predict_mean(full, K_cross), atol=1e-4
        )
        assert jnp.allclose(
            predict_variance(cache, K_cross, kd),
            predict_variance(full, K_cross, kd),
            atol=1e-4,
        )
        assert jnp.allclose(cache.operator.as_matrix(), K)

    def test_without_a_factor_raises(self):
        K, y, _ = _problem()
        cache = build_prediction_cache(psd_operator(K), y, solver=CGSolver())
        with pytest.raises(ValueError, match="Cholesky factor"):
            extend_prediction_cache(cache, K[:1], K[:1, :1], y[:1])

    def test_padded_factor_predicts(self):
        """A `PaddedCholesky` works as a cache, as its docstring says."""
        K, y, K_cross = _problem()

        def pad(a):
            return jnp.concatenate([a, jnp.zeros((*a.shape[:-1], 3), a.dtype)], -1)

        state = PaddedCholesky.create(13, K.dtype).append(jnp.zeros((10, 13)), K)
        cache = PredictionCache(
            alpha=state.solve(pad(y)),
            factor=lx.MatrixLinearOperator(state.factor, lx.lower_triangular_tag),
        )
        full = build_prediction_cache(psd_operator(K), y)
        kd = jnp.full(4, 30.0)
        assert jnp.allclose(
            predict_mean(cache, pad(K_cross)), predict_mean(full, K_cross), atol=1e-4
        )
        assert jnp.allclose(
            predict_variance(cache, pad(K_cross), kd),
            predict_variance(full, K_cross, kd),
            atol=1e-4,
        )


def test_prediction_cache_takes_a_first_guess():
    x = jnp.linspace(0.0, 1.0, 40)
    matrix = jnp.exp(
        -(einx.subtract("i, j -> i j", x, x) ** 2) / 0.08
    ) + 0.05 * jnp.eye(40)
    op = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    y = jnp.sin(7.0 * x)
    cold = build_prediction_cache(op, y)
    # one step is enough only from the solution itself
    solver = CGSolver(max_steps=2)
    warm = build_prediction_cache(op, y, solver=solver, initial_guess=cold.alpha)
    assert jnp.allclose(warm.alpha, cold.alpha, rtol=1e-2, atol=1e-2)
    # the direct route ignores it
    direct = build_prediction_cache(op, y, initial_guess=y)
    assert jnp.allclose(direct.alpha, cold.alpha)
