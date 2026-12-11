"""Tests for leave-one-out cross-validation."""

import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from gaussx_infer import leave_one_out_cv
from gaussx_linalg._strategies import DenseSolver
from gaussx_linalg._testing import key_sequence


class TestLeaveOneOutCV:
    @pytest.mark.slow
    def test_loo_matches_brute_force(self):
        """LOO means match brute-force leave-one-out on a small problem."""
        nextkey = key_sequence(0)
        N = 6
        A = jax.random.normal(nextkey(), (N, N))
        K = A @ A.T + 0.5 * jnp.eye(N)
        y = jax.random.normal(nextkey(), (N,))
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        result = leave_one_out_cv(op, y)

        # Brute force: for each i, remove point i and predict
        K_inv = jnp.linalg.inv(K)
        alpha = K_inv @ y
        diag_Kinv = jnp.diag(K_inv)
        expected_means = y - alpha / diag_Kinv
        expected_vars = 1.0 / diag_Kinv

        assert jnp.allclose(result.loo_means, expected_means, atol=1e-4)
        assert jnp.allclose(result.loo_variances, expected_vars, atol=1e-4)

    def test_loo_log_likelihood_matches_brute_force(self):
        """LOO log-likelihood is the sum of the left-out Gaussian log-densities."""
        nextkey = key_sequence(0)
        N = 8
        A = jax.random.normal(nextkey(), (N, N))
        K = A @ A.T + jnp.eye(N)
        y = jax.random.normal(nextkey(), (N,))
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        result = leave_one_out_cv(op, y)

        K_inv = jnp.linalg.inv(K)
        alpha = K_inv @ y
        diag_Kinv = jnp.diag(K_inv)
        expected_means = y - alpha / diag_Kinv
        expected_vars = 1.0 / diag_Kinv
        expected = jnp.sum(
            jax.scipy.stats.norm.logpdf(y, expected_means, jnp.sqrt(expected_vars))
        )
        assert result.loo_log_likelihood.shape == ()
        assert jnp.allclose(result.loo_log_likelihood, expected, rtol=1e-6)

    def test_loo_with_explicit_diag_inv_solver(self):
        """The diagonal-inverse path can reuse an explicit solve strategy."""
        nextkey = key_sequence(0)
        N = 6
        A = jax.random.normal(nextkey(), (N, N))
        K = A @ A.T + 0.5 * jnp.eye(N)
        y = jax.random.normal(nextkey(), (N,))
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        result = leave_one_out_cv(
            op,
            y,
            solver=DenseSolver(),
            diag_inv_method="solve",
        )

        K_inv = jnp.linalg.inv(K)
        alpha = K_inv @ y
        diag_Kinv = jnp.diag(K_inv)
        expected_means = y - alpha / diag_Kinv
        expected_vars = 1.0 / diag_Kinv

        assert jnp.allclose(result.loo_means, expected_means, atol=1e-4)
        assert jnp.allclose(result.loo_variances, expected_vars, atol=1e-4)
