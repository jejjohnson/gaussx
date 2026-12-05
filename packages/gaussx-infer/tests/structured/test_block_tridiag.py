"""Tests for BlockTriDiag and LowerBlockTriDiag operators."""

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._testing import random_pd_matrix


class TestSingleBlock:
    """gh-304: N = 1 is accepted by the constructor and is just the block D."""

    @staticmethod
    def _ops(d):
        D = random_pd_matrix(jr.key(0), d) + jnp.eye(d)
        L = jnp.linalg.cholesky(D)
        empty = jnp.zeros((0, d, d))
        return D, {
            "full": gaussx_linalg.BlockTriDiag(jnp.stack([D]), empty),
            "lower": gaussx_linalg.LowerBlockTriDiag(jnp.stack([L]), empty),
            "upper": gaussx_linalg.UpperBlockTriDiag(jnp.stack([L.T]), empty),
        }

    @pytest.mark.slow
    def test_spingp_log_likelihood_one_step(self):
        D, ops = self._ops(2)
        H = jnp.array([[1.0, 0.0]])
        R = lx.MatrixLinearOperator(jnp.array([[0.1]]))
        y = jnp.array([[0.3]])
        S = H @ jnp.linalg.inv(D) @ H.T + R.as_matrix()
        expected = jax.scipy.stats.multivariate_normal.logpdf(y[0], jnp.zeros(1), S)
        got = gaussx_infer.spingp_log_likelihood(ops["full"], H, R, y)
        assert jnp.allclose(got, expected, rtol=1e-12)
