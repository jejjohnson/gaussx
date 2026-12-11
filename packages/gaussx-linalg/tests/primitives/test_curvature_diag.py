"""Tests for ggn_diagonal and hutchinson_hessian_diag."""

import jax
import jax.numpy as jnp

from gaussx_linalg._primitives._curvature_diag import (
    ggn_diagonal,
    hutchinson_hessian_diag,
)


class TestGGNDiagonal:
    def test_matches_dense(self, getkey):
        """Should match diag(J^T J), which is also non-negative."""
        N, d = 10, 5
        J = jax.random.normal(getkey(), (N, d))
        result = ggn_diagonal(J)
        expected = jnp.diag(J.T @ J)
        assert jnp.allclose(result, expected, atol=1e-10)


class TestHutchinsonHessianDiag:
    def test_diagonal_matrix(self, getkey):
        """For diagonal Hessian, should recover the diagonal."""
        d = 3
        diag_vals = jnp.array([1.0, 2.0, 3.0])
        H = jnp.diag(diag_vals)
        result = hutchinson_hessian_diag(lambda v: H @ v, getkey(), d, n_samples=200)
        assert jnp.allclose(result, diag_vals, atol=0.3)

    def test_respects_probe_dtype(self, getkey):
        """Probe dtype should be configurable instead of hardcoded."""
        d = 4
        H = jnp.eye(d, dtype=jnp.float32)
        result = hutchinson_hessian_diag(
            lambda v: H @ v,
            getkey(),
            d,
            n_samples=8,
            dtype=jnp.float32,
        )
        assert result.dtype == jnp.float32
        # A Rademacher probe is exact on a diagonal Hessian: v * (H v) = diag(H).
        assert jnp.allclose(result, jnp.ones(d, dtype=jnp.float32), atol=1e-6)
