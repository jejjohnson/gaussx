"""Tests for ggn_diagonal and hutchinson_hessian_diag."""

import jax
import jax.numpy as jnp

from gaussx_linalg._primitives._curvature_diag import (
    ggn_diagonal,
    hutchinson_hessian_diag,
)


class TestGGNDiagonal:
    def test_matches_dense(self, getkey):
        """Should match diag(J^T J)."""
        N, d = 10, 5
        J = jax.random.normal(getkey(), (N, d))
        result = ggn_diagonal(J)
        expected = jnp.diag(J.T @ J)
        assert jnp.allclose(result, expected, atol=1e-10)

    def test_nonnegative(self, getkey):
        """Result should always be non-negative."""
        J = jax.random.normal(getkey(), (8, 4))
        result = ggn_diagonal(J)
        assert jnp.all(result >= 0)

    def test_shape(self, getkey):
        """Should return (d,)."""
        J = jax.random.normal(getkey(), (6, 3))
        result = ggn_diagonal(J)
        assert result.shape == (3,)


class TestHutchinsonHessianDiag:
    def test_shape(self, getkey):
        """Should return (d,)."""
        d = 5
        H = jnp.eye(d)
        result = hutchinson_hessian_diag(lambda v: H @ v, getkey(), d, n_samples=1)
        assert result.shape == (d,)

    def test_identity_converges(self, getkey):
        """For identity Hessian, should converge to ones."""
        d = 4
        H = jnp.eye(d)
        result = hutchinson_hessian_diag(lambda v: H @ v, getkey(), d, n_samples=100)
        assert jnp.allclose(result, jnp.ones(d), atol=0.2)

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
