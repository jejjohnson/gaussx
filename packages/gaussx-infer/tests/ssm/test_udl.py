"""Tests for the UDL factorisation of block-tridiagonal precisions."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from gaussx_infer._ssm._ssm_natural import ssm_to_naturals
from gaussx_infer._ssm._udl import udl_from_ssm_params, udl_to_ssm_params
from gaussx_linalg._linalg._udl import udl_decomposition
from gaussx_linalg._operators._block_tridiag import BlockTriDiag


def _make_ssm(key, T, d):
    """Random stable chain in the ``Q[0] == P0`` layout."""
    k1, k2 = jr.split(key)
    A = 0.8 * jnp.eye(d)[None] + 0.05 * jr.normal(k1, (T - 1, d, d))
    raw = jr.normal(k2, (T, d, d))
    Q = jax.vmap(lambda M: M @ M.T)(raw) + 0.1 * jnp.eye(d)[None]
    return A, Q


class TestSSMExtraction:
    @pytest.mark.slow
    def test_extracts_chain_from_its_own_precision(self):
        """A_ssm = -U^T and Q = D~^{-1} recover the generating chain."""
        T, d = 6, 2
        A, Q = _make_ssm(jr.key(10), T, d)
        # ssm_to_naturals returns eta2 = -0.5 * Lambda.
        _, theta_prec = ssm_to_naturals(A, Q[1:], jnp.zeros(d), Q[0])
        prec = BlockTriDiag(-2.0 * theta_prec.diagonal, -2.0 * theta_prec.sub_diagonal)

        A_hat, Q_hat, chol_Q_hat = udl_to_ssm_params(udl_decomposition(prec))
        assert jnp.allclose(A_hat, A, atol=1e-8)
        assert jnp.allclose(Q_hat, Q, atol=1e-8)
        assert jnp.allclose(jax.vmap(lambda L: L @ L.T)(chol_Q_hat), Q_hat, atol=1e-10)

    @pytest.mark.slow
    def test_from_ssm_params_matches_decomposition(self):
        """udl_from_ssm_params builds the same factors udl_decomposition finds."""
        T, d = 5, 3
        A, Q = _make_ssm(jr.key(11), T, d)
        direct = udl_from_ssm_params(A, Q[1:], Q[0])
        via_prec = udl_decomposition(direct.as_block_tridiag())
        assert jnp.allclose(direct.U_sub, via_prec.U_sub, atol=1e-8)
        assert jnp.allclose(direct.D_diag, via_prec.D_diag, atol=1e-8)
        assert jnp.allclose(direct.chol_D, via_prec.chol_D, atol=1e-8)

    @pytest.mark.slow
    def test_from_ssm_params_precision_matches_ssm_to_naturals(self):
        T, d = 5, 2
        A, Q = _make_ssm(jr.key(12), T, d)
        _, theta_prec = ssm_to_naturals(A, Q[1:], jnp.zeros(d), Q[0])
        prec = udl_from_ssm_params(A, Q[1:], Q[0]).as_block_tridiag()
        assert jnp.allclose(prec.as_matrix(), -2.0 * theta_prec.as_matrix(), atol=1e-8)

    def test_roundtrip_ssm_udl_ssm(self):
        T, d = 8, 2
        A, Q = _make_ssm(jr.key(13), T, d)
        A_hat, Q_hat, _ = udl_to_ssm_params(udl_from_ssm_params(A, Q[1:], Q[0]))
        assert jnp.allclose(A_hat, A, atol=1e-10)
        assert jnp.allclose(Q_hat, Q, atol=1e-8)
