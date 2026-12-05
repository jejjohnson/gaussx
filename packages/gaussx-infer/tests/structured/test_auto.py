"""Tests for AutoSolver strategy."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._strategies import AutoSolver


_PSD = lx.positive_semidefinite_tag


def _btd():
    N, d = 600, 2  # n = 1200 > 1000
    return gaussx_linalg.BlockTriDiag(
        jnp.tile(4.0 * jnp.eye(d), (N, 1, 1)),
        jnp.tile(-1.0 * jnp.eye(d), (N - 1, 1, 1)),
        tags=_PSD,
    )


@pytest.mark.slow
def test_block_tridiag_logdet_and_log_prob_are_exact():
    btd = _btd()
    assert jnp.allclose(AutoSolver().logdet(btd), gaussx_linalg.logdet(btd), atol=1e-10)
    z = jr.normal(jr.key(0), (btd.in_size(),))
    loc = jnp.zeros(btd.in_size())
    default = gaussx_infer.GaussianMRF(loc, btd, solver=AutoSolver()).log_prob(z)
    dense = gaussx_infer.GaussianMRF(
        loc, btd, solver=gaussx_linalg.DenseSolver()
    ).log_prob(z)
    assert jnp.allclose(default, dense, atol=1e-8)
