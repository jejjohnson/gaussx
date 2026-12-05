"""Tests for root and inverse-root decomposition primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from gaussx_infer import love_cache, love_variance
from gaussx_linalg import root_inv_decomposition


@pytest.mark.slow
def test_love_cache_matches_inverse_root(getkey):
    A = jax.random.normal(getkey(), (8, 8))
    A = A @ A.T + 0.3 * jnp.eye(8)
    op = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
    k_star = jax.random.normal(getkey(), (8,))

    cache = love_cache(op, lanczos_order=8, key=getkey())
    inverse_root = root_inv_decomposition(op, rank=8, method="lanczos", key=getkey())
    expected = jnp.sum((inverse_root.root.T @ k_star) ** 2)

    assert jnp.allclose(love_variance(cache, k_star), expected, atol=1e-8)
