"""Tests for rp_cholesky and its greedy wrapper guarded_pivoted_cholesky."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from gaussx_linalg._primitives._root import guarded_pivoted_cholesky
from gaussx_linalg._testing import random_pd_matrix
from gaussx_sketch import rp_cholesky
from gaussx_sketch._einx import einsum


def _reference_greedy(diagonal, column, rank):
    """``guarded_pivoted_cholesky`` as it was before G14, verbatim."""
    tol = diagonal.shape[0] * jnp.finfo(diagonal.dtype).eps * jnp.max(jnp.abs(diagonal))

    def body(i, L):
        residual = diagonal - jnp.sum(L * L, axis=1)
        k = jnp.argmax(residual)
        pivot = residual[k]
        ok = pivot > tol
        denom = jnp.sqrt(jnp.where(ok, pivot, 1.0))
        col = (column(k) - L @ L[k, :]) / denom
        return L.at[:, i].set(jnp.where(ok, col, 0.0))

    L0 = jnp.zeros((diagonal.shape[0], rank), dtype=diagonal.dtype)
    return jax.lax.fori_loop(0, rank, body, L0)


def _low_rank(seed, n, r, jitter=0.0):
    w = jr.normal(jr.key(seed), (n, r))
    return einsum(w, w, "i r, j r -> i j") + jitter * jnp.eye(n)


# gh-236: rank-3 draws at keys 0 and 27 (27 produced inf surplus columns);
# gh-237: a rank-3 kernel factored at rank 8, with and without a tiny jitter;
# plus a full-rank PD matrix factored below and at full rank.
_CASES = {
    "gh236-seed0": (_low_rank(0, 10, 3), 6),
    "gh236-seed27": (_low_rank(27, 10, 3), 6),
    "gh237-nojitter": (_low_rank(1, 12, 3), 8),
    "gh237-jitter": (_low_rank(1, 12, 3, 1e-12), 8),
    "pd-partial": (random_pd_matrix(jr.key(2), 15), 7),
    "pd-full": (random_pd_matrix(jr.key(3), 9), 9),
}


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", list(_CASES))
def test_greedy_is_bit_identical_to_the_old_guarded_pivoted_cholesky(case, dtype):
    mat, rank = _CASES[case]
    mat = mat.astype(dtype)
    diagonal = jnp.diag(mat)

    def column(k):
        return mat[:, k]

    expected = _reference_greedy(diagonal, column, rank)
    F, _ = rp_cholesky(diagonal, column, rank, pivoting="greedy")
    assert jnp.array_equal(F, expected)
    assert jnp.array_equal(guarded_pivoted_cholesky(diagonal, column, rank), expected)
    jitted = jax.jit(guarded_pivoted_cholesky, static_argnums=(1, 2))
    assert jnp.array_equal(jitted(diagonal, column, rank), expected)
