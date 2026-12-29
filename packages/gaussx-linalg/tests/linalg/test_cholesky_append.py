"""Tests for cholesky_append and PaddedCholesky."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from gaussx_linalg import PaddedCholesky, cholesky_append
from gaussx_linalg._testing import random_pd_matrix


# Tolerance: cond ~ 1e2 and N = 12 leave about 1e-4 in float32.
ATOL = 1e-4


def _fill(A, capacity, size):
    """Append the rows of A in pieces of ``size`` with a scan."""
    n = A.shape[0]
    padded = jnp.zeros((n, capacity), A.dtype).at[:, :n].set(A)
    starts = jnp.arange(0, n, size)

    def step(state, start):
        rows = jax.lax.dynamic_slice(padded, (start, 0), (size, capacity))
        new = jax.lax.dynamic_slice(rows, (0, start), (size, size))
        return state.append(rows, new), None

    state = PaddedCholesky.create(capacity, A.dtype)
    return jax.lax.scan(step, state, starts)[0]


def test_append_in_pieces_equals_one_factorisation():
    A = random_pd_matrix(jr.key(0), 12, jitter=1.0)
    L = jnp.linalg.cholesky(A[:5, :5])
    L = cholesky_append(L, A[5:8, :5], A[5:8, 5:8])
    L = cholesky_append(L, A[8:, :8], A[8:, 8:])
    assert jnp.allclose(L, jnp.linalg.cholesky(A), atol=ATOL)


def test_gradient_equals_full_factorisation():
    A = random_pd_matrix(jr.key(1), 6, jitter=1.0)

    def grown(A):
        L = jnp.linalg.cholesky(A[:4, :4])
        return jnp.sum(jnp.sin(cholesky_append(L, A[4:, :4], A[4:, 4:])))

    def full(A):
        return jnp.sum(jnp.sin(jnp.linalg.cholesky(A)))

    # Only the symmetric part of the cotangent is defined for a symmetric A.
    g, h = jax.grad(grown)(A), jax.grad(full)(A)
    assert jnp.allclose(g + g.T, h + h.T, atol=1e-3)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_repeated_reading_is_finite(scale):
    A = scale * random_pd_matrix(jr.key(2), 6, jitter=1.0)
    L = jnp.linalg.cholesky(A)
    grown = cholesky_append(L, A[2:3], A[2:3, 2:3])
    assert jnp.all(jnp.isfinite(grown))
    assert jnp.allclose(grown[-1] @ grown[-1], A[2, 2], rtol=0.02)


def test_padded_in_a_scan_matches_dense():
    A = random_pd_matrix(jr.key(3), 12, jitter=1.0)
    b = jr.normal(jr.key(4), (12,), A.dtype)
    state = jax.jit(_fill, static_argnums=(1, 2))(A, 15, 3)
    x = state.solve(jnp.zeros(15, A.dtype).at[:12].set(b))
    assert int(state.count) == 12
    assert not bool(state.overflowed)
    assert jnp.allclose(x[:12], jnp.linalg.solve(A, b), atol=ATOL)
    assert jnp.all(x[12:] == 0)
    assert jnp.allclose(state.logdet(), jnp.linalg.slogdet(A)[1], atol=ATOL)
    assert state.factor.dtype == A.dtype


def test_overflow_is_flagged_and_leaves_the_factor():
    A = random_pd_matrix(jr.key(5), 6, jitter=1.0)
    state = _fill(A[:4, :4], 5, 2)
    after = state.append(A[4:, :5], A[4:, 4:])
    assert bool(after.overflowed)
    assert int(after.count) == 4
    assert jnp.array_equal(after.factor, state.factor)
    # the flag stays, also when a smaller append would fit
    later = after.append(A[4:5, :5], A[4:5, 4:5])
    assert bool(later.overflowed) and int(later.count) == 4


def test_more_than_the_capacity_raises():
    with pytest.raises(ValueError, match="capacity of 2"):
        PaddedCholesky.create(2).append(jnp.zeros((3, 2)), jnp.eye(3))
