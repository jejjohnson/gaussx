"""Tests for range_finder, qb, randomized_svd and randomized_eigh (G12)."""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
import gaussx_sketch


def _known_spectrum(m, n, sigma, seed=0):
    """``U diag(sigma) Vᵀ`` with Haar-random orthonormal ``U``, ``V``."""
    r = sigma.shape[0]
    U, _ = jnp.linalg.qr(jr.normal(jr.key(seed), (m, r)))
    V, _ = jnp.linalg.qr(jr.normal(jr.key(seed + 1), (n, r)))
    return einx.dot("m r, n r -> m n", einx.multiply("m r, r -> m r", U, sigma), V)


def _sym(lam, seed=0):
    """Symmetric ``Q diag(lam) Qᵀ``."""
    Q, _ = jnp.linalg.qr(jr.normal(jr.key(seed), (lam.shape[0], lam.shape[0])))
    return einx.dot("i k, j k -> i j", einx.multiply("i k, k -> i k", Q, lam), Q)


def _function_op(A):
    """``A`` as a matrix-free operator (only ``mv`` and its transpose)."""
    return lx.FunctionLinearOperator(
        lambda x: A @ x, jax.ShapeDtypeStruct((A.shape[1],), A.dtype)
    )


@pytest.mark.slow
def test_svd_method_randomized_dispatch():
    A = _known_spectrum(50, 40, 2.0 ** -jnp.arange(20, dtype=jnp.float64))
    op = _function_op(A)
    U, s, Vt = gaussx_linalg.svd(op, rank=5, method="randomized", key=jr.key(1))
    ref = gaussx_sketch.randomized_svd(op, 5, key=jr.key(1))
    for a, b in zip((U, s, Vt), ref, strict=True):
        assert jnp.array_equal(a, b)
    assert jnp.allclose(s, jnp.linalg.svd(A, compute_uv=False)[:5], rtol=1e-10)


@pytest.mark.x64_only(reason="a float64 spectrum, compared to 1e-10")
def test_eig_method_randomized_dispatch():
    lam = 2.0 ** -jnp.arange(30, dtype=jnp.float64)
    op = lx.MatrixLinearOperator(_sym(lam), lx.symmetric_tag)
    vals, vecs = gaussx_linalg.eig(op, rank=4, method="randomized", key=jr.key(1))
    ref_vals, ref_vecs = gaussx_sketch.randomized_eigh(op, 4, key=jr.key(1))
    assert jnp.array_equal(vals, ref_vals) and jnp.array_equal(vecs, ref_vecs)
    assert jnp.allclose(vals, lam[:4][::-1], rtol=1e-10)


@pytest.mark.parametrize("fn", [gaussx_linalg.svd, gaussx_linalg.eig])
def test_primitive_method_validation(fn):
    op = lx.MatrixLinearOperator(jnp.eye(4), lx.symmetric_tag)
    with pytest.raises(ValueError, match="method"):
        fn(op, rank=2, method="qr")
    with pytest.raises(ValueError, match="needs a rank"):
        fn(op, method="randomized")
