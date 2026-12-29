"""Derivatives of partial eigen- and singular value decompositions (gh-1059)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg


N = 24
RTOL = 1e-6 if jnp.result_type(float) == jnp.float64 else 5e-3


def _symmetric(key):
    raw = jr.normal(key, (N, N))
    return (raw + raw.T) / 2


def _with_values(values):
    basis = jnp.linalg.qr(jr.normal(jr.key(0), (N, N)))[0]
    return (basis * values) @ basis.T


# rank two plus noise, and one that decays
LOW_RANK = _with_values(jnp.ones(N).at[jnp.array([3, 11])].set(jnp.array([3.0, 2.0])))
DECAYING = _with_values(3.0 * 0.7 ** jnp.arange(N))
DIRECTION = _symmetric(jr.key(1))


def _slope_of_weighted_projector(matrix, direction, weights, chosen):
    """⟨W, dM_K⟩ for M_K = ∑_k γ_k u_k u_kᵀ, from every eigenpair of M.

    With dP = Uᵀ dM U the derivative of M_K is U (F ⊙ dP) Uᵀ, where F_ij is
    the divided difference of γ ↦ γ 1[γ chosen].
    """
    values, basis = jnp.linalg.eigh(matrix)
    kept = jnp.where(chosen(jnp.arange(N)), values, 0)
    gaps = jnp.subtract.outer(values, values)
    same = jnp.abs(gaps) < 1e-3
    slopes = jnp.where(chosen(jnp.arange(N)), 1.0, 0.0)
    divided = jnp.where(
        same, slopes, jnp.subtract.outer(kept, kept) / jnp.where(same, 1, gaps)
    )
    inner = basis.T @ direction @ basis
    return jnp.sum(weights * (basis @ (divided * inner) @ basis.T))


@pytest.mark.parametrize("matrix", [LOW_RANK, DECAYING], ids=["low_rank", "decaying"])
@pytest.mark.parametrize("which", ["largest", "smallest"])
@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_eig_vectors(matrix, which, mode):
    # the K = 2 smallest of −M are the largest of M
    sign = 1.0 if which == "largest" else -1.0
    weights = _symmetric(jr.key(2))

    def loss(M):
        operator = lx.MatrixLinearOperator(sign * M, lx.symmetric_tag)
        values, vectors = gaussx_linalg.eig(
            operator, rank=2, which=which, oversample=14
        )
        return sign * jnp.sum(weights * ((vectors * values) @ vectors.T))

    expected = _slope_of_weighted_projector(
        matrix, DIRECTION, weights, lambda i: i >= N - 2
    )
    if mode == "reverse":
        slope = jnp.sum(jax.jit(jax.grad(loss))(matrix) * DIRECTION)
    else:
        _, slope = jax.jit(lambda t: jax.jvp(loss, (matrix,), (t,)))(DIRECTION)
    assert jnp.allclose(slope, expected, rtol=RTOL)


def test_restarts_have_a_reverse_mode_derivative():
    def loss(M):
        operator = lx.MatrixLinearOperator(M)
        _, values, _ = gaussx_linalg.svd(
            operator, rank=2, oversample=1, max_oversample=N
        )
        return jnp.sum(values)

    _, basis = jnp.linalg.eigh(DECAYING)
    expected = basis[:, -2:] @ basis[:, -2:].T
    assert jnp.allclose(jax.jit(jax.grad(loss))(DECAYING), expected, atol=RTOL)


def test_deflated_vectors():
    """The basis D moves with the operator, as for a graph with free weights."""
    top = jnp.linalg.eigh(DECAYING)[1][:, -1:]
    weights = _symmetric(jr.key(2))

    def loss(M, basis):
        operator = lx.MatrixLinearOperator(M, lx.symmetric_tag)
        values, vectors = gaussx_linalg.eig(
            operator, rank=2, deflate=basis, oversample=14
        )
        return jnp.sum(weights * ((vectors * values) @ vectors.T))

    # off a fixed D, P M P with P = I − D Dᵀ has the same pairs
    def projected(M, basis):
        basis = basis / jnp.linalg.norm(basis)
        P = jnp.eye(N) - basis @ basis.T
        return P @ M @ P

    step = jr.normal(jr.key(4), (N, 1))
    matrix, slope = jax.jvp(projected, (DECAYING, top), (DIRECTION, step))
    expected = _slope_of_weighted_projector(
        matrix, slope, weights, lambda i: i >= N - 2
    )
    _, forward = jax.jit(lambda *t: jax.jvp(loss, (DECAYING, top), t))(DIRECTION, step)
    assert jnp.allclose(forward, expected, rtol=RTOL)


def test_equal_values_at_the_cut():
    """The K-th vector has no derivative there; the values' trace has one."""
    values = jnp.ones(N).at[0].set(3.0).at[1].set(2.0).at[2].set(2.0)
    matrix = _with_values(values)

    def loss(M, power):
        operator = lx.MatrixLinearOperator(M, lx.symmetric_tag)
        values, vectors = gaussx_linalg.eig(operator, rank=2)
        return values[0] + power * vectors[0, 1] ** 2

    grad = jax.jit(jax.grad(loss))
    first = jnp.linalg.eigh(matrix)[1][:, -1:]
    assert jnp.allclose(grad(matrix, 0.0), first @ first.T, atol=10 * RTOL)


def test_more_pairs_than_the_rank():
    """γ_3 and γ_4 are in the noise: free vectors, and a loss without them."""

    def loss(M):
        operator = lx.MatrixLinearOperator(M, lx.symmetric_tag)
        values, vectors = gaussx_linalg.eig(operator, rank=4)
        signal = values - values[-1]
        return jnp.sum(DIRECTION * ((vectors * signal) @ vectors.T))

    assert jnp.allclose(
        jax.jit(loss)(LOW_RANK), jnp.sum(DIRECTION * (LOW_RANK - jnp.eye(N))), rtol=RTOL
    )
    # the same loss from the top two pairs, with γ_4 for the noise
    basis = jnp.linalg.eigh(LOW_RANK)[1][:, -2:]
    inside = basis @ (basis.T @ DIRECTION @ basis) @ basis.T
    gradient = jax.jit(jax.grad(loss))(LOW_RANK)
    # M is symmetric, and only the symmetric part means something
    gradient = (gradient + gradient.T) / 2
    P = basis @ basis.T
    assert jnp.allclose(P @ gradient @ P, inside, atol=10 * RTOL)
    assert jnp.all(jnp.isfinite(gradient))


def test_vmap_and_second_derivative():
    def loss(scale):
        operator = lx.MatrixLinearOperator(
            LOW_RANK + scale * DIRECTION, lx.symmetric_tag
        )
        values, _ = gaussx_linalg.eig(operator, rank=1, oversample=12)
        return values[0]

    slopes = jax.jit(jax.vmap(jax.grad(loss)))(jnp.array([0.0, 0.1]))
    curvature = jax.jit(jax.grad(jax.grad(loss)))(0.0)
    values, basis = jnp.linalg.eigh(LOW_RANK)
    inner = basis.T @ DIRECTION @ basis
    assert jnp.allclose(slopes[0], inner[-1, -1], rtol=RTOL)
    # d²γ/ds² = 2 ∑_j (u_jᵀ S u)² / (γ − γ_j)
    exact = 2 * jnp.sum(inner[:-1, -1] ** 2 / (values[-1] - values[:-1]))
    assert jnp.allclose(curvature, exact, rtol=RTOL)


@pytest.mark.parametrize("scale", [1.0, 1e-8])
@pytest.mark.parametrize("method", ["lanczos", "svd"])
def test_pairs_of_a_periodic_kernel(method, scale):
    """Its eigenvalues come in equal pairs, a sine and a cosine; K = 3 is 1 + 2."""
    days = jnp.arange(N) * 1.0
    lags = jnp.sin(jnp.pi * jnp.subtract.outer(days, days) / N) ** 2
    circulant = jnp.exp(1j * 2 * jnp.pi * jnp.outer(days, days) / N) / N**0.5
    chosen = jnp.isin(jnp.arange(N), jnp.array([0, 1, N - 1]))

    def loss(length):
        K = lx.MatrixLinearOperator(
            scale * jnp.exp(-2 * lags / length**2), lx.positive_semidefinite_tag
        )
        root = gaussx_linalg.root_decomposition(K, rank=3, method=method).root
        return jnp.sum(DIRECTION * (root @ root.T)) / scale

    def exact(length):
        # the eigenvectors of a circulant matrix do not depend on it
        low_rank = (circulant * chosen) @ circulant.conj().T
        return jnp.sum(
            DIRECTION * (jnp.real(low_rank) @ jnp.exp(-2 * lags / length**2))
        )

    slope = jax.jit(jax.grad(loss))(0.7)
    assert jnp.allclose(slope, jax.grad(exact)(0.7), rtol=RTOL)


def test_a_small_third_singular_value():
    """s_3² is lost in rounding in float32, s_3 is not."""
    left = jnp.linalg.qr(jr.normal(jr.key(5), (N, N)))[0]
    right = jnp.linalg.qr(jr.normal(jr.key(6), (N, N)))[0][:, :9]
    values = jnp.array([1.0, 0.5, 5e-3, 2e-3, 1e-3, 0, 0, 0, 0])
    A = (left[:, :9] * values) @ right.T

    def loss(A):
        U, _, Vt = gaussx_linalg.svd(lx.MatrixLinearOperator(A), rank=3)
        return U[0] @ Vt[:, 1]

    step = left[:, 2:3] @ right[:, 3:4].T
    # dP is zero but for v_4: du_3 = u_4 s_4 / (s_3² − s_4²), dv_3 = v_4 s_3 / (…)
    slope = 5e-3 * left[0, 2] * right[1, 3] + 2e-3 * left[0, 3] * right[1, 2]
    gradient = jax.jit(jax.grad(loss))(A)
    expected = slope / (5e-3**2 - 2e-3**2)
    assert jnp.allclose(jnp.sum(gradient * step), expected, rtol=10 * RTOL)
