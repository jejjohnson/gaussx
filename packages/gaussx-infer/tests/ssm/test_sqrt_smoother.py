"""Tests for the square-root backward conditional and RTS step."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import gaussx_infer
from gaussx_linalg._testing import random_pd_matrix


def _model(key, state_size=3, obs_size=2, num_steps=10):
    keys = jr.split(key, 6)
    A = jr.normal(keys[0], (state_size, state_size))
    transition = 0.9 * A / jnp.linalg.norm(A, 2)
    # 0.1 (B Bᵀ + ½ I) and 0.2 (C Cᵀ + ½ I)
    process_noise = 0.1 * random_pd_matrix(keys[1], state_size, jitter=0.5)
    obs_model = jr.normal(keys[2], (obs_size, state_size))
    obs_noise = 0.2 * random_pd_matrix(keys[3], obs_size, jitter=0.5)
    observations = jr.normal(keys[4], (num_steps, obs_size))
    init_mean = jr.normal(keys[5], (state_size,))
    return transition, obs_model, process_noise, obs_noise, observations, init_mean


def _sqrt_smoother(F, L_eta, H, L_eps, ys, m0, L0):
    """Square-root filter from the start state, then the RTS pass.

    Each step predicts, then updates (exactly when ``L_eps`` is ``None``);
    the smoothed list starts with the start state.
    """
    m, L = m0, L0
    means, chols, chain = [m], [L], []
    for t in range(ys.shape[0]):
        chain.append(gaussx_infer.sqrt_backward_conditional(m, L, F, L_eta))
        m, L = gaussx_infer.sqrt_kalman_predict(m, L, F, L_eta)
        m, L, _, _ = gaussx_infer.sqrt_kalman_update(m, L, H, L_eps, ys[t])
        means.append(m)
        chols.append(L)
    smoothed = [(means[-1], chols[-1])]
    for gain, offset, chol_backward in reversed(chain):
        smoothed.append(
            gaussx_infer.sqrt_rts_step(*smoothed[-1], gain, offset, chol_backward)
        )
    return smoothed[::-1]


def _covariance_smoother(F, Q, H, R, ys, m0, P0):
    """The textbook covariance-form filter and RTS smoother, in dense algebra."""
    m, P = m0, P0
    means, covs = [m], [P]
    for t in range(ys.shape[0]):
        m, P = F @ m, F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = jnp.linalg.solve(S, H @ P).T
        m = m + K @ (ys[t] - H @ m)
        P = P - K @ S @ K.T
        means.append(m)
        covs.append(P)
    smoothed = [(means[-1], covs[-1])]
    for t in range(ys.shape[0] - 1, -1, -1):
        m, P = means[t], covs[t]
        P_pred = F @ P @ F.T + Q
        G = jnp.linalg.solve(P_pred, F @ P).T
        m_next, P_next = smoothed[-1]
        smoothed.append((m + G @ (m_next - F @ m), P + G @ (P_next - P_pred) @ G.T))
    return smoothed[::-1]


@pytest.mark.slow
@pytest.mark.x64_only(reason="matches rts_smoother to 1e-10")
def test_matches_rts_smoother():
    F, H, Q, R, ys, m0 = _model(jr.key(0))
    filtered = gaussx_infer.kalman_filter(F, H, Q, R, ys, m0, jnp.eye(3))
    smoothed_means, smoothed_covs = gaussx_infer.rts_smoother(filtered, F)
    L_eta = jnp.linalg.cholesky(Q)

    mean = filtered.filtered_means[-1]
    chol = jnp.linalg.cholesky(filtered.filtered_covs[-1])
    for t in range(ys.shape[0] - 2, -1, -1):
        filtered_chol = jnp.linalg.cholesky(filtered.filtered_covs[t])
        backward = gaussx_infer.sqrt_backward_conditional(
            filtered.filtered_means[t], filtered_chol, F, L_eta
        )
        mean, chol = gaussx_infer.sqrt_rts_step(mean, chol, *backward)
        assert jnp.allclose(mean, smoothed_means[t], atol=1e-10)
        assert jnp.allclose(chol @ chol.T, smoothed_covs[t], atol=1e-10)
        assert jnp.allclose(chol, jnp.tril(chol))


@pytest.mark.slow
@pytest.mark.x64_only(reason="matches the covariance form to 1e-10")
def test_exact_updates_and_a_known_start():
    """Singular filtered factors: a known start and exact conditioning.

    An ODE filter starts from a known state (L = 0) and observes its
    residual exactly, so every filtered and smoothed covariance is singular;
    the smoother must still match the covariance form.
    """
    F, H, Q, _, ys, m0 = _model(jr.key(3), obs_size=1)
    smoothed = _sqrt_smoother(
        F, jnp.linalg.cholesky(Q), H, None, ys, m0, jnp.zeros((3, 3))
    )
    reference = _covariance_smoother(
        F, Q, H, jnp.zeros((1, 1)), ys, m0, jnp.zeros((3, 3))
    )
    for (m, L), (m_ref, P_ref) in zip(smoothed, reference, strict=True):
        assert jnp.allclose(m, m_ref, atol=1e-10)
        assert jnp.allclose(L @ L.T, P_ref, atol=1e-10)


@pytest.mark.slow
@pytest.mark.x64_only(reason="gradients compared to 1e-8")
def test_grad_through_singular_factors_matches_covariance_form():
    """Exact updates leave singular factors; the gradient stays finite and exact.

    JAX's QR rule divides by the zero pivots of a singular factor, so the
    backward noise and the smoothed factors use a derivative that is exact
    for anything read through L Lᵀ, which is all the loss reads.
    """
    F, H, Q, _, ys, m0 = _model(jr.key(4), obs_size=1, num_steps=5)
    L_eta = jnp.linalg.cholesky(Q)
    P0 = 0.5 * jnp.eye(3)

    def factor_loss(theta):
        smoothed = _sqrt_smoother(
            theta * F, L_eta, H, None, ys, m0, jnp.linalg.cholesky(P0)
        )
        return sum(jnp.sum(m) + jnp.sum(L @ L.T) for m, L in smoothed)

    def covariance_loss(theta):
        smoothed = _covariance_smoother(theta * F, Q, H, jnp.zeros((1, 1)), ys, m0, P0)
        return sum(jnp.sum(m) + jnp.sum(P) for m, P in smoothed)

    theta = jnp.asarray(1.1)
    assert jnp.allclose(factor_loss(theta), covariance_loss(theta), rtol=1e-10)
    grad = jax.grad(factor_loss)(theta)
    assert bool(jnp.isfinite(grad))
    assert jnp.allclose(grad, jax.grad(covariance_loss)(theta), rtol=1e-8)


def test_jit_matches_eager():
    F, _, Q, _, _, m0 = _model(jr.key(5))
    args = (m0, jnp.eye(3), F, jnp.linalg.cholesky(Q))
    eager = gaussx_infer.sqrt_backward_conditional(*args)
    jitted = jax.jit(gaussx_infer.sqrt_backward_conditional)(*args)
    for left, right in zip(eager, jitted, strict=True):
        assert jnp.allclose(left, right, atol=1e-5)
    step_args = (m0, jnp.eye(3), *eager)
    for left, right in zip(
        gaussx_infer.sqrt_rts_step(*step_args),
        jax.jit(gaussx_infer.sqrt_rts_step)(*step_args),
        strict=True,
    ):
        assert jnp.allclose(left, right, atol=1e-5)


def test_float32_stays_float32():
    f32 = jnp.float32
    F, _, Q, _, _, m0 = jax.tree.map(lambda x: x.astype(f32), _model(jr.key(6)))
    L_eta = jnp.linalg.cholesky(Q)
    backward = gaussx_infer.sqrt_backward_conditional(
        m0, jnp.eye(3, dtype=f32), F, L_eta
    )
    outputs = gaussx_infer.sqrt_rts_step(m0, jnp.eye(3, dtype=f32), *backward)
    for out in (*backward, *outputs):
        assert out.dtype == f32
        assert bool(jnp.all(jnp.isfinite(out)))


def test_large_factors_do_not_overflow_the_gain():
    # L (F L)ᵀ = 1e38 · 10 overflows float32; G = Σ Fᵀ / (F Σ Fᵀ + Q) does not
    f32 = jnp.float32
    gain, _, _ = gaussx_infer.sqrt_backward_conditional(
        jnp.zeros(1, dtype=f32),
        jnp.array([[1e19]], dtype=f32),
        jnp.array([[10.0]], dtype=f32),
        jnp.array([[1e20]], dtype=f32),
    )
    # G = 1e39 / (1e40 + 1e40) = 0.05
    assert jnp.allclose(gain, 0.05, rtol=1e-5)
