"""Tests for `bryson_frazier_smoother` (gaussx#981).

Against `rts_smoother` where that works, and against the dense Gaussian
posterior where the predicted covariance is singular.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import gaussx_infer
from gaussx_infer._einx import rearrange
from gaussx_linalg._testing import random_pd_matrix


def _model(num_steps=9, state_size=3, obs_size=2):
    """A random time-varying model with nonsingular predicted covariances."""
    keys = jr.split(jr.key(3), 6)

    def pd_stack(key, size):
        return jax.vmap(lambda k: random_pd_matrix(k, size, jitter=0.5))(
            jr.split(key, num_steps)
        )

    A = jr.normal(keys[0], (num_steps, state_size, state_size))
    F = jax.vmap(lambda a: 0.9 * a / jnp.linalg.norm(a, 2))(A)
    H = jr.normal(keys[1], (num_steps, obs_size, state_size))
    Q, R = 0.1 * pd_stack(keys[2], state_size), 0.2 * pd_stack(keys[3], obs_size)
    y = jr.normal(keys[4], (num_steps, obs_size))
    return F, H, Q, R, y, jr.normal(keys[5], (state_size,)), jnp.eye(state_size)


def _dense_posterior(F, H, Q, R, y, m0, P0):
    """Mean and marginal covariances of x_1:T ∣ y_1:T from the joint Gaussian."""
    num_steps, state_size = F.shape[0], F.shape[-1]
    means, covs = [], {}
    mean, cov = m0, P0
    for t in range(num_steps):
        mean, cov = F[t] @ mean, F[t] @ cov @ F[t].T + Q[t]
        means.append(mean)
        covs[t, t] = cov
        for s in range(t):
            covs[t, s] = F[t] @ covs[t - 1, s]
            covs[s, t] = covs[t, s].T
    steps = range(num_steps)
    K = jnp.block([[covs[t, s] for s in steps] for t in steps])
    big_H = jax.scipy.linalg.block_diag(*H)
    big_R = jax.scipy.linalg.block_diag(*R)
    S = big_H @ K @ big_H.T + big_R
    prior_mean = jnp.concatenate(means)
    gain = jnp.linalg.solve(S, big_H @ K).T
    post_mean = prior_mean + gain @ (rearrange(y, "t m -> (t m)") - big_H @ prior_mean)
    post_cov = K - gain @ big_H @ K
    blocks = [slice(t * state_size, (t + 1) * state_size) for t in steps]
    return (
        jnp.stack([post_mean[b] for b in blocks]),
        jnp.stack([post_cov[b, b] for b in blocks]),
    )


def _averages(lengthscale=6.0, days=16):
    """Daily means and 8-day composites of a Matérn-3/2 process.

    Both windows open together every eighth day, so the two integrals are
    equal until the first daily one is reset. Each step ends one day: the
    integral that starts a new window is zeroed before the step.
    """
    kernel = gaussx_infer.MaternSDE(
        variance=jnp.asarray(1.0), lengthscale=lengthscale, order=1
    )
    sde = gaussx_infer.augment_with_integrals(kernel, n_integrals=2)
    F, Q = sde.discretise_sequence(jnp.ones(days))
    opens = jnp.stack([jnp.ones(days), jnp.arange(days) % 8 == 0]).T
    keep = jnp.pad(1.0 - opens, ((0, 0), (2, 0)), constant_values=1.0)
    F = F * keep[:, None, :]
    H = jnp.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0 / 8.0]])
    H = jnp.broadcast_to(H, (days, 2, 4))
    R = jnp.broadcast_to(jnp.diag(jnp.array([0.01, 0.005])), (days, 2, 2))
    mask = jnp.stack([jnp.ones(days, bool), jnp.arange(days) % 8 == 7]).T
    y = jnp.where(mask, jr.normal(jr.key(5), (days, 2)), jnp.nan)
    return F, H, Q, R, y, jnp.zeros(4), sde.initial_covariance(), mask


@pytest.mark.x64_only(reason="matches rts_smoother to 1e-10")
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("masking", ["none", "step", "channel"])
def test_matches_rts_smoother(masking, parallel):
    F, H, Q, R, y, m0, P0 = _model()
    mask = {
        "none": None,
        "step": jnp.arange(9) % 3 != 1,
        "channel": jr.bernoulli(jr.key(8), 0.6, (9, 2)),
    }[masking]
    if mask is not None:
        y = jnp.where(mask if mask.ndim == 2 else mask[:, None], y, jnp.nan)
    state = gaussx_infer.kalman_filter(F, H, Q, R, y, m0, P0, mask=mask)
    want_mean, want_cov = gaussx_infer.rts_smoother(state, F)
    mean, cov = gaussx_infer.bryson_frazier_smoother(
        state, F, H, R, y, mask=mask, parallel=parallel
    )
    assert jnp.allclose(mean, want_mean, atol=1e-10)
    assert jnp.allclose(cov, want_cov, atol=1e-10)


@pytest.mark.x64_only(reason="matches rts_smoother to 1e-10")
def test_time_invariant_model():
    F, H, Q, R, y, m0, P0 = _model()
    F, H, Q, R = F[0], H[0], Q[0], R[0]
    state = gaussx_infer.kalman_filter(F, H, Q, R, y, m0, P0)
    want_mean, want_cov = gaussx_infer.rts_smoother(state, F)
    mean, cov = gaussx_infer.bryson_frazier_smoother(state, F, H, R, y)
    assert jnp.allclose(mean, want_mean, atol=1e-10)
    assert jnp.allclose(cov, want_cov, atol=1e-10)


@pytest.mark.x64_only(reason="a prior variance of 1e8")
def test_wide_prior_once_the_data_pin_the_state():
    """Correcting the filtered moments keeps the digits the predicted ones lose."""
    F, _, Q, R, y, m0, P0 = _model(obs_size=3)
    H = jnp.broadcast_to(jnp.eye(3), (9, 3, 3))
    state = gaussx_infer.kalman_filter(F, H, Q, R, y, m0, 1e8 * P0)
    _, want_cov = gaussx_infer.rts_smoother(state, F)
    _, cov = gaussx_infer.bryson_frazier_smoother(state, F, H, R, y)
    assert jnp.allclose(cov, want_cov, atol=1e-6)


@pytest.mark.x64_only(reason="matches the dense posterior to 1e-10")
@pytest.mark.parametrize("parallel", [False, True])
def test_windows_that_open_together(parallel):
    """The predicted covariance is singular, and the posterior still exact."""
    F, H, Q, R, y, m0, P0, mask = _averages()
    kalman = (
        gaussx_infer.parallel_kalman_filter if parallel else gaussx_infer.kalman_filter
    )
    state = kalman(F, H, Q, R, y, m0, P0, mask=mask)
    # The two integrals are the same variable after the first day.
    assert jnp.linalg.matrix_rank(state.predicted_covs[0]) == 3

    mean, cov = gaussx_infer.bryson_frazier_smoother(
        state, F, H, R, y, mask=mask, parallel=parallel
    )
    # A masked entry is an observation of nothing: a zero row and unit noise.
    dense_H = jnp.where(mask[:, :, None], H, 0.0)
    dense_R = jnp.where(mask[:, :, None], R, jnp.eye(2))
    want_mean, want_cov = _dense_posterior(
        F, dense_H, Q, dense_R, jnp.where(mask, y, 0.0), m0, P0
    )
    assert jnp.allclose(mean, want_mean, atol=1e-10)
    assert jnp.allclose(cov, want_cov, atol=1e-10)


@pytest.mark.x64_only(reason="central differences")
def test_gradient_with_a_singular_predicted_covariance():
    def loss(lengthscale):
        F, H, Q, R, y, m0, P0, mask = _averages(lengthscale, days=8)
        state = gaussx_infer.kalman_filter(F, H, Q, R, y, m0, P0, mask=mask)
        mean, cov = gaussx_infer.bryson_frazier_smoother(state, F, H, R, y, mask=mask)
        return jnp.sum(jnp.sin(mean)) + jnp.sum(cov)

    at, step = jnp.asarray(6.0), 1e-4
    want = (loss(at + step) - loss(at - step)) / (2 * step)
    assert jnp.allclose(jax.grad(loss)(at), want, rtol=1e-6)


@pytest.mark.x64_only(reason="the reference is float64")
@pytest.mark.parametrize("parallel", [False, True])
def test_float32_on_a_long_chain(parallel):
    F, H, Q, R, y, m0, P0, mask = _averages(days=1000)

    def smooth(dtype):
        F_, H_, Q_, R_, y_, m0_, P0_ = (
            a.astype(dtype) for a in (F, H, Q, R, y, m0, P0)
        )
        state = gaussx_infer.kalman_filter(F_, H_, Q_, R_, y_, m0_, P0_, mask=mask)
        return gaussx_infer.bryson_frazier_smoother(
            state, F_, H_, R_, y_, mask=mask, parallel=parallel
        )

    mean, cov = smooth(jnp.float32)
    want_mean, want_cov = smooth(jnp.float64)
    assert mean.dtype == cov.dtype == jnp.float32
    # Measured: 5e-6 on the mean and 1e-6 on the covariance.
    assert jnp.allclose(mean, want_mean, atol=1e-4)
    assert jnp.allclose(cov, want_cov, atol=1e-5)
