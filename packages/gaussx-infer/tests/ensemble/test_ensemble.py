"""Tests for ensemble covariance and cross-covariance recipes."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

from gaussx_infer import (
    ensemble_covariance,
    ensemble_cross_covariance,
    ensemble_kalman_gain,
)
from gaussx_linalg._operators import LowRankUpdate
from gaussx_linalg._testing import key_sequence, tree_allclose


def test_ensemble_covariance_shape(getkey):
    J, N = 10, 5
    particles = jr.normal(getkey(), (J, N))
    C = ensemble_covariance(particles)
    assert isinstance(C, LowRankUpdate)
    assert C.as_matrix().shape == (N, N)


def test_ensemble_covariance_matches_dense(getkey):
    J, N = 20, 4
    particles = jr.normal(getkey(), (J, N))
    C = ensemble_covariance(particles)

    # Dense reference
    mean = jnp.mean(particles, axis=0)
    dev = particles - mean
    expected = (dev.T @ dev) / J

    assert tree_allclose(C.as_matrix(), expected, rtol=1e-4)


def test_ensemble_covariance_matches_numpy_divisors(getkey):
    J, N = 20, 4
    particles = jr.normal(getkey(), (J, N))

    mle = ensemble_covariance(particles)
    bessel = ensemble_covariance(particles, bessel=True)

    expected_mle = np.cov(particles.T, ddof=0)
    expected_bessel = np.cov(particles.T, ddof=1)

    assert tree_allclose(mle.as_matrix(), jnp.asarray(expected_mle), atol=1e-10)
    assert tree_allclose(bessel.as_matrix(), jnp.asarray(expected_bessel), atol=1e-10)


def test_ensemble_covariance_symmetric(getkey):
    particles = jr.normal(getkey(), (15, 6))
    C = ensemble_covariance(particles)
    mat = C.as_matrix()
    assert tree_allclose(mat, mat.T, atol=1e-10)


def test_ensemble_cross_covariance(getkey):
    J, N, M = 20, 5, 3
    theta = jr.normal(getkey(), (J, N))
    G = jr.normal(getkey(), (J, M))

    C = ensemble_cross_covariance(theta, G)
    assert C.shape == (N, M)

    # Dense reference
    dev_theta = theta - jnp.mean(theta, axis=0, keepdims=True)
    dev_G = G - jnp.mean(G, axis=0, keepdims=True)
    expected = (dev_theta.T @ dev_G) / J

    assert tree_allclose(C, expected, rtol=1e-5)


def test_ensemble_cross_covariance_matches_bessel_reference(getkey):
    J, N, M = 20, 5, 3
    theta = jr.normal(getkey(), (J, N))
    G = jr.normal(getkey(), (J, M))

    C = ensemble_cross_covariance(theta, G, bessel=True)

    dev_theta = theta - jnp.mean(theta, axis=0, keepdims=True)
    dev_G = G - jnp.mean(G, axis=0, keepdims=True)
    expected = (dev_theta.T @ dev_G) / (J - 1)

    assert tree_allclose(C, expected, atol=1e-10)


@pytest.mark.slow
def test_ensemble_kalman_gain_matches_dense_linear_gaussian(getkey):
    J, N, M = 16, 5, 3
    particles = jr.normal(getkey(), (J, N))
    H = jr.normal(getkey(), (M, N))
    obs_particles = particles @ H.T
    obs_var = jnp.linspace(0.2, 0.6, M)
    obs_noise = lx.DiagonalLinearOperator(obs_var)

    K = ensemble_kalman_gain(particles, obs_particles, obs_noise, bessel=True)

    dev_x = particles - jnp.mean(particles, axis=0, keepdims=True)
    dev_y = obs_particles - jnp.mean(obs_particles, axis=0, keepdims=True)
    cross_cov = (dev_x.T @ dev_y) / (J - 1)
    obs_cov = (dev_y.T @ dev_y) / (J - 1)
    S = obs_cov + jnp.diag(obs_var)
    expected = jnp.linalg.solve(S, cross_cov.T).T

    assert tree_allclose(K, expected, atol=1e-7)


def test_ensemble_kalman_gain_mle_divisor(getkey):
    J, N, M = 16, 5, 3
    particles = jr.normal(getkey(), (J, N))
    H = jr.normal(getkey(), (M, N))
    obs_particles = particles @ H.T
    obs_var = jnp.linspace(0.2, 0.6, M)
    obs_noise = lx.DiagonalLinearOperator(obs_var)

    K = ensemble_kalman_gain(particles, obs_particles, obs_noise, bessel=False)

    dev_x = particles - jnp.mean(particles, axis=0, keepdims=True)
    dev_y = obs_particles - jnp.mean(obs_particles, axis=0, keepdims=True)
    cross_cov = (dev_x.T @ dev_y) / J
    obs_cov = (dev_y.T @ dev_y) / J
    S = obs_cov + jnp.diag(obs_var)
    expected = jnp.linalg.solve(S, cross_cov.T).T

    assert tree_allclose(K, expected, atol=1e-7)


@pytest.mark.slow
def test_ensemble_recipes_jit_grad_and_vmap(getkey):
    J, N, M = 10, 4, 2
    particles = jr.normal(getkey(), (J, N))
    H = jr.normal(getkey(), (M, N))
    obs_var = jnp.linspace(0.2, 0.4, M)
    obs_noise = lx.DiagonalLinearOperator(obs_var)

    def gain_loss(particles):
        obs_particles = particles @ H.T
        K = ensemble_kalman_gain(particles, obs_particles, obs_noise)
        return jnp.sum(K)

    jitted = jax.jit(gain_loss)(particles)
    grad = jax.grad(gain_loss)(particles)
    vmapped = eqx.filter_vmap(
        lambda particles: ensemble_kalman_gain(
            particles,
            particles @ H.T,
            obs_noise,
        )
    )(jnp.stack([particles, particles + 0.1]))

    assert jnp.isfinite(jitted)
    assert grad.shape == particles.shape
    assert tree_allclose(
        vmapped[0],
        ensemble_kalman_gain(particles, particles @ H.T, obs_noise),
    )


def test_ensemble_kalman_gain_rejects_mismatched_ensemble_size(getkey):
    particles = jr.normal(getkey(), (10, 4))
    obs_particles = jr.normal(getkey(), (8, 2))
    obs_noise = lx.DiagonalLinearOperator(jnp.ones(2))
    with pytest.raises(ValueError, match="ensemble size"):
        ensemble_kalman_gain(particles, obs_particles, obs_noise)


def test_ensemble_covariance_rejects_bessel_with_singleton(getkey):
    particles = jr.normal(getkey(), (1, 4))
    with pytest.raises(ValueError, match="Bessel"):
        ensemble_covariance(particles, bessel=True)


def test_ensemble_cross_covariance_rejects_bessel_with_singleton(getkey):
    theta = jr.normal(getkey(), (1, 4))
    G = jr.normal(getkey(), (1, 2))
    with pytest.raises(ValueError, match="Bessel"):
        ensemble_cross_covariance(theta, G, bessel=True)


def test_ensemble_kalman_gain_rejects_bessel_with_singleton(getkey):
    particles = jr.normal(getkey(), (1, 4))
    obs_particles = jr.normal(getkey(), (1, 2))
    obs_noise = lx.DiagonalLinearOperator(jnp.ones(2))
    # default bessel=True for ensemble_kalman_gain
    with pytest.raises(ValueError, match="Bessel"):
        ensemble_kalman_gain(particles, obs_particles, obs_noise)


def test_ensemble_covariance_rejects_empty_ensemble():
    with pytest.raises(ValueError, match="at least one particle"):
        ensemble_covariance(jnp.zeros((0, 4)))


def test_ensemble_kalman_gain_avoids_capacitance_when_ensemble_is_large():
    """With J >> M the gain needs only an (M, M) solve (gh-282, gh-372)."""
    nextkey = key_sequence(0)
    J, N, M = 200, 3, 2
    particles = jr.normal(nextkey(), (J, N))
    obs_particles = particles[:, :M] + 0.1 * jr.normal(nextkey(), (J, M))
    R = lx.DiagonalLinearOperator(jnp.full(M, 0.5))
    jaxpr = str(
        jax.make_jaxpr(lambda p, o: ensemble_kalman_gain(p, o, R))(
            particles, obs_particles
        )
    )
    assert f"[{J},{J}]" not in jaxpr


@pytest.mark.x64_only(reason="routes compared to rtol=1e-10")
@pytest.mark.parametrize("J", [5, 50])
@pytest.mark.parametrize("M", [2, 20])
def test_ensemble_kalman_gain_routes_agree(J, M):
    """gh-372: ``dense_innovation`` forces each route; they agree."""
    nextkey = key_sequence(1)
    N = 3
    particles = jr.normal(nextkey(), (J, N))
    obs_particles = jr.normal(nextkey(), (J, M))
    R = lx.DiagonalLinearOperator(jnp.linspace(0.2, 0.6, M))

    dense = ensemble_kalman_gain(particles, obs_particles, R, dense_innovation=True)
    woodbury = ensemble_kalman_gain(particles, obs_particles, R, dense_innovation=False)
    default = ensemble_kalman_gain(particles, obs_particles, R)
    assert tree_allclose(dense, woodbury, rtol=1e-10, atol=1e-12)
    # The default is exactly one of the two routes, chosen by J >= M.
    assert jnp.array_equal(default, dense if J >= M else woodbury)


def test_ensemble_kalman_gain_woodbury_route_forms_the_capacitance():
    """``dense_innovation=False`` keeps the (J, J) Woodbury route on request."""
    nextkey = key_sequence(2)
    J, N, M = 40, 3, 2
    particles = jr.normal(nextkey(), (J, N))
    obs_particles = jr.normal(nextkey(), (J, M))
    R = lx.DiagonalLinearOperator(jnp.full(M, 0.5))

    def jaxpr(dense_innovation):
        return str(
            jax.make_jaxpr(
                lambda p, o: ensemble_kalman_gain(
                    p, o, R, dense_innovation=dense_innovation
                )
            )(particles, obs_particles)
        )

    assert f"[{J},{J}]" in jaxpr(False)
    assert f"[{J},{J}]" not in jaxpr(True)
