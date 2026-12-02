"""Tests for the fixed-point smoother (gaussx#913), against `rts_smoother`."""

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx


def _model(key, state_size=3, obs_size=2, num_steps=12):
    keys = jr.split(key, 6)
    A = jr.normal(keys[0], (state_size, state_size))
    transition = 0.9 * A / jnp.linalg.norm(A, 2)
    B = jr.normal(keys[1], (state_size, state_size))
    process_noise = 0.1 * (B @ B.T) + 0.05 * jnp.eye(state_size)
    obs_model = jr.normal(keys[2], (obs_size, state_size))
    C = jr.normal(keys[3], (obs_size, obs_size))
    obs_noise = 0.2 * (C @ C.T) + 0.1 * jnp.eye(obs_size)
    observations = jr.normal(keys[4], (num_steps, obs_size))
    init_mean = jr.normal(keys[5], (state_size,))
    init_cov = jnp.eye(state_size)
    return (
        transition,
        obs_model,
        process_noise,
        obs_noise,
        observations,
        init_mean,
        init_cov,
    )


def _state(mean, cov):
    return gaussx.GaussianState(
        mean=mean, cov=lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)
    )


@pytest.mark.x64_only(reason="matches rts_smoother to 1e-10")
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("save", [0, 4, 10])
def test_matches_rts_smoother(seed, save):
    F, H, Q, R, ys, m0, P0 = _model(jr.key(seed))
    filtered = gaussx.kalman_filter(F, H, Q, R, ys, m0, P0)
    smoothed_means, smoothed_covs = gaussx.rts_smoother(filtered, F)

    fp = gaussx.fixed_point_init(
        _state(filtered.filtered_means[save], filtered.filtered_covs[save])
    )
    for t in range(save + 1, ys.shape[0]):
        fp = gaussx.fixed_point_step(fp, F, Q, H, R, ys[t])

    assert jnp.allclose(fp.smoothed.mean, smoothed_means[save], atol=1e-10)
    assert jnp.allclose(fp.smoothed.cov.as_matrix(), smoothed_covs[save], atol=1e-10)
    # The filtered half is the ordinary filter.
    assert jnp.allclose(fp.filtered.mean, filtered.filtered_means[-1], atol=1e-10)
    assert jnp.allclose(
        fp.filtered.cov.as_matrix(), filtered.filtered_covs[-1], atol=1e-10
    )


@pytest.mark.x64_only(reason="matches rts_smoother to 1e-10")
def test_scan_carry_has_fixed_size():
    """Under ``lax.scan`` the carry keeps its shapes whatever the step count.

    `lax.scan` requires the carry's structure and shapes to stay the same, so
    a run of any length uses the memory of one carry; the result still
    matches the smoother.
    """
    F, H, Q, R, ys, m0, P0 = _model(jr.key(3), num_steps=40)
    filtered = gaussx.kalman_filter(F, H, Q, R, ys, m0, P0)
    smoothed_means, _ = gaussx.rts_smoother(filtered, F)
    save = 5
    fp = gaussx.fixed_point_init(
        _state(filtered.filtered_means[save], filtered.filtered_covs[save])
    )

    @jax.jit
    def run(fp, observations):
        def body(carry, y):
            return gaussx.fixed_point_step(carry, F, Q, H, R, y), None

        return jax.lax.scan(body, fp, observations)[0]

    final = run(fp, ys[save + 1 :])
    shapes = jax.tree.map(jnp.shape, (fp, final))
    assert shapes[0] == shapes[1]
    assert jnp.allclose(final.smoothed.mean, smoothed_means[save], atol=1e-10)


def test_init_copies_the_filtered_state():
    state = _state(jnp.array([1.0, 2.0]), jnp.array([[2.0, 0.5], [0.5, 1.0]]))
    fp = gaussx.fixed_point_init(state)
    assert jnp.allclose(fp.smoothed.mean, state.mean)
    assert jnp.allclose(fp.cross, state.cov.as_matrix())


def test_float32_stays_float32():
    f32 = jnp.float32
    F, H, Q, R, ys, m0, P0 = jax.tree.map(lambda x: x.astype(f32), _model(jr.key(4)))
    fp = gaussx.fixed_point_init(_state(m0, P0))
    fp = gaussx.fixed_point_step(fp, F, Q, H, R, ys[0])
    for leaf in jax.tree.leaves(fp):
        assert leaf.dtype == f32
