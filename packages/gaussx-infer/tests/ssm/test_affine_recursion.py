"""Tests for `affine_recursion` (gaussx#979), against a Python loop."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gaussx_infer
from gaussx_linalg._testing import random_pd_matrix


def _problem(num_steps, state_size=3):
    """Random stable F_t (which do not commute), c_t, C_t, x₀ and P₀."""
    keys = jr.split(jr.key(num_steps), 5)
    A = jr.normal(keys[0], (num_steps, state_size, state_size))
    transition = jax.vmap(lambda a: 0.9 * a / jnp.linalg.norm(a, 2))(A)
    offset = jr.normal(keys[1], (num_steps, state_size))
    init = jr.normal(keys[2], (state_size,))
    noise = jax.vmap(lambda k: random_pd_matrix(k, state_size))(
        jr.split(keys[3], num_steps)
    )
    return transition, offset, init, noise, random_pd_matrix(keys[4], state_size)


def _loop(transition, offset, init, noise, init_cov, reverse):
    steps = range(offset.shape[0])
    state, cov, states, covs = init, init_cov, {}, {}
    for t in reversed(steps) if reverse else steps:
        state = transition[t] @ state + offset[t]
        cov = transition[t] @ cov @ transition[t].T + noise[t]
        states[t], covs[t] = state, cov
    return jnp.stack([states[t] for t in steps]), jnp.stack([covs[t] for t in steps])


def _tol():
    return 1e-12 if jax.config.jax_enable_x64 else 1e-4


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("num_steps", [1, 2, 3, 11])
def test_matches_a_loop(num_steps, reverse, parallel):
    F, c, x0, C, P0 = _problem(num_steps)
    options = {"reverse": reverse, "parallel": parallel}
    want_states, want_covs = _loop(F, c, x0, C, P0, reverse)

    states, covs = gaussx_infer.affine_recursion(
        F, c, x0, noise=C, init_cov=P0, **options
    )
    assert jnp.allclose(states, want_states, atol=_tol())
    assert jnp.allclose(covs, want_covs, atol=_tol())

    alone = gaussx_infer.affine_recursion(F, c, x0, **options)
    assert jnp.allclose(alone, want_states, atol=_tol())


def test_initial_covariance_defaults_to_zero():
    F, c, x0, C, P0 = _problem(4)
    _, covs = gaussx_infer.affine_recursion(F, c, x0, noise=C)
    _, want = _loop(F, c, x0, C, jnp.zeros_like(P0), False)
    assert jnp.allclose(covs, want, atol=_tol())


def test_initial_covariance_needs_noise():
    F, c, x0, _, P0 = _problem(2)
    with pytest.raises(ValueError, match="init_cov needs noise"):
        gaussx_infer.affine_recursion(F, c, x0, init_cov=P0)


@pytest.mark.parametrize("parallel", [False, True])
def test_no_steps(parallel):
    F, c, x0, C, _ = _problem(3)
    states, covs = gaussx_infer.affine_recursion(
        F[:0], c[:0], x0, noise=C[:0], parallel=parallel
    )
    assert states.shape == (0, 3)
    assert covs.shape == (0, 3, 3)


@pytest.mark.parametrize("reverse", [False, True])
def test_gradients_agree_between_the_paths(reverse):
    problem = _problem(5)

    def loss(args, parallel):
        F, c, x0, C, P0 = args
        states, covs = gaussx_infer.affine_recursion(
            F, c, x0, noise=C, init_cov=P0, reverse=reverse, parallel=parallel
        )
        return jnp.sum(jnp.sin(states)) + jnp.sum(jnp.cos(covs))

    sequential = jax.grad(loss)(problem, False)
    parallel = jax.grad(loss)(problem, True)
    for got, want in zip(parallel, sequential, strict=True):
        assert jnp.any(want != 0.0)
        assert jnp.allclose(got, want, atol=10 * _tol())


@pytest.mark.parametrize("parallel", [False, True])
def test_vmap_matches_a_loop(parallel):
    F, c, _, _, _ = _problem(5)
    starts = jr.normal(jr.key(1), (4, 3))

    def run(x0):
        return gaussx_infer.affine_recursion(F, c, x0, parallel=parallel)

    want = jnp.stack([run(x0) for x0 in starts])
    assert jnp.allclose(jax.vmap(run)(starts), want, atol=_tol())


@pytest.mark.parametrize("parallel", [False, True])
def test_integer_and_numpy_inputs(parallel):
    states, covs = gaussx_infer.affine_recursion(
        np.full((3, 1, 1), 0.5),
        np.ones((3, 1), dtype=int),
        np.array([1]),
        noise=np.ones((3, 1, 1), dtype=int),
        parallel=parallel,
    )
    assert jnp.allclose(states[:, 0], jnp.array([1.5, 1.75, 1.875]))
    assert jnp.allclose(covs[:, 0, 0], jnp.array([1.0, 1.25, 1.3125]))


@pytest.mark.parametrize("parallel", [False, True])
def test_float32_is_preserved(parallel):
    F, c, x0, C, P0 = (a.astype(jnp.float32) for a in _problem(3))
    states, covs = gaussx_infer.affine_recursion(
        F, c, x0, noise=C, init_cov=P0, parallel=parallel
    )
    assert states.dtype == covs.dtype == jnp.float32
