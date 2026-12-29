"""sde_forced_response against closed forms and small explicit steps (gh-1060)."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from gaussx_infer import IntegratedWienerSDE, MaternSDE, sde_forced_response


X64 = jax.config.jax_enable_x64
TIMES = jnp.array([0.0, 0.5, 0.9, 2.0, 3.5])


def _matern(lengthscale, order):
    return MaternSDE(jnp.asarray(1.0), jnp.asarray(lengthscale), order=order)


def _response(kernel, forcing, times, **kwargs):
    states = sde_forced_response(kernel, TIMES, forcing, times, **kwargs)
    return states @ kernel.sde_params().H[0]


@pytest.mark.parametrize("parallel", [False, True])
def test_constant_input_has_the_closed_form(parallel):
    # dx/dt = -x/ℓ + 1 from rest: ℓ (1 - exp(-t/ℓ)); held after the last time.
    t = jnp.array([7.0, 0.0, 0.2, 2.0, 3.5])
    got = _response(_matern(2.0, 0), jnp.ones(5), t, parallel=parallel)
    np.testing.assert_allclose(got, 2.0 * (1 - jnp.exp(-t / 2.0)), atol=1e-6)


def test_two_inputs_match_small_explicit_steps():
    kernel = _matern(1.5, 1)
    forcing = jr.normal(jr.key(0), (5, 2))
    gain = jnp.array([[0.3, 0.0], [1.0, -2.0]])
    drift, row = np.asarray(kernel.sde_params().F), np.asarray(kernel.sde_params().H[0])
    n_steps, end = 20_000, 4.0
    dt = end / n_steps
    x, path = np.zeros(2), []
    held = np.searchsorted(np.asarray(TIMES), (np.arange(n_steps) + 0.5) * dt) - 1
    for u in (np.asarray(forcing) @ np.asarray(gain).T)[held]:
        # Midpoint rule, error O(dt²)
        half = x + 0.5 * dt * (drift @ x + u)
        x = x + dt * (drift @ half + u)
        path.append(row @ x)
    query = jnp.array([1.0, 2.6, 4.0])
    expected = [path[round(float(t) / dt) - 1] for t in query]
    got = _response(kernel, forcing, query, input_matrix=gain)
    np.testing.assert_allclose(got, expected, atol=1e-6 if X64 else 1e-5)


def test_zero_before_the_first_time_and_an_integrator_works():
    got = _response(IntegratedWienerSDE(jnp.asarray(1.0), order=0), jnp.ones(5), TIMES)
    np.testing.assert_allclose(got, TIMES, atol=1e-6)
    before = _response(_matern(2.0, 1), jnp.ones(5), jnp.array([-3.0, -1e-3]))
    np.testing.assert_array_equal(before, 0.0)


def test_the_gradient_in_the_lengthscale_matches_finite_differences():
    forcing = jr.normal(jr.key(1), (5,))
    query = jnp.array([-1.0, 0.0, 1.0, 4.0])

    def loss(lengthscale):
        return jnp.sum(_response(_matern(lengthscale, 1), forcing, query) ** 2)

    at, h = jnp.asarray(1.3), 1e-5 if X64 else 1e-2
    slope = (loss(at + h) - loss(at - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(loss)(at), slope, rtol=1e-6 if X64 else 1e-2)


def test_one_forcing_time():
    states = sde_forced_response(
        _matern(2.0, 0), jnp.zeros(1), jnp.ones(1), jnp.array([1.0])
    )
    np.testing.assert_allclose(states[0, 0], 2 * (1 - np.exp(-0.5)), rtol=1e-6)


def test_the_units_of_the_input_do_not_matter():
    kernel, query = _matern(2.0, 0), jnp.array([0.5, 4.0])
    small = _response(kernel, jnp.ones(5), query)
    gain = jnp.full((1, 1), 1e8)
    large = _response(kernel, jnp.ones(5), query, input_matrix=gain)
    np.testing.assert_allclose(large, 1e8 * small, rtol=1e-6)


def test_wrong_shapes_raise():
    with pytest.raises(ValueError, match="one row per forcing time"):
        sde_forced_response(_matern(1.0, 0), TIMES, jnp.ones(4), TIMES)
    with pytest.raises(ValueError, match="column of the input matrix"):
        sde_forced_response(_matern(1.0, 0), TIMES, jnp.ones((5, 2)), TIMES)


def test_float32_stays_float32():
    kernel = MaternSDE(jnp.float32(1.0), jnp.float32(2.0), order=1)
    times = TIMES.astype(jnp.float32)
    states = sde_forced_response(kernel, times, jnp.ones(5, jnp.float32), times)
    assert states.dtype == jnp.float32
