"""Tests for `augment_with_integrals` (gaussx#980)."""

import jax
import jax.numpy as jnp
import pytest

import gaussx_infer


def _matern(order, variance=1.3, lengthscale=0.7):
    return gaussx_infer.MaternSDE(
        variance=jnp.asarray(variance),
        lengthscale=jnp.asarray(lengthscale),
        order=order,
    )


def _bases():
    quasi_periodic = gaussx_infer.QuasiPeriodicSDE(
        _matern(1),
        gaussx_infer.PeriodicSDE(
            variance=jnp.asarray(1.0),
            lengthscale=jnp.asarray(1.0),
            period=jnp.asarray(2.0),
            n_harmonics=2,
        ),
    )
    return {
        "matern12": _matern(0),
        "matern32": _matern(1),
        "matern52": _matern(2),
        "sum": gaussx_infer.SumSDE((_matern(0), _matern(2))),
        "quasi_periodic": quasi_periodic,
    }


@pytest.mark.x64_only(reason="compares two discretisations to 1e-12")
@pytest.mark.parametrize("n_integrals", [1, 3])
@pytest.mark.parametrize("name", list(_bases()))
def test_matches_the_full_matrix_exponential(name, n_integrals):
    base = _bases()[name]
    params = base.sde_params()
    size = base.state_dim + n_integrals
    drift = jnp.zeros((size, size))
    drift = drift.at[: base.state_dim, : base.state_dim].set(params.F)
    drift = drift.at[base.state_dim :, : base.state_dim].set(params.H)
    diffusion = jnp.pad(params.L @ params.Q_c @ params.L.T, (0, n_integrals))

    sde = gaussx_infer.augment_with_integrals(base, n_integrals)
    # On both sides of the Matérn switch at λΔt = 2. The reference itself loses
    # digits with the step (1.5e-12 at λΔt = 8), so the long one stays short.
    for dt in (jnp.asarray(0.05), jnp.asarray(1.5)):
        F, Q = sde.discretise(dt)
        want_F, want_Q = gaussx_infer.discretize_mfd(drift, diffusion, dt)
        assert F.shape == (size, size) == (sde.state_dim, sde.state_dim)
        assert jnp.allclose(F, want_F, rtol=1e-12, atol=1e-12)
        assert jnp.allclose(Q, want_Q, rtol=1e-12, atol=1e-12)


@pytest.mark.x64_only(reason="checks a closed form to 1e-12")
@pytest.mark.parametrize("window", [0.1, 1.0, 5.0, 700.0])
def test_variance_of_an_average(window):
    """Var of the mean over [0, b]: the double integral of the kernel."""
    variance, lengthscale = 1.3, 0.7
    rate = jnp.sqrt(3.0) / lengthscale
    sde = gaussx_infer.augment_with_integrals(_matern(1, variance, lengthscale))
    F, Q = sde.discretise(jnp.asarray(window))
    cov = F @ sde.initial_covariance() @ F.T + Q

    G = (
        2 * window / rate
        + (3 / rate**2 + window / rate) * jnp.exp(-rate * window)
        - 3 / rate**2
    )
    # G subtracts terms of size 3/λ², which limits this reference at a short window
    assert jnp.allclose(cov[-1, -1], 2 * variance * G, rtol=1e-10)


@pytest.mark.x64_only(reason="compares to 1e-12")
@pytest.mark.parametrize("order", [0, 1, 2])
def test_two_half_steps_make_one(order):
    sde = gaussx_infer.augment_with_integrals(_matern(order), 2)
    F1, Q1 = sde.discretise(jnp.asarray(0.4))
    F2, Q2 = sde.discretise(jnp.asarray(1.9))
    F, Q = sde.discretise(jnp.asarray(2.3))
    assert jnp.allclose(F2 @ F1, F, atol=1e-12)
    assert jnp.allclose(F2 @ Q1 @ F2.T + Q2, Q, atol=1e-12)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("lengthscale", [1e-2, 1e6])
def test_a_long_gap_is_finite(order, lengthscale):
    """1000 lengthscales, where x forgets everything and Q reaches Σ_x,∞."""
    base = _matern(order, 1.0, lengthscale)
    sde = gaussx_infer.augment_with_integrals(base)
    F, Q = sde.discretise(jnp.asarray(1e3 * lengthscale))
    size = base.state_dim
    assert jnp.all(jnp.isfinite(F)) and jnp.all(jnp.isfinite(Q))
    assert jnp.allclose(Q[:size, :size], base.initial_covariance(), rtol=1e-5)


@pytest.mark.x64_only(reason="matches the components to 1e-12")
def test_a_long_gap_in_a_sum_of_two_scales():
    """A gap of 5000 of the short lengthscales, too long for the exponential."""
    parts = _matern(1, 1.0, 2.5), _matern(0, 0.5, 1e-2)
    dt = jnp.asarray(50.0)
    F, Q = gaussx_infer.augment_with_integrals(gaussx_infer.SumSDE(parts)).discretise(
        dt
    )
    steps = [gaussx_infer.augment_with_integrals(p).discretise(dt) for p in parts]
    assert jnp.allclose(F[-1, :2], steps[0][0][-1, :2], rtol=1e-12)
    assert jnp.allclose(F[-1, 2:3], steps[1][0][-1, :1], rtol=1e-12)
    assert jnp.allclose(Q[-1, -1], steps[0][1][-1, -1] + steps[1][1][-1, -1])
    assert jnp.all(jnp.isfinite(Q))


def test_zero_step_changes_nothing():
    F, Q = gaussx_infer.augment_with_integrals(_matern(1), 2).discretise(jnp.zeros(()))
    assert jnp.allclose(F, jnp.eye(4))
    assert jnp.allclose(Q, 0.0)


@pytest.mark.x64_only(reason="central differences")
@pytest.mark.parametrize("dt", [0.3, 4.0])
def test_gradients_match_central_differences(dt):
    @jax.jit
    @jax.value_and_grad
    def loss(theta):
        sde = gaussx_infer.augment_with_integrals(_matern(1, theta[0], theta[1]))
        F, Q = sde.discretise(jnp.asarray(dt))
        return jnp.sum(jnp.sin(F)) + jnp.sum(jnp.cos(Q))

    theta = jnp.array([1.3, 0.7])
    step = 1e-5
    want = jnp.stack(
        [
            (loss(theta + step * e)[0] - loss(theta - step * e)[0]) / (2 * step)
            for e in jnp.eye(2)
        ]
    )
    assert jnp.allclose(loss(theta)[1], want, rtol=1e-6)


@pytest.mark.parametrize("name", ["matern32", "sum"])
def test_float32_is_preserved(name):
    base = jax.tree.map(lambda x: x.astype(jnp.float32), _bases()[name])
    sde = gaussx_infer.augment_with_integrals(base, 2)
    F, Q = sde.discretise_sequence(jnp.array([0.1, 9.0], dtype=jnp.float32))
    assert F.dtype == Q.dtype == sde.initial_covariance().dtype == jnp.float32
    assert jnp.all(jnp.isfinite(F)) and jnp.all(jnp.isfinite(Q))


def test_needs_at_least_one_integral():
    with pytest.raises(ValueError, match="at least 1"):
        gaussx_infer.augment_with_integrals(_matern(0), 0)
