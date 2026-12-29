"""ChangePointSDE, and the methods of SDEKernel that take times (gh-1061)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussx_infer import (
    ChangePointSDE,
    IntegratedWienerSDE,
    MaternSDE,
    ProductSDE,
    SumSDE,
    augment_with_integrals,
    kalman_filter,
    sde_autocovariance,
)
from gaussx_linalg._einx import rearrange


TIMES = jnp.array([0.0, 0.4, 1.1, 1.9, 3.2, 3.3, 5.0])
TOL = 1e-10 if jax.config.jax_enable_x64 else 1e-4


def _matern(variance, lengthscale, order=1):
    return MaternSDE(
        variance=jnp.asarray(variance),
        lengthscale=jnp.asarray(lengthscale),
        order=order,
    )


def _switch(dates=(1.5, 3.0)):
    kernels = (_matern(1.0, 2.0), _matern(3.0, 0.5), _matern(0.4, 1.0))
    return ChangePointSDE(kernels=kernels, change_points=jnp.asarray(dates))


def _dense(kernel, times):
    """Cov(f(t_i), f(t_j)) and the state covariances, step by step."""
    transitions, noises = map(np.asarray, kernel.discretise_times(times))
    row = np.asarray(kernel.measurement_row())[0]
    n = len(times)
    states = [np.asarray(kernel.initial_covariance_at(times[0]))]
    for a, q in zip(transitions[1:], noises[1:], strict=True):
        states.append(a @ states[-1] @ a.T + q)
    gram = np.zeros((n, n))
    for i in range(n):
        cross = states[i]
        for j in range(i, n):
            if j > i:
                cross = transitions[j] @ cross
            gram[i, j] = gram[j, i] = row @ cross @ row
    return gram, states


def test_extra_times_do_not_change_the_law():
    # A step that crosses dates is the composition of steps split anywhere,
    # including at the dates themselves.
    kernel = _switch()
    fine = jnp.sort(jnp.concatenate([TIMES, jnp.array([1.5, 2.2, 3.0, 4.0])]))
    keep = np.searchsorted(np.asarray(fine), np.asarray(TIMES))
    coarse, _ = _dense(kernel, TIMES)
    dense, _ = _dense(kernel, fine)
    np.testing.assert_allclose(coarse, dense[np.ix_(keep, keep)], atol=TOL)


def test_each_regime_reaches_its_own_variance():
    # 40 lengthscales after a date the variance is that of the new kernel.
    kernel = _switch((10.0, 50.0))
    gram, _ = _dense(kernel, jnp.array([0.0, 9.0, 45.0, 120.0]))
    np.testing.assert_allclose(np.diag(gram), [1.0, 1.0, 3.0, 0.4], atol=1e-5)


def test_equal_regimes_are_the_plain_kernel():
    plain = _matern(1.3, 0.8)
    kernel = ChangePointSDE(kernels=(plain, plain), change_points=jnp.array([1.5]))
    gram, _ = _dense(kernel, TIMES)
    lags = jnp.abs(jnp.subtract.outer(TIMES, TIMES))
    np.testing.assert_allclose(gram, sde_autocovariance(plain, lags), atol=TOL)


@pytest.mark.parametrize(("date", "regime"), [(9.0, 0), (-60.0, 1)])
def test_a_date_outside_the_record_leaves_one_regime(date, regime):
    # With the date long before the record, the start has relaxed to the
    # second law, which `initial_covariance_at` accounts for.
    kernels = (_matern(1.0, 2.0), _matern(3.0, 0.5))
    kernel = ChangePointSDE(kernels=kernels, change_points=jnp.array([date]))
    gram, _ = _dense(kernel, TIMES)
    lags = jnp.abs(jnp.subtract.outer(TIMES, TIMES))
    expected = sde_autocovariance(kernels[regime], lags)
    np.testing.assert_allclose(gram, expected, atol=1e-5)


def test_start_after_a_date_equals_a_record_that_began_before_it():
    kernel = _switch()
    _, states = _dense(kernel, jnp.array([0.0, 2.0, 4.0]))
    for i, time in enumerate((0.0, 2.0, 4.0)):
        got = kernel.initial_covariance_at(jnp.asarray(time))
        np.testing.assert_allclose(got, states[i], atol=TOL)


def _evidence(kernel, y, noise=0.1):
    transitions, noises = kernel.discretise_times(TIMES)
    start = kernel.initial_covariance_at(TIMES[0])
    state = kalman_filter(
        transitions,
        kernel.measurement_row(),
        noises,
        jnp.full((1, 1), noise),
        rearrange(y, "time -> time 1"),
        jnp.zeros(kernel.state_dim),
        start,
    )
    return state.log_likelihood


def test_kalman_evidence_matches_the_dense_gaussian_inside_a_sum():
    kernel = SumSDE(kernels=(_switch(), _matern(0.5, 4.0, order=0)))
    y = jnp.sin(2.0 * TIMES)
    gram, _ = _dense(kernel, TIMES)
    parts = _dense(kernel.kernels[0], TIMES)[0] + _dense(kernel.kernels[1], TIMES)[0]
    np.testing.assert_allclose(gram, parts, atol=TOL)
    covariance = gram + 0.1 * np.eye(len(TIMES))
    _, logdet = np.linalg.slogdet(covariance)
    quad = np.asarray(y) @ np.linalg.solve(covariance, np.asarray(y))
    expected = -0.5 * (quad + logdet + len(TIMES) * np.log(2 * np.pi))
    np.testing.assert_allclose(_evidence(kernel, y), expected, rtol=100 * TOL)


def test_the_gradient_in_the_date_matches_finite_differences():
    y = jnp.sin(2.0 * TIMES)

    @jax.jit
    @jax.value_and_grad
    def loss(date):
        kernels = (_matern(1.0, 2.0), _matern(3.0, 0.5))
        return _evidence(
            ChangePointSDE(kernels=kernels, change_points=jnp.atleast_1d(date)), y
        )

    date, h = jnp.asarray(2.5), 1e-2 if TOL > 1e-6 else 1e-5
    slope = (loss(date + h)[0] - loss(date - h)[0]) / (2 * h)
    rtol = 5e-2 if TOL > 1e-6 else 1e-6
    np.testing.assert_allclose(loss(date)[1], slope, rtol=rtol)


def test_the_gradient_where_two_dates_coincide_moves_no_total_length():
    # Equal regimes: the evidence does not depend on the dates at all.
    y = jnp.sin(2.0 * TIMES)
    plain = _matern(1.3, 0.8)

    def loss(dates):
        return _evidence(ChangePointSDE(kernels=(plain,) * 3, change_points=dates), y)

    slope = jax.grad(loss)(jnp.array([1.5, 1.5]))
    np.testing.assert_allclose(slope, 0.0, atol=1e-8 if TOL < 1e-6 else 1e-2)


@pytest.mark.parametrize("kernel", [_matern(1.3, 0.8), IntegratedWienerSDE(0.7)])
def test_defaults_equal_the_methods_that_take_steps(kernel):
    steps = jnp.concatenate([jnp.zeros(1), jnp.diff(TIMES)])
    for got, expected in zip(
        kernel.discretise_times(TIMES), kernel.discretise_sequence(steps), strict=True
    ):
        np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(kernel.measurement_row(), kernel.sde_params().H)
    np.testing.assert_array_equal(
        kernel.initial_covariance_at(TIMES[3]), kernel.initial_covariance()
    )


def test_what_has_no_answer_raises():
    kernel = _switch()
    assert not kernel.stationary
    with pytest.raises(NotImplementedError, match="measurement_row"):
        kernel.sde_params()
    with pytest.raises(NotImplementedError, match="discretise_times"):
        kernel.discretise(jnp.asarray(0.1))
    with pytest.raises(NotImplementedError):
        ProductSDE(kernel1=kernel, kernel2=_matern(1.0, 1.0)).sde_params()
    with pytest.raises(NotImplementedError):
        augment_with_integrals(kernel).discretise(jnp.asarray(0.1))
    with pytest.raises(ValueError, match="not stationary"):
        sde_autocovariance(kernel, TIMES)


def test_bad_arguments_raise():
    one, two = _matern(1.0, 1.0), _matern(1.0, 1.0, order=2)
    with pytest.raises(ValueError, match="at least one"):
        ChangePointSDE(kernels=(), change_points=jnp.zeros(0))
    with pytest.raises(ValueError, match="change_points of shape"):
        ChangePointSDE(kernels=(one, one), change_points=jnp.zeros(2))
    with pytest.raises(ValueError, match="state_dim"):
        ChangePointSDE(kernels=(one, two), change_points=jnp.zeros(1))
    with pytest.raises(eqx.EquinoxRuntimeError, match="non-decreasing"):
        _switch((3.0, 1.0)).discretise_times(TIMES)


def test_float32_stays_float32():
    kernels = tuple(
        MaternSDE(jnp.float32(v), jnp.float32(ell), order=1)
        for v, ell in ((1.0, 2.0), (3.0, 0.5))
    )
    kernel = ChangePointSDE(
        kernels=kernels, change_points=jnp.array([1.5], dtype=jnp.float32)
    )
    times = TIMES.astype(jnp.float32)
    out = (*kernel.discretise_times(times), kernel.initial_covariance_at(times[0]))
    assert {a.dtype for a in out} == {jnp.dtype("float32")}


def test_a_first_regime_without_a_stationary_law_must_hold_at_the_start():
    """Its variance at a later start depends on when it began, which is unknown."""
    kernel = ChangePointSDE(
        kernels=(
            IntegratedWienerSDE(jnp.asarray(1.0), order=0),
            MaternSDE(jnp.asarray(1.0), jnp.asarray(1.0), order=0),
        ),
        change_points=jnp.array([1.0]),
    )
    inside = kernel.initial_covariance_at(jnp.asarray(0.5))
    assert jnp.allclose(inside, kernel.kernels[0].initial_covariance())
    with pytest.raises(RuntimeError, match="must start before the first date"):
        kernel.initial_covariance_at(jnp.asarray(2.0))
