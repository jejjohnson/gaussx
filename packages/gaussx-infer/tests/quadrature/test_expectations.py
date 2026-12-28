"""Tests for Gaussian expectation functions."""

import jax
import jax.extend
import jax.numpy as jnp
import lineax as lx
import pytest

from gaussx_infer._quadrature._expectations import (
    cost_expectation,
    gradient_expectation,
    log_likelihood_expectation,
    mean_expectation,
)
from gaussx_infer._quadrature._gauss_hermite import GaussHermiteIntegrator
from gaussx_infer._quadrature._monte_carlo import MonteCarloIntegrator
from gaussx_infer._quadrature._taylor import TaylorIntegrator
from gaussx_infer._quadrature._types import GaussianState
from gaussx_linalg._testing import default_tolerances


def _make_state():
    mean = jnp.array([1.0, 2.0])
    cov = lx.MatrixLinearOperator(
        jnp.array([[1.0, 0.0], [0.0, 1.0]]),
        lx.positive_semidefinite_tag,
    )
    return GaussianState(mean=mean, cov=cov)


class TestMeanExpectation:
    def test_linear_fn(self):
        """E[Ax + b] = A @ mu + b for linear functions."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)

        A = jnp.array([[2.0, 0.0], [0.0, 3.0]])
        b = jnp.array([1.0, -1.0])
        fn = lambda x: A @ x + b

        result = mean_expectation(fn, state, integrator)
        expected = A @ state.mean + b
        assert jnp.allclose(result, expected, atol=1e-10)

    @pytest.mark.parametrize("order", [1, 2])
    def test_taylor_mean_equals_integrate(self, order):
        """The mean-only path is the mean `integrate` returns."""
        root = jnp.array([[1.0, 0.2], [0.5, 0.9], [0.1, -0.4]])  # Σ of rank 2
        state = GaussianState(
            jnp.array([0.3, -0.2, 0.5]),
            lx.MatrixLinearOperator(root @ root.T, lx.positive_semidefinite_tag),
        )
        fn = lambda x: jnp.stack([jnp.sin(x[0]) * x[1], x[2] ** 2, x[0] * x[2]])
        integrator = TaylorIntegrator(order=order)
        expected = integrator.integrate(fn, state).state.mean
        result = mean_expectation(fn, state, integrator)
        rtol, atol = default_tolerances(result.dtype)
        assert jnp.allclose(result, expected, rtol=rtol, atol=atol)

    def test_taylor_mean_of_custom_vjp(self):
        """A map without forward mode still has a second-order mean."""

        @jax.custom_vjp
        def square(x):
            return x**2

        square.defvjp(lambda x: (x**2, x), lambda x, ct: (2.0 * x * ct,))
        # E[x²] = μ² + σ² = [2, 5]
        result = mean_expectation(square, _make_state(), TaylorIntegrator(order=2))
        assert jnp.allclose(result, jnp.array([2.0, 5.0]), rtol=1e-6)

    @pytest.mark.parametrize("order", [1, 2])
    def test_taylor_mean_builds_no_output_covariance(self, order):
        """gh-1019: 3000 outputs, and no array of 3000 × 3000."""
        weights = jnp.ones((3000, 2))
        state = _make_state()
        integrator = TaylorIntegrator(order=order)
        jaxpr = jax.make_jaxpr(
            lambda m: mean_expectation(
                lambda x: jnp.sin(weights @ x),
                GaussianState(m, state.cov),
                integrator,
            )
        )(state.mean)
        assert max(_sizes(jaxpr.jaxpr)) <= 6000


def _sizes(jaxpr):
    """The size of every array a jaxpr computes, calls included."""
    for equation in jaxpr.eqns:
        yield from (v.aval.size for v in equation.outvars)
        for inner in jax.extend.core.jaxprs_in_params(equation.params):
            yield from _sizes(inner)


class TestGradientExpectation:
    def test_linear_fn(self):
        """E[nabla (a^T x)] = a for linear functions."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)

        a = jnp.array([3.0, -1.0])
        fn = lambda x: jnp.dot(a, x)

        result = gradient_expectation(fn, state, integrator)
        assert jnp.allclose(result, a, atol=1e-6)

    def test_quadratic_fn_mc(self):
        """E[nabla x^2] = 2 * mu for quadratic via MC."""
        state = _make_state()
        integrator = MonteCarloIntegrator(n_samples=20000, key=jax.random.key(42))

        fn = lambda x: jnp.sum(x**2)
        result = gradient_expectation(fn, state, integrator)
        expected = 2.0 * state.mean
        assert jnp.allclose(result, expected, atol=0.2)


class TestLogLikelihoodExpectation:
    def test_quadratic_log_likelihood_is_exact(self):
        """E[-½|x|²] = -½(|μ|² + tr Σ) = -3.5 for μ = (1, 2) and Σ = I."""
        state = _make_state()
        integrator = GaussHermiteIntegrator(order=5)

        def log_lik(x):
            return -0.5 * jnp.sum(x**2)

        result = log_likelihood_expectation(log_lik, state, integrator)
        assert result.shape == ()
        assert jnp.allclose(result, -3.5, atol=1e-6)


class TestCostExpectation:
    def test_quadratic_cost_is_exact(self):
        """E|x − 0|² = |μ|² + tr Σ = 5 + 2 = 7 for μ = (1, 2) and Σ = I."""
        state = _make_state()
        integrator = GaussHermiteIntegrator(order=5)

        pred_fn = lambda x: x  # identity prediction
        cost_fn = lambda pred, target: jnp.sum((pred - target) ** 2)
        target = jnp.zeros(2)

        result = cost_expectation(pred_fn, cost_fn, state, target, integrator)
        assert result.shape == ()
        assert jnp.allclose(result, 7.0, atol=1e-6)


# gh-323: mean-only path and the contraction in assemble_propagation_result.


def test_mean_expectation_point_rule_matches_integrate():
    from gaussx_infer._quadrature._gauss_hermite import GaussHermiteIntegrator

    state = _make_state()
    fn = lambda x: jnp.stack([jnp.sin(x[0]) * x[1], jnp.exp(-(x**2).sum())])
    for integ in (
        GaussHermiteIntegrator(order=8),
        MonteCarloIntegrator(n_samples=64, key=jax.random.key(0)),
    ):
        got = mean_expectation(fn, state, integ)
        ref = integ.integrate(fn, state).state.mean
        assert jnp.allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "dtype",
    [
        jnp.float32,
        pytest.param(jnp.float64, marks=pytest.mark.x64_only(reason="float64 case")),
    ],
)
def test_assemble_matches_broadcast_formula(dtype):
    from gaussx_infer._quadrature._assembly import assemble_propagation_result

    keys = jax.random.split(jax.random.key(0), 4)
    P, N, M = 9, 3, 4
    chi = jax.random.normal(keys[0], (P, N), dtype)
    Y = jax.random.normal(keys[1], (P, M), dtype)
    w_m = jax.random.uniform(keys[2], (P,), dtype)
    w_c = w_m - 0.05  # signed, like the scaled unscented centre weight
    mu = jnp.ones(N, dtype)

    r = assemble_propagation_result(chi, Y, mu, w_m, w_c)

    mu_y = w_m @ Y
    dy, dx = Y - mu_y, chi - mu
    Sigma = sum(w_c[p] * jnp.outer(dy[p], dy[p]) for p in range(P))
    cross = sum(w_c[p] * jnp.outer(dx[p], dy[p]) for p in range(P))
    rtol, atol = default_tolerances(chi)
    assert r.state.mean.dtype == r.cross_cov.dtype == dtype
    assert r.state.cov.as_matrix().dtype == dtype
    assert jnp.allclose(r.state.mean, mu_y, rtol=rtol, atol=atol)
    assert jnp.allclose(r.state.cov.as_matrix(), Sigma, rtol=rtol, atol=atol)
    assert jnp.allclose(r.cross_cov, cross, rtol=rtol, atol=atol)
