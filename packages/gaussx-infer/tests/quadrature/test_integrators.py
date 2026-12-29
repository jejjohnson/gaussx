"""Tests for integrator implementations."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_infer._quadrature._adf import AssumedDensityFilter
from gaussx_infer._quadrature._cubature import CubatureIntegrator
from gaussx_infer._quadrature._expectations import mean_expectation
from gaussx_infer._quadrature._fifth_order import FifthOrderCubatureIntegrator
from gaussx_infer._quadrature._gauss_hermite import GaussHermiteIntegrator
from gaussx_infer._quadrature._hessian import LowRankHessian, ProbedHessian
from gaussx_infer._quadrature._monte_carlo import MonteCarloIntegrator
from gaussx_infer._quadrature._taylor import TaylorIntegrator
from gaussx_infer._quadrature._types import GaussianState
from gaussx_infer._quadrature._unscented import UnscentedIntegrator
from gaussx_linalg._testing import default_tolerances


def _linear_fn(x):
    """Linear function: f(x) = A @ x + b."""
    A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
    b = jnp.array([1.0, -1.0])
    return A @ x + b


def _make_state():
    """Create a simple 2D Gaussian state."""
    mean = jnp.array([1.0, 2.0])
    cov = lx.MatrixLinearOperator(
        jnp.array([[1.0, 0.3], [0.3, 0.5]]),
        lx.positive_semidefinite_tag,
    )
    return GaussianState(mean=mean, cov=cov)


def _assert_moments_within_sampling_error(result, state, n_samples, n_sigma=7.0):
    """Bound Monte Carlo moments of ``_linear_fn`` by their sampling distribution.

    The output of the linear map is exactly 𝒩(f(μ), A Σ Aᵀ), so S draws give
    𝕍[ȳᵢ] = Σᵢᵢ / S and 𝕍[Σ̂ᵢⱼ] ≈ (Σᵢᵢ Σⱼⱼ + Σᵢⱼ²) / S, the bands of
    `assert_sample_moments` (gh-220), at its 7 standard deviations.
    """
    A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
    exact_cov = A @ state.cov.as_matrix() @ A.T
    var = jnp.diag(exact_cov)
    mean_sd = jnp.sqrt(var / n_samples)
    cov_sd = jnp.sqrt((jnp.outer(var, var) + exact_cov**2) / n_samples)
    mean_err = jnp.abs(result.state.mean - _linear_fn(state.mean))
    cov_err = jnp.abs(result.state.cov.as_matrix() - exact_cov)
    assert jnp.all(mean_err <= n_sigma * mean_sd), mean_err / mean_sd
    assert jnp.all(cov_err <= n_sigma * cov_sd), cov_err / cov_sd


class TestTaylorIntegrator:
    def test_linear_fn_exact_mean(self):
        """Taylor should be exact for linear functions (mean)."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)
        result = integrator.integrate(_linear_fn, state)

        expected_mean = _linear_fn(state.mean)
        assert jnp.allclose(result.state.mean, expected_mean, atol=1e-10)

    def test_linear_fn_exact_cov(self):
        """Taylor should be exact for linear functions (covariance)."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)
        result = integrator.integrate(_linear_fn, state)

        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        Sigma = state.cov.as_matrix()
        expected_cov = A @ Sigma @ A.T
        assert jnp.allclose(result.state.cov.as_matrix(), expected_cov, atol=1e-10)

    def test_cross_covariance(self):
        """Should compute input-output cross-covariance."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)
        result = integrator.integrate(_linear_fn, state)

        assert result.cross_cov is not None
        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        Sigma = state.cov.as_matrix()
        expected_cross = Sigma @ A.T
        assert jnp.allclose(result.cross_cov, expected_cross, atol=1e-10)

    def test_second_order(self):
        """Second-order Taylor should handle quadratic corrections."""
        state = _make_state()
        integrator = TaylorIntegrator(order=2)

        def quadratic_fn(x):
            return jnp.array([x[0] ** 2, x[1]])

        result = integrator.integrate(quadratic_fn, state)
        # Mean should include Hessian correction for x[0]^2
        # E[x^2] = mu^2 + sigma^2, correction = 0.5 * tr(H @ Sigma)
        # H = [[2, 0], [0, 0]] for first output
        correction = 0.5 * 2.0 * state.cov.as_matrix()[0, 0]
        expected_mean_0 = state.mean[0] ** 2 + correction
        assert jnp.allclose(result.state.mean[0], expected_mean_0, atol=1e-6)

    def test_second_order_covariance(self):
        """2nd-order Taylor includes Hessian covariance correction by default."""
        state = GaussianState(
            mean=jnp.array([1.0]),
            cov=lx.MatrixLinearOperator(
                jnp.array([[0.5]]),
                lx.positive_semidefinite_tag,
            ),
        )
        integrator = TaylorIntegrator(order=2)

        def quadratic_fn(x):
            return jnp.array([x[0] ** 2])

        result = integrator.integrate(quadratic_fn, state)

        expected_cov = jnp.array([[2.5]])
        assert jnp.allclose(result.state.cov.as_matrix(), expected_cov, atol=1e-6)

    def test_second_order_mean_only_same_cov_as_first(self):
        """order=2 + correct_variance=False matches order=1 covariance."""
        state = _make_state()

        def quadratic_fn(x):
            return jnp.array([x[0] ** 2, x[1]])

        result_1st = TaylorIntegrator(order=1).integrate(quadratic_fn, state)
        result_2nd = TaylorIntegrator(order=2, correct_variance=False).integrate(
            quadratic_fn, state
        )

        assert jnp.allclose(
            result_2nd.state.cov.as_matrix(),
            result_1st.state.cov.as_matrix(),
            atol=1e-10,
        )

    def test_jit(self):
        """Should be JIT-compatible."""
        state = _make_state()
        integrator = TaylorIntegrator(order=1)

        result1 = integrator.integrate(_linear_fn, state)
        jitted = jax.jit(integrator.integrate, static_argnums=(0,))
        result2 = jitted(_linear_fn, state)
        assert jnp.allclose(result1.state.mean, result2.state.mean, atol=1e-10)

    @pytest.mark.parametrize("correct_variance", [True, False])
    def test_second_order_matches_the_definition(self, correct_variance):
        """Mean and covariance against ½ tr(H_m Σ) and ½ tr(H_m Σ H_n Σ)."""
        state = _field_state(4)
        mean, covariance = state.mean, state.cov.as_matrix()
        jacobian = jax.jacobian(_field_fn)(mean)
        hessian = jax.hessian(_field_fn)(mean)
        expected_mean = _field_fn(mean) + 0.5 * jnp.array(
            [jnp.trace(h @ covariance) for h in hessian]
        )
        expected = jacobian @ covariance @ jacobian.T
        if correct_variance:
            expected = expected + _exact_correction(hessian, covariance)
        rule = TaylorIntegrator(order=2, correct_variance=correct_variance)
        result = rule.integrate(_field_fn, state).state
        rtol, atol = default_tolerances(mean.dtype)
        assert jnp.allclose(result.mean, expected_mean, rtol=rtol, atol=atol)
        assert jnp.allclose(result.cov.as_matrix(), expected, rtol=rtol, atol=atol)

    def test_second_order_memory(self):
        """gh-1020: D_x = 20 and D_y = 200 took 256 MB with a loop over pairs."""
        weights = jnp.ones((200, 20))

        def covariance(mean):
            state = GaussianState(mean, lx.DiagonalLinearOperator(jnp.ones(20)))
            rule = TaylorIntegrator(order=2)
            result = rule.integrate(lambda x: jnp.sin(weights @ x), state)
            return result.state.cov.as_matrix()

        compiled = jax.jit(covariance).lower(jnp.zeros(20)).compile()
        assert compiled.memory_analysis().temp_size_in_bytes < 30e6


def _field_state(rank, size=6):
    """A Gaussian on ``size`` inputs whose covariance has rank ``rank``."""
    root = jr.normal(jr.key(1), (size, rank))
    cov = lx.MatrixLinearOperator(0.1 * root @ root.T, lx.positive_semidefinite_tag)
    return GaussianState(mean=jnp.linspace(-0.5, 0.5, size), cov=cov)


def _field_fn(x):
    return jnp.stack([jnp.sum(jnp.sin(x)), x[0] * x[1], jnp.exp(x[2]) * x[3]])


def _exact_correction(hessian, covariance):
    return jnp.array(
        [
            [0.5 * jnp.trace(a @ covariance @ b @ covariance) for b in hessian]
            for a in hessian
        ]
    )


class TestApproximateHessian:
    def test_low_rank_exact_at_the_rank(self):
        """Σ of rank 2 needs two directions; more than its rank is fine too."""
        state = _field_state(2)
        exact = TaylorIntegrator(order=2).integrate(_field_fn, state)
        rtol, atol = default_tolerances(state.mean.dtype)
        for rank in (2, 5, 50):
            rule = TaylorIntegrator(order=2, hessian=LowRankHessian(rank))
            result = rule.integrate(_field_fn, state)
            assert jnp.allclose(
                result.state.cov.as_matrix(),
                exact.state.cov.as_matrix(),
                rtol=rtol,
                atol=atol,
            )
            assert jnp.allclose(result.state.mean, exact.state.mean, rtol=rtol)
            assert jnp.allclose(result.cross_cov, exact.cross_cov)

    def test_probes_within_their_standard_error(self):
        """The mean over 200 keys is within 5 standard errors of the truth."""
        state = _field_state(6)
        hessian = jax.hessian(_field_fn)(state.mean)
        exact = _exact_correction(hessian, state.cov.as_matrix())

        def estimate(key):
            return ProbedHessian(20, key).covariance_correction(_field_fn, state)

        draws = jax.vmap(estimate)(jr.split(jr.key(3), 200))
        standard_error = draws.std(0) / jnp.sqrt(200)
        assert jnp.all(jnp.abs(draws.mean(0) - exact) < 5 * standard_error)

    @pytest.mark.parametrize("hessian", [LowRankHessian(4), ProbedHessian(8)])
    def test_jit_vmap_grad(self, hessian):
        """Gradients stay finite where Σ is singular and wider than its rank."""
        state = _field_state(2)
        rule = TaylorIntegrator(order=2, hessian=hessian)

        def total(scale):
            cov = lx.MatrixLinearOperator(
                scale * state.cov.as_matrix(), lx.positive_semidefinite_tag
            )
            result = rule.integrate(_field_fn, GaussianState(state.mean, cov))
            return jnp.sum(result.state.cov.as_matrix())

        scales = jnp.array([0.5, 1.0])
        values, slopes = jax.jit(jax.vmap(jax.value_and_grad(total)))(scales)
        assert jnp.allclose(values[1], total(scales[1]), rtol=1e-3)
        assert jnp.all(jnp.isfinite(slopes))

    def test_probes_with_variances_of_very_different_size(self):
        """Round-off of a variance of 1e8 does not leak into one of 1.

        One output x₁² needs one curvature, 2 a b with a, b = ±1, so every probe
        gives the exact correction ½ tr((2 · 1)²) = 2.
        """
        variances = jnp.array([1e8, 1.0], jnp.float32)
        state = GaussianState(
            jnp.zeros(2, jnp.float32), lx.DiagonalLinearOperator(variances)
        )
        rule = ProbedHessian(4)
        correction = rule.covariance_correction(lambda x: x[1:] ** 2, state)
        assert jnp.allclose(correction, 2.0, rtol=1e-4)

    @pytest.mark.parametrize("hessian", [LowRankHessian(2), ProbedHessian(4)])
    def test_inputs_without_variance(self, hessian):
        """A known input (variance zero) adds nothing; so does Σ = 0."""
        for variances in (jnp.zeros(2), jnp.array([1.0, 0.0])):
            state = GaussianState(jnp.ones(2), lx.DiagonalLinearOperator(variances))
            correction = hessian.covariance_correction(lambda x: x[1:] ** 2, state)
            assert jnp.allclose(correction, 0.0)

    def test_low_rank_gradient_is_exact_at_the_rank(self):
        state = _field_state(2)

        def total(scale, hessian):
            cov = lx.MatrixLinearOperator(
                scale * state.cov.as_matrix(), lx.positive_semidefinite_tag
            )
            rule = TaylorIntegrator(order=2, hessian=hessian)
            result = rule.integrate(_field_fn, GaussianState(state.mean, cov))
            return jnp.sum(result.state.cov.as_matrix())

        slope = jax.grad(total)(1.0, LowRankHessian(3))
        assert jnp.allclose(slope, jax.grad(total)(1.0, None), rtol=1e-3)

    def test_float32_is_kept(self):
        state = GaussianState(
            jnp.zeros(3, jnp.float32),
            lx.MatrixLinearOperator(
                jnp.eye(3, dtype=jnp.float32), lx.positive_semidefinite_tag
            ),
        )
        for hessian in (LowRankHessian(2), ProbedHessian(4)):
            rule = TaylorIntegrator(order=2, hessian=hessian)
            result = rule.integrate(jnp.sin, state).state
            assert result.mean.dtype == jnp.float32
            assert result.cov.as_matrix().dtype == jnp.float32

    def test_rejects_bad_settings(self):
        with pytest.raises(ValueError, match="rank"):
            LowRankHessian(0)
        with pytest.raises(ValueError, match="num_probes"):
            ProbedHessian(0)
        with pytest.raises(ValueError, match="order=2"):
            TaylorIntegrator(order=1, hessian=LowRankHessian(2))


class TestUnscentedIntegrator:
    def test_linear_fn_exact_mean(self):
        """Unscented should be exact for linear functions (mean)."""
        state = _make_state()
        integrator = UnscentedIntegrator(alpha=1.0, beta=0.0, kappa=0.0)
        result = integrator.integrate(_linear_fn, state)

        expected_mean = _linear_fn(state.mean)
        assert jnp.allclose(result.state.mean, expected_mean, atol=1e-6)

    def test_linear_fn_exact_cov(self):
        """Unscented should be exact for linear functions (covariance)."""
        state = _make_state()
        integrator = UnscentedIntegrator(alpha=1.0, beta=0.0, kappa=0.0)
        result = integrator.integrate(_linear_fn, state)

        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        Sigma = state.cov.as_matrix()
        expected_cov = A @ Sigma @ A.T
        assert jnp.allclose(result.state.cov.as_matrix(), expected_cov, atol=1e-5)

    def test_cross_covariance_shape(self):
        """Cross-covariance of a linear map is Σ Aᵀ, with shape (2, 2)."""
        state = _make_state()
        integrator = UnscentedIntegrator()
        result = integrator.integrate(_linear_fn, state)
        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        assert result.cross_cov.shape == (2, 2)
        assert jnp.allclose(result.cross_cov, state.cov.as_matrix() @ A.T, atol=1e-6)

    def test_output_shapes(self):
        """Output dimension can differ from input."""
        state = _make_state()
        integrator = UnscentedIntegrator()

        def expand_fn(x):
            return jnp.array([x[0], x[1], x[0] + x[1]])

        result = integrator.integrate(expand_fn, state)
        # expand_fn is linear with Jacobian J, so the moments are exact.
        J = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        Sigma = state.cov.as_matrix()
        assert result.state.mean.shape == (3,)
        assert result.state.cov.as_matrix().shape == (3, 3)
        assert result.cross_cov.shape == (2, 3)
        assert jnp.allclose(result.state.mean, J @ state.mean, atol=1e-6)
        assert jnp.allclose(result.state.cov.as_matrix(), J @ Sigma @ J.T, atol=1e-5)
        assert jnp.allclose(result.cross_cov, Sigma @ J.T, atol=1e-5)

    def test_jit(self):
        """Should be JIT-compatible."""
        state = _make_state()
        integrator = UnscentedIntegrator()
        result1 = integrator.integrate(_linear_fn, state)
        jitted = jax.jit(integrator.integrate, static_argnums=(0,))
        result2 = jitted(_linear_fn, state)
        assert jnp.allclose(result1.state.mean, result2.state.mean, atol=1e-10)


class TestMonteCarloIntegrator:
    def test_linear_fn_approx_mean(self):
        """MC should approximate linear function mean well."""
        state = _make_state()
        integrator = MonteCarloIntegrator(n_samples=10000, key=jax.random.key(42))
        result = integrator.integrate(_linear_fn, state)

        expected_mean = _linear_fn(state.mean)
        assert jnp.allclose(result.state.mean, expected_mean, atol=0.1)

    def test_cross_covariance(self):
        """Cross-covariance estimates Σ Aᵀ for the linear map."""
        state = _make_state()
        integrator = MonteCarloIntegrator(n_samples=1000, key=jax.random.key(1))
        result = integrator.integrate(_linear_fn, state)
        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        assert result.cross_cov.shape == (2, 2)
        assert jnp.allclose(result.cross_cov, state.cov.as_matrix() @ A.T, atol=0.2)

    def test_jit(self):
        """Should be JIT-compatible via eqx.filter_jit."""
        state = _make_state()
        integrator = MonteCarloIntegrator(n_samples=100, key=jax.random.key(0))
        result1 = integrator.integrate(_linear_fn, state)

        @eqx.filter_jit
        def run(integ, s):
            return integ.integrate(_linear_fn, s)

        result2 = run(integrator, state)
        assert jnp.allclose(result1.state.mean, result2.state.mean, atol=1e-10)


class TestAssumedDensityFilter:
    def test_basic_integration(self):
        """ADF should produce valid output moments."""
        state = _make_state()
        integrator = AssumedDensityFilter(n_samples=5000, key=jax.random.key(42))
        result = integrator.integrate(_linear_fn, state)

        assert result.state.mean.shape == (2,)
        _assert_moments_within_sampling_error(result, state, n_samples=5000)
        # Covariance should be PSD
        eigvals = jnp.linalg.eigvalsh(result.state.cov.as_matrix())
        assert jnp.all(eigvals > 0)

    def test_diagnostics(self):
        """integrate_with_diagnostics should return diagnostic dict."""
        state = _make_state()
        integrator = AssumedDensityFilter(n_samples=2000, key=jax.random.key(0))
        _result, diagnostics = integrator.integrate_with_diagnostics(_linear_fn, state)

        assert diagnostics is not None
        assert "skewness" in diagnostics
        assert "kurtosis" in diagnostics
        assert "min_eigval" in diagnostics
        assert "condition_number" in diagnostics

    def test_linear_fn_gaussian_diagnostics(self):
        """For linear functions, kurtosis should be close to 3 (Gaussian)."""
        state = _make_state()
        integrator = AssumedDensityFilter(n_samples=50000, key=jax.random.key(123))
        _, diagnostics = integrator.integrate_with_diagnostics(_linear_fn, state)
        # Gaussian kurtosis = 3
        assert jnp.allclose(diagnostics["kurtosis"], 3.0, atol=0.3)

    def test_adaptive_regularization(self):
        """Adaptive regularization should scale with output variance."""
        state = _make_state()
        adf_adaptive = AssumedDensityFilter(
            n_samples=1000,
            regularization=1e-6,
            adaptive_regularization=True,
            key=jax.random.key(0),
        )
        adf_fixed = AssumedDensityFilter(
            n_samples=1000,
            regularization=1e-6,
            adaptive_regularization=False,
            key=jax.random.key(0),
        )

        result_adaptive = adf_adaptive.integrate(_linear_fn, state)
        result_fixed = adf_fixed.integrate(_linear_fn, state)

        for result in (result_adaptive, result_fixed):
            _assert_moments_within_sampling_error(result, state, n_samples=1000)

    def test_jit(self):
        """Should be JIT-compatible via eqx.filter_jit."""
        state = _make_state()
        integrator = AssumedDensityFilter(n_samples=100, key=jax.random.key(0))
        result1 = integrator.integrate(_linear_fn, state)

        @eqx.filter_jit
        def run(integ, s):
            return integ.integrate(_linear_fn, s)

        result2 = run(integrator, state)
        assert jnp.allclose(result1.state.mean, result2.state.mean, atol=1e-10)


class TestMomentTransform:
    """The public ``moment_transform`` wrapper around any integrator."""

    def test_matches_integrate(self):
        """Returns the same three moments as ``integrate``, densified."""
        from gaussx_infer import moment_transform

        state = _make_state()
        integrator = UnscentedIntegrator(alpha=1.0)
        result = integrator.integrate(_linear_fn, state)

        mean, cov, cross = moment_transform(
            _linear_fn,
            state.mean,
            state.cov.as_matrix(),
            integrator=integrator,
        )

        assert jnp.allclose(mean, result.state.mean, atol=1e-12)
        assert jnp.allclose(cov, result.state.cov.as_matrix(), atol=1e-12)
        assert jnp.allclose(cross, result.cross_cov, atol=1e-12)

    def test_exact_for_a_linear_map(self):
        """For f(x) = Ax + b the triple is (A mu + b, A S A^T, S A^T)."""
        from gaussx_infer import moment_transform

        state = _make_state()
        matrix = jnp.array([[2.0, 1.0], [0.0, 3.0]])
        sigma = state.cov.as_matrix()

        mean, cov, cross = moment_transform(
            _linear_fn,
            state.mean,
            sigma,
            integrator=UnscentedIntegrator(alpha=1.0),
        )

        assert jnp.allclose(mean, _linear_fn(state.mean), atol=1e-10)
        assert jnp.allclose(cov, matrix @ sigma @ matrix.T, atol=1e-10)
        assert jnp.allclose(cross, sigma @ matrix.T, atol=1e-10)

    def test_defaults_to_unscented(self):
        """The integrator argument is optional."""
        from gaussx_infer import moment_transform

        state = _make_state()
        default = moment_transform(_linear_fn, state.mean, state.cov.as_matrix())
        explicit = moment_transform(
            _linear_fn,
            state.mean,
            state.cov.as_matrix(),
            integrator=UnscentedIntegrator(),
        )

        assert jnp.allclose(default[0], explicit[0], atol=0.0)

    def test_rejects_a_missing_cross_covariance(self):
        """A None cross-covariance is an error, not a silent zero gain."""
        import lineax as lx
        import pytest

        from gaussx_infer import (
            AbstractIntegrator,
            GaussianState,
            PropagationResult,
            moment_transform,
        )

        class _NoCrossCov(AbstractIntegrator):
            def integrate(self, fn, state):
                value = fn(state.mean)
                cov = lx.MatrixLinearOperator(
                    jnp.eye(value.shape[-1]), lx.positive_semidefinite_tag
                )
                return PropagationResult(
                    state=GaussianState(mean=value, cov=cov), cross_cov=None
                )

        state = _make_state()
        with pytest.raises(TypeError, match="cross_cov=None"):
            moment_transform(
                _linear_fn,
                state.mean,
                state.cov.as_matrix(),
                integrator=_NoCrossCov(),
            )


def test_moment_transform_default_is_float32_safe():
    """The public helper must not inherit the unsafe alpha=1e-3 default.

    ``moment_transform`` is documented for building custom filter loops, so
    it needs the same float32-safe rule the filter uses: ``alpha=1e-3``
    recovers even affine moments through cancellation between weights of
    order 1e6.
    """
    from gaussx_infer import moment_transform

    state = _make_state()
    mean, cov, cross = moment_transform(_linear_fn, state.mean, state.cov.as_matrix())
    safe_mean, safe_cov, safe_cross = moment_transform(
        _linear_fn,
        state.mean,
        state.cov.as_matrix(),
        integrator=UnscentedIntegrator(alpha=1.0),
    )
    classic = moment_transform(
        _linear_fn,
        state.mean,
        state.cov.as_matrix(),
        integrator=UnscentedIntegrator(),
    )

    assert jnp.array_equal(mean, safe_mean)
    assert jnp.array_equal(cov, safe_cov)
    assert jnp.array_equal(cross, safe_cross)

    # The classic rule is a numerically different route to the same limit.
    matrix = jnp.array([[2.0, 1.0], [0.0, 3.0]])
    exact = matrix @ state.cov.as_matrix() @ matrix.T
    assert jnp.abs(safe_cov - exact).max() < jnp.abs(classic[1] - exact).max()


class TestFloat32Preservation:
    """A float32 belief must stay float32 through every integrator.

    The suite runs under ``jax_enable_x64``, so a rule that builds its
    points or weights without a dtype silently promotes the propagated
    moments to float64. Regression coverage for gh-219.
    """

    @staticmethod
    def _fn32(x):
        """Affine map whose constants follow ``x``'s dtype.

        ``_linear_fn`` hardcodes float64 literals under x64, which would
        promote the output regardless of the rule under test.
        """
        A = jnp.array([[2.0, 1.0], [0.0, 3.0]], dtype=x.dtype)
        b = jnp.array([1.0, -1.0], dtype=x.dtype)
        return A @ x + b

    def _state32(self):
        mean = jnp.array([1.0, 2.0], dtype=jnp.float32)
        cov = lx.MatrixLinearOperator(
            jnp.array([[1.0, 0.3], [0.3, 0.5]], dtype=jnp.float32),
            lx.positive_semidefinite_tag,
        )
        return GaussianState(mean=mean, cov=cov)

    @pytest.mark.parametrize(
        "integrator",
        [
            TaylorIntegrator(order=1),
            TaylorIntegrator(order=2),
            UnscentedIntegrator(alpha=1.0),
            CubatureIntegrator(),
            FifthOrderCubatureIntegrator(),
            GaussHermiteIntegrator(order=3),
            MonteCarloIntegrator(n_samples=32),
            AssumedDensityFilter(n_samples=32),
        ],
        ids=lambda i: type(i).__name__,
    )
    def test_integrate_preserves_float32(self, integrator):
        state = self._state32()
        result = integrator.integrate(self._fn32, state)

        assert result.state.mean.dtype == jnp.float32
        assert result.state.cov.as_matrix().dtype == jnp.float32
        if result.cross_cov is not None:
            assert result.cross_cov.dtype == jnp.float32

    @pytest.mark.parametrize(
        "integrator",
        [
            UnscentedIntegrator(alpha=1.0),
            CubatureIntegrator(),
            FifthOrderCubatureIntegrator(),
            GaussHermiteIntegrator(order=3),
            MonteCarloIntegrator(n_samples=32),
        ],
        ids=lambda i: type(i).__name__,
    )
    def test_points_and_weights_preserve_float32(self, integrator):
        chi, w_m, w_c = integrator.points_and_weights(self._state32())
        assert chi.dtype == jnp.float32
        assert w_m.dtype == jnp.float32
        assert w_c.dtype == jnp.float32


class TestUnscentedFloat32Alpha:
    """gh-310: alpha=1e-3 loses ~6 digits to cancellation; alpha=1 does not."""

    @staticmethod
    def _sin_moments(alpha, dtype):
        mu = jnp.array([0.3, -0.7], dtype)
        C = jnp.array([[0.5, 0.1], [0.1, 0.3]], dtype)
        state = GaussianState(
            mean=mu, cov=lx.MatrixLinearOperator(C, lx.positive_semidefinite_tag)
        )
        scale = jnp.array([1.0, 2.0], dtype)
        r = UnscentedIntegrator(alpha=alpha).integrate(
            lambda x: jnp.sin(x) * scale, state
        )
        return r.state.mean, r.state.cov.as_matrix()

    @pytest.mark.x64_only(reason="float64 run of the same rule is the reference")
    def test_alpha_one_float32_matches_float64(self):
        m32, S32 = self._sin_moments(1.0, jnp.float32)
        m64, S64 = self._sin_moments(1.0, jnp.float64)
        # Observed ~4e-8 / 2e-7 (float32 rounding); default alpha gives 4e-2.
        assert jnp.allclose(m32, m64, atol=1e-5)
        assert jnp.allclose(S32, S64, atol=1e-5)

    def test_small_alpha_float32_warns(self):
        with pytest.warns(UserWarning, match="alpha=0.001"):
            self._sin_moments(1e-3, jnp.float32)

    @pytest.mark.filterwarnings("error::UserWarning")
    def test_alpha_one_float32_does_not_warn(self):
        self._sin_moments(1.0, jnp.float32)

    @pytest.mark.x64_only(reason="float64 input")
    @pytest.mark.filterwarnings("error::UserWarning")
    def test_default_alpha_float64_does_not_warn(self):
        UnscentedIntegrator().points_and_weights(_make_state())


def test_traced_alpha_does_not_break_sigma_points():
    """Review follow-up: alpha may be traced (no warning check then)."""
    from gaussx_infer._quadrature._quadrature import sigma_points

    state = _make_state()
    chi = jax.jit(lambda a: sigma_points(state.mean, state.cov, alpha=a)[0])(1.0)
    assert chi.shape == (5, 2)


@pytest.mark.filterwarnings("error::UserWarning")
def test_no_warning_when_kappa_cancels_the_centre_weight():
    """N=1, alpha=1e-3, kappa=999999 gives lambda = 0: zero centre weight."""
    from gaussx_infer._quadrature._quadrature import sigma_points

    mean = jnp.zeros(1, jnp.float32)
    cov = lx.MatrixLinearOperator(
        jnp.eye(1, dtype=jnp.float32), lx.positive_semidefinite_tag
    )
    _, w_m, _ = sigma_points(mean, cov, alpha=1e-3, kappa=999999.0)
    assert abs(float(w_m[0])) < 1e-3


_POINT_RULES = [
    pytest.param(GaussHermiteIntegrator(order=5), id="gh"),
    pytest.param(UnscentedIntegrator(alpha=1.0), id="unscented-1"),
    pytest.param(UnscentedIntegrator(alpha=0.5), id="unscented-0.5"),
    pytest.param(CubatureIntegrator(), id="cubature"),
    pytest.param(FifthOrderCubatureIntegrator(), id="fifth"),
    pytest.param(MonteCarloIntegrator(n_samples=20), id="mc"),
    pytest.param(AssumedDensityFilter(n_samples=20), id="adf"),
]


def test_cubature_integer_mean_expectation():
    # Casting 1 / (2 D) to an integer used to zero every weight (gh-751).
    state = GaussianState(jnp.array([1, 2]), lx.DiagonalLinearOperator(jnp.ones(2)))
    result = mean_expectation(lambda x: x, state, CubatureIntegrator())
    assert jnp.allclose(result, state.mean)


@pytest.mark.parametrize("integrator", _POINT_RULES)
@pytest.mark.parametrize(
    "dtype",
    [
        jnp.float32,
        pytest.param(jnp.float64, marks=pytest.mark.x64_only(reason="float64 case")),
    ],
)
def test_integer_mean_matches_floating_mean(integrator, dtype):
    mean = jnp.array([1, 2])
    cov = lx.DiagonalLinearOperator(jnp.ones(2, dtype=dtype))
    actual = integrator.points_and_weights(GaussianState(mean, cov))
    expected = integrator.points_and_weights(GaussianState(mean.astype(dtype), cov))
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == dtype
        assert jnp.array_equal(result, reference)


# gh-375: covariance tag convention; ADF built on the Monte Carlo rule.


@pytest.mark.parametrize(
    "integrator", [*_POINT_RULES, pytest.param(TaylorIntegrator(), id="taylor")]
)
def test_output_cov_tag_follows_guarantees_psd(integrator):
    state = _make_state()
    cov = integrator.integrate(jnp.sin, state).state.cov
    assert lx.is_symmetric(cov)
    assert lx.is_positive_semidefinite(cov) == integrator.guarantees_psd(2)


def test_adf_points_are_monte_carlo_points():
    state = _make_state()
    adf = AssumedDensityFilter(n_samples=16, key=jax.random.key(3))
    mc = MonteCarloIntegrator(n_samples=16, key=jax.random.key(3))
    for a, b in zip(
        adf.points_and_weights(state), mc.points_and_weights(state), strict=True
    ):
        assert jnp.array_equal(a, b)
    with pytest.raises(ValueError, match="n_samples >= 2"):
        AssumedDensityFilter(n_samples=1).integrate(jnp.sin, state)


def test_adf_moments_are_mc_moments_plus_regularisation():
    state = _make_state()
    adf = AssumedDensityFilter(
        n_samples=64, key=jax.random.key(3), adaptive_regularization=False
    )
    mc = MonteCarloIntegrator(n_samples=64, key=jax.random.key(3), regularization=1e-6)
    a, b = adf.integrate(jnp.sin, state), mc.integrate(jnp.sin, state)
    rtol, atol = default_tolerances(a.state.mean)
    assert jnp.allclose(a.state.mean, b.state.mean, rtol=rtol, atol=atol)
    assert jnp.allclose(
        a.state.cov.as_matrix(), b.state.cov.as_matrix(), rtol=rtol, atol=atol
    )
    assert jnp.allclose(a.cross_cov, b.cross_cov, rtol=rtol, atol=atol)
