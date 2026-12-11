"""Tests for infinite-horizon Kalman filter and smoother."""

import jax
import jax.numpy as jnp
import pytest

from gaussx_infer import (
    DAREResult,
    dare,
    infinite_horizon_filter,
    infinite_horizon_smoother,
    kalman_filter,
)


# float64 does not exist in the no-x64 lane (GAUSSX_TEST_X64=0).
FLOAT64 = pytest.param(jnp.float64, marks=pytest.mark.x64_only(reason="float64 case"))


class TestInfiniteHorizonFilter:
    def _stable_system(self, getkey):
        """Create a stable system for testing."""
        D, M = 3, 2
        A = 0.9 * jnp.eye(D)
        H = jax.random.normal(getkey(), (M, D)) * 0.5
        Q = 0.1 * jnp.eye(D)
        R = 0.5 * jnp.eye(M)
        return A, H, Q, R

    def test_log_likelihood_finite(self, getkey):
        """Log-likelihood is finite."""
        A, H, Q, R = self._stable_system(getkey)
        T = 50
        obs = jax.random.normal(getkey(), (T, H.shape[0]))
        state = infinite_horizon_filter(A, H, Q, R, obs)
        assert jnp.isfinite(state.log_likelihood)

    @pytest.mark.slow
    def test_matches_standard_kf_at_convergence(self, getkey):
        """Filtered means converge to standard KF for long sequences."""
        A, H, Q, R = self._stable_system(getkey)
        D, M, T = A.shape[0], H.shape[0], 500
        obs = jax.random.normal(getkey(), (T, M))

        # Standard KF
        init_mean = jnp.zeros(D)
        init_cov = jnp.eye(D)
        kf_state = kalman_filter(A, H, Q, R, obs, init_mean, init_cov)

        # Infinite-horizon KF
        ih_state = infinite_horizon_filter(A, H, Q, R, obs)

        # Compare last 100 time steps (after convergence)
        assert jnp.allclose(
            kf_state.filtered_means[-100:],
            ih_state.filtered_means[-100:],
            atol=0.1,
        )

    def test_precomputed_dare(self, getkey):
        """Accepts precomputed DARE result."""
        A, H, Q, R = self._stable_system(getkey)
        T = 50
        obs = jax.random.normal(getkey(), (T, H.shape[0]))
        dare_result = dare(A, H, Q, R)
        state = infinite_horizon_filter(
            A,
            H,
            Q,
            R,
            obs,
            dare_result=dare_result,
        )
        default = infinite_horizon_filter(A, H, Q, R, obs)
        assert jnp.allclose(state.filtered_means, default.filtered_means, atol=1e-12)
        assert jnp.allclose(state.log_likelihood, default.log_likelihood, atol=1e-12)

    def test_jit_compatible(self, getkey):
        """Works under jax.jit."""
        A, H, Q, R = self._stable_system(getkey)
        T = 30
        obs = jax.random.normal(getkey(), (T, H.shape[0]))
        dare_result = dare(A, H, Q, R)
        state = jax.jit(
            lambda o: infinite_horizon_filter(
                A,
                H,
                Q,
                R,
                o,
                dare_result=dare_result,
            )
        )(obs)
        eager = infinite_horizon_filter(A, H, Q, R, obs, dare_result=dare_result)
        assert jnp.allclose(state.log_likelihood, eager.log_likelihood, atol=1e-12)
        assert jnp.allclose(state.filtered_means, eager.filtered_means, atol=1e-12)


class TestInfiniteHorizonSmoother:
    @pytest.mark.slow
    def test_output_shapes(self, getkey):
        """Smoothed outputs have correct shapes."""
        D, M, T = 3, 2, 50
        A = 0.9 * jnp.eye(D)
        H = jax.random.normal(getkey(), (M, D)) * 0.5
        Q = 0.1 * jnp.eye(D)
        R = 0.5 * jnp.eye(M)
        obs = jax.random.normal(getkey(), (T, M))
        dare_result = dare(A, H, Q, R)
        filt = infinite_horizon_filter(
            A,
            H,
            Q,
            R,
            obs,
            dare_result=dare_result,
        )
        s_means, s_covs = infinite_horizon_smoother(filt, A, Q, dare_result=dare_result)
        assert s_means.shape == (T, D)
        assert s_covs.shape == (T, D, D)
        # Smoothing never increases uncertainty at any step.
        gap = jnp.trace(filt.filtered_covs, axis1=-2, axis2=-1) - jnp.trace(
            s_covs, axis1=-2, axis2=-1
        )
        assert jnp.all(gap >= -1e-10)

    def test_smoother_jit_compatible(self, getkey):
        """Smoother works under jax.jit."""
        D, M, T = 3, 2, 30
        A = 0.9 * jnp.eye(D)
        H = jax.random.normal(getkey(), (M, D)) * 0.5
        Q = 0.1 * jnp.eye(D)
        R = 0.5 * jnp.eye(M)
        obs = jax.random.normal(getkey(), (T, M))
        dare_result = dare(A, H, Q, R)
        filt = infinite_horizon_filter(
            A,
            H,
            Q,
            R,
            obs,
            dare_result=dare_result,
        )

        @jax.jit
        def smooth(filt):
            return infinite_horizon_smoother(filt, A, Q, dare_result=dare_result)

        s_means, s_covs = smooth(filt)
        eager_means, eager_covs = infinite_horizon_smoother(
            filt, A, Q, dare_result=dare_result
        )
        assert jnp.allclose(s_means, eager_means, atol=1e-12)
        assert jnp.allclose(s_covs, eager_covs, atol=1e-12)


@pytest.mark.slow
def test_infinite_horizon_filter_obs_noise_diagonal_operator(getkey):
    """infinite_horizon_filter with operator-typed R matches the array form."""
    import lineax as lx

    N, M, T = 3, 2, 8
    A = 0.9 * jnp.eye(N)
    H = jax.random.normal(getkey(), (M, N)) * 0.5
    Q = 0.1 * jnp.eye(N)
    R_diag = jnp.array([0.3, 0.5])
    R = jnp.diag(R_diag)
    obs = jax.random.normal(getkey(), (T, M))

    ref = infinite_horizon_filter(A, H, Q, R, obs)
    op = infinite_horizon_filter(A, H, Q, lx.DiagonalLinearOperator(R_diag), obs)
    assert jnp.allclose(ref.filtered_means, op.filtered_means, atol=1e-5)
    assert jnp.allclose(ref.log_likelihood, op.log_likelihood, atol=1e-4)


@pytest.mark.slow
def test_infinite_horizon_filter_woodbury_innovation_matches_dense(getkey):
    """Woodbury innovation path matches dense steady-state innovations."""
    import lineax as lx

    N, M, T = 4, 32, 8
    A = 0.8 * jnp.eye(N)
    H = jax.random.normal(getkey(), (M, N)) * 0.2
    Q = 0.05 * jnp.eye(N)
    R_diag = 0.3 + 0.1 * jnp.linspace(0.0, 1.0, M)
    R = jnp.diag(R_diag)
    obs = jax.random.normal(getkey(), (T, M))

    ref = infinite_horizon_filter(A, H, Q, R, obs)
    got = infinite_horizon_filter(
        A,
        H,
        Q,
        lx.DiagonalLinearOperator(R_diag),
        obs,
        woodbury_innovation=True,
    )

    assert jnp.allclose(ref.filtered_means, got.filtered_means, atol=1e-5)
    assert jnp.allclose(ref.log_likelihood, got.log_likelihood, atol=1e-4)


class TestNonConvergedDARE:
    """gh-294: a non-converged steady state must not be used silently."""

    @staticmethod
    def _unconverged():
        A, H = jnp.array([[0.999]]), jnp.array([[1.0]])
        Q, R = jnp.array([[1e-4]]), jnp.array([[1.0]])
        result = dare(A, H, Q, R)
        bad = DAREResult(
            P_inf=result.P_inf, K_inf=result.K_inf, converged=jnp.array(False)
        )
        y = jax.random.normal(jax.random.key(0), (5, 1))
        return A, H, Q, R, y, bad

    @pytest.mark.slow
    def test_filter_raises_under_jit(self):
        A, H, Q, R, y, bad = self._unconverged()
        run = jax.jit(lambda d: infinite_horizon_filter(A, H, Q, R, y, dare_result=d))
        with pytest.raises(Exception, match="dare did not converge"):
            jax.block_until_ready(run(bad).log_likelihood)

    def test_smoother_raises_under_jit(self):
        A, H, Q, R, y, bad = self._unconverged()
        state = infinite_horizon_filter(A, H, Q, R, y)
        run = jax.jit(lambda d: infinite_horizon_smoother(state, A, Q, dare_result=d))
        with pytest.raises(Exception, match="dare did not converge"):
            jax.block_until_ready(run(bad))

    def test_internal_dare_raises_when_max_iter_too_small(self):
        A, H, Q, R, y, _ = self._unconverged()
        with pytest.raises(Exception, match="dare did not converge"):
            infinite_horizon_filter(A, H, Q, R, y, max_iter=2)


def _float_system(dtype):
    A = jnp.array([[0.9, 0.1], [0.0, 0.8]], dtype)
    H = jnp.array([[1.0, 0.0]], dtype)
    Q = 0.1 * jnp.eye(2, dtype=dtype)
    R = 0.2 * jnp.eye(1, dtype=dtype)
    # Drawn in float64 and cast, so both dtypes see the same data.
    y = jax.random.normal(jax.random.key(0), (5, 1), dtype=jnp.float64).astype(dtype)
    return A, H, Q, R, y


@pytest.mark.parametrize(
    "dtype",
    [
        jnp.float32,
        FLOAT64,
    ],
)
def test_filter_keeps_the_model_dtype_without_init_mean(dtype):
    """gh-386: the default init_mean used to be default-float, which crashed
    a float32 model under x64."""
    state = infinite_horizon_filter(*_float_system(dtype))
    assert state.filtered_means.dtype == dtype
    assert state.predicted_means.dtype == dtype
    assert state.filtered_covs.dtype == dtype
    assert state.log_likelihood.dtype == dtype


def test_float32_log_likelihood_matches_float64():
    ll32 = infinite_horizon_filter(*_float_system(jnp.float32)).log_likelihood
    ll64 = infinite_horizon_filter(*_float_system(jnp.float64)).log_likelihood
    # The float32 data is the float64 data rounded, so the two agree to
    # float32 round-off over a 5-step scan.
    assert jnp.allclose(ll32, ll64, rtol=1e-5)


@pytest.mark.slow
@pytest.mark.x64_only(reason="central finite differences need float64")
def test_log_likelihood_gradient_through_dare():
    """jax.grad of the LL flows through dare's implicit adjoint (gh-97)."""
    A0 = jnp.array([[0.9, 0.2], [0.0, 0.7]])
    H = jnp.array([[1.0, 0.5]])
    obs = jax.random.normal(jax.random.key(0), (20, 1))

    def loglik(theta):
        Q = jnp.diag(jnp.exp(theta[:2]))
        R = jnp.exp(theta[2]) * jnp.eye(1)
        return infinite_horizon_filter(A0, H, Q, R, obs).log_likelihood

    theta = jnp.array([-1.0, -2.0, -0.5])
    g = jax.jit(jax.grad(loglik))(theta)
    loglik = jax.jit(loglik)
    # Central differences of the same float64 function; h = 1e-6.
    h = 1e-6
    fd = jnp.array(
        [
            (loglik(theta.at[i].add(h)) - loglik(theta.at[i].add(-h))) / (2 * h)
            for i in range(3)
        ]
    )
    assert jnp.allclose(g, fd, rtol=1e-6)
