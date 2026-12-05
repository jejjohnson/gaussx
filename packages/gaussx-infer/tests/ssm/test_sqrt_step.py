"""Tests for the one-step square-root Kalman predict and update (gaussx#912)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_infer._ssm._kalman import _kalman_predict, _kalman_update
from gaussx_linalg._testing import random_pd_matrix


def _random_factor(key, size):
    # A well-conditioned covariance W Wᵀ + n I and its Cholesky factor
    return jnp.linalg.cholesky(random_pd_matrix(key, size, jitter=size))


def _problem(key, state_size=4, obs_size=2):
    keys = jr.split(key, 6)
    return {
        "mean": jr.normal(keys[0], (state_size,)),
        "chol": _random_factor(keys[1], state_size),
        "transition": 0.5 * jr.normal(keys[2], (state_size, state_size)),
        "chol_process_noise": _random_factor(keys[3], state_size),
        "obs_model": jr.normal(keys[4], (obs_size, state_size)),
        "chol_obs_noise": _random_factor(keys[5], obs_size),
        "y": jr.normal(jr.fold_in(key, 7), (obs_size,)),
    }


def _covariance_update(mean, covariance, H, noise_cov, y):
    # The covariance-form oracle, `kalman_filter`'s own update step
    return _kalman_update(
        mean,
        covariance,
        H,
        noise_cov,
        y - H @ mean,
        0.0,
        obs_size=H.shape[0],
        solver=None,
        woodbury_innovation=False,
    )


class TestMatchesCovarianceForm:
    @pytest.mark.x64_only(reason="matches the covariance form to 1e-10")
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_predict(self, seed):
        p = _problem(jr.key(seed))
        mean, chol = gaussx_infer.sqrt_kalman_predict(
            p["mean"], p["chol"], p["transition"], p["chol_process_noise"]
        )
        ref_mean, ref_cov = _kalman_predict(
            p["mean"],
            p["chol"] @ p["chol"].T,
            p["transition"],
            p["chol_process_noise"] @ p["chol_process_noise"].T,
            transition_op=None,
        )
        assert jnp.allclose(mean, ref_mean, atol=1e-10)
        assert jnp.allclose(chol @ chol.T, ref_cov, atol=1e-10)
        assert jnp.allclose(chol, jnp.tril(chol))
        assert bool(jnp.all(jnp.diagonal(chol) >= 0))

    @pytest.mark.x64_only(reason="matches the covariance form to 1e-10")
    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("exact", [False, True])
    def test_update(self, seed, exact):
        p = _problem(jr.key(seed))
        chol_noise = None if exact else p["chol_obs_noise"]
        noise_cov = jnp.zeros((2, 2)) if exact else chol_noise @ chol_noise.T
        mean, chol, innovation, chol_innovation = gaussx_infer.sqrt_kalman_update(
            p["mean"], p["chol"], p["obs_model"], chol_noise, p["y"]
        )
        covariance = p["chol"] @ p["chol"].T
        ref_mean, ref_cov, ref_loglik = _covariance_update(
            p["mean"], covariance, p["obs_model"], noise_cov, p["y"]
        )
        assert jnp.allclose(mean, ref_mean, atol=1e-10)
        assert jnp.allclose(chol @ chol.T, ref_cov, atol=1e-10)
        H = p["obs_model"]
        assert jnp.allclose(innovation, p["y"] - H @ p["mean"])
        assert jnp.allclose(
            chol_innovation @ chol_innovation.T,
            H @ covariance @ H.T + noise_cov,
            atol=1e-10,
        )
        # The innovation and its factor give the step's log-likelihood term.
        loglik = gaussx_infer.gaussian_log_prob(
            jnp.zeros(2),
            lx.MatrixLinearOperator(
                chol_innovation @ chol_innovation.T, lx.positive_semidefinite_tag
            ),
            innovation,
        )
        assert jnp.allclose(loglik, ref_loglik, atol=1e-10)
        for factor in (chol, chol_innovation):
            assert jnp.allclose(factor, jnp.tril(factor))
            assert bool(jnp.all(jnp.diagonal(factor) >= 0))
        if exact:
            # Exact conditioning puts the posterior mean on the observation.
            assert jnp.allclose(H @ mean, p["y"], atol=1e-10)


@pytest.mark.x64_only(reason="Bierman's example needs δ² below float64's epsilon")
def test_factor_form_survives_bierman_example():
    """Bierman's (1977) example of the covariance form losing the posterior.

    Prior Σ = I₃, observations [1, 1, 1] x and [1, 1, 1 + δ] x, one at a
    time, each with noise variance δ². With δ = 1e-9, δ² lies below float64's
    machine epsilon relative to the prior, so the covariance form's
    Σ − K Σ_y Kᵀ cancels catastrophically: its middle posterior eigenvalue
    comes out near 1 instead of the exact limit 3/4 as δ → 0. The factor form
    never subtracts covariances, and returns 3/4.
    """
    delta = 1e-9
    H = jnp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0 + delta]])
    noise_variance = delta**2
    cov_mean, covariance = jnp.zeros(3), jnp.eye(3)
    mean, chol = jnp.zeros(3), jnp.eye(3)
    for row in range(2):
        obs = H[row : row + 1]
        cov_mean, covariance, _ = _covariance_update(
            cov_mean, covariance, obs, jnp.array([[noise_variance]]), jnp.zeros(1)
        )
        mean, chol, _, _ = gaussx_infer.sqrt_kalman_update(
            mean, chol, obs, jnp.array([[delta]]), jnp.zeros(1)
        )
    middle_covariance_form = jnp.linalg.eigvalsh(covariance)[1]
    middle_factor_form = jnp.linalg.eigvalsh(chol @ chol.T)[1]
    assert abs(float(middle_factor_form) - 0.75) < 1e-6
    assert abs(float(middle_covariance_form) - 0.75) > 0.05


class TestTransforms:
    def test_jit_matches_eager(self):
        p = _problem(jr.key(3))
        args = (p["mean"], p["chol"], p["obs_model"], p["chol_obs_noise"], p["y"])
        eager = gaussx_infer.sqrt_kalman_update(*args)
        jitted = jax.jit(gaussx_infer.sqrt_kalman_update)(*args)
        for left, right in zip(eager, jitted, strict=True):
            assert jnp.allclose(left, right, atol=1e-5)

    def test_vmap_matches_loop(self):
        p = _problem(jr.key(4))
        ys = jr.normal(jr.key(5), (3, 2))

        def update(y):
            return gaussx_infer.sqrt_kalman_update(
                p["mean"], p["chol"], p["obs_model"], p["chol_obs_noise"], y
            )

        batched = jax.vmap(update)(ys)
        for i in range(3):
            single = update(ys[i])
            for left, right in zip(batched, single, strict=True):
                assert jnp.allclose(left[i], right, atol=1e-5)

    @pytest.mark.x64_only(reason="gradients compared to 1e-8")
    @pytest.mark.parametrize("exact", [False, True])
    def test_grad_matches_covariance_form(self, exact):
        """Two predict-update steps, differentiated through a scale on F.

        The first update conditions exactly when ``exact``, so its posterior
        factor is singular; the loss reads the factors only through L Lᵀ and
        the innovation's log-density, which is what the factor's derivative
        promises.
        """
        p = _problem(jr.key(6))
        H, y = p["obs_model"], p["y"]
        chol_noise = None if exact else p["chol_obs_noise"]
        noise_cov = jnp.zeros((2, 2)) if exact else chol_noise @ chol_noise.T
        L_eta = p["chol_process_noise"]
        L_eps = p["chol_obs_noise"]

        def factor_loss(theta):
            transition = theta * p["transition"]
            m, L = gaussx_infer.sqrt_kalman_predict(
                p["mean"], p["chol"], transition, L_eta
            )
            m, L, _, _ = gaussx_infer.sqrt_kalman_update(m, L, H, chol_noise, y)
            m, L = gaussx_infer.sqrt_kalman_predict(m, L, transition, L_eta)
            m, L, r, L_y = gaussx_infer.sqrt_kalman_update(m, L, H, L_eps, y)
            whitened = jax.scipy.linalg.solve_triangular(L_y, r, lower=True)
            logdet = gaussx_linalg.cholesky_logdet(L_y)
            return jnp.sum(m) + jnp.sum(L @ L.T) + whitened @ whitened + logdet

        def covariance_loss(theta):
            transition = theta * p["transition"]
            Q = L_eta @ L_eta.T
            m, P = _kalman_predict(
                p["mean"], p["chol"] @ p["chol"].T, transition, Q, transition_op=None
            )
            m, P, _ = _covariance_update(m, P, H, noise_cov, y)
            m, P = _kalman_predict(m, P, transition, Q, transition_op=None)
            S = H @ P @ H.T + L_eps @ L_eps.T
            r = y - H @ m
            m, P, _ = _covariance_update(m, P, H, L_eps @ L_eps.T, y)
            return (
                jnp.sum(m)
                + jnp.sum(P)
                + r @ jnp.linalg.solve(S, r)
                + jnp.linalg.slogdet(S)[1]
            )

        theta = jnp.asarray(1.1)
        assert jnp.allclose(factor_loss(theta), covariance_loss(theta), rtol=1e-10)
        grad = jax.grad(factor_loss)(theta)
        assert bool(jnp.isfinite(grad))
        assert jnp.allclose(grad, jax.grad(covariance_loss)(theta), rtol=1e-8)


def test_redundant_observation_raises():
    # Two identical rows observed exactly: the second adds nothing, the
    # innovation factor is singular and the gain undefined.
    H = jnp.array([[1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(eqx.EquinoxRuntimeError, match="redundant"):
        gaussx_infer.sqrt_kalman_update(jnp.zeros(2), jnp.eye(2), H, None, jnp.zeros(2))


def test_channels_of_different_scales_are_not_redundant():
    """The redundancy test is relative to each channel's size.

    Two independent channels, one 10⁸ times smaller than the other, in
    float32: a test against the largest pivot would call the small one
    redundant, but the gain is exactly ½ I.
    """
    f32 = jnp.float32
    factor = jnp.diag(jnp.array([1.0, 1e-8], dtype=f32))
    eye = jnp.eye(2, dtype=f32)
    _, chol, _, _ = gaussx_infer.sqrt_kalman_update(
        jnp.zeros(2, dtype=f32), factor, eye, factor, jnp.zeros(2, dtype=f32)
    )
    assert jnp.allclose(chol @ chol.T, 0.5 * factor @ factor, rtol=1e-5, atol=0.0)


def test_large_units_do_not_overflow_the_redundancy_test():
    # float32 squares of 1e20 overflow; the innovation itself is representable
    f32 = jnp.float32
    big = jnp.array([[1e20]], dtype=f32)
    _, chol, _, _ = gaussx_infer.sqrt_kalman_update(
        jnp.zeros(1, dtype=f32),
        jnp.ones((1, 1), dtype=f32),
        big,
        big,
        jnp.zeros(1, dtype=f32),
    )
    assert jnp.allclose(chol @ chol.T, 0.5, rtol=1e-5)


def test_a_large_residual_does_not_overflow_the_mean():
    # L_y⁻¹ r = 1e30 / 1.4e-10 overflows float32; K r = ½ · 1e30 does not
    f32 = jnp.float32
    tiny = jnp.array([[1e-10]], dtype=f32)
    mean, _, _, _ = gaussx_infer.sqrt_kalman_update(
        jnp.zeros(1, dtype=f32),
        tiny,
        jnp.ones((1, 1), dtype=f32),
        tiny,
        jnp.array([1e30], dtype=f32),
    )
    assert jnp.allclose(mean, 5e29, rtol=1e-5)


def test_large_factors_do_not_overflow_the_gain():
    # Σ_xy = L (H L)ᵀ = 1e39 overflows float32; the gain and posterior do not
    f32 = jnp.float32
    mean, _, _, _ = gaussx_infer.sqrt_kalman_update(
        jnp.zeros(1, dtype=f32),
        jnp.array([[1e19]], dtype=f32),
        jnp.array([[10.0]], dtype=f32),
        jnp.array([[1e20]], dtype=f32),
        jnp.array([1e20], dtype=f32),
    )
    # K = Σ Hᵀ / S = 1e39 / 2e40 = 0.05, so μ = K y = 5e18
    assert jnp.allclose(mean, 5e18, rtol=1e-5)


@pytest.mark.x64_only(reason="gradient compared to 1e-10")
def test_degenerate_noise_keeps_a_finite_gradient():
    """A zero noise factor passed explicitly gives a singular posterior.

    With L = diag(1, t), H = [1 0] and L_ε = 0 the posterior covariance is
    diag(0, t²): its derivative in t is finite, and JAX's QR rule on the
    singular Joseph stack would return NaN.
    """

    def loss(t):
        chol = jnp.diag(jnp.stack([jnp.ones_like(t), t]))
        _, updated, _, _ = gaussx_infer.sqrt_kalman_update(
            jnp.zeros(2),
            chol,
            jnp.array([[1.0, 0.0]]),
            jnp.zeros((1, 1)),
            jnp.zeros(1),
        )
        return jnp.sum(updated @ updated.T)

    grad = jax.grad(loss)(jnp.asarray(0.7))
    assert jnp.allclose(grad, 2.0 * 0.7, rtol=1e-10)


def test_float32_stays_float32():
    f32 = jnp.float32
    p = jax.tree.map(lambda x: x.astype(f32), _problem(jr.key(8)))
    mean, chol = gaussx_infer.sqrt_kalman_predict(
        p["mean"], p["chol"], p["transition"], p["chol_process_noise"]
    )
    outputs = gaussx_infer.sqrt_kalman_update(
        mean, chol, p["obs_model"], p["chol_obs_noise"], p["y"]
    )
    for out in (mean, chol, *outputs):
        assert out.dtype == f32
        assert bool(jnp.all(jnp.isfinite(out)))
