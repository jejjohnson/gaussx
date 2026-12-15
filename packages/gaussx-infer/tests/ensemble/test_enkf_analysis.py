"""Tests for `enkf_analysis`, the stochastic ensemble Kalman analysis step."""

from __future__ import annotations

import warnings

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_infer import (
    enkf_analysis,
    ensemble_kalman_gain,
    localized_kalman_gain,
)
from gaussx_infer._einx import einsum
from gaussx_linalg._operators import (
    BlockDiag,
    BlockTriDiag,
    Kronecker,
    KroneckerSum,
    LowerBlockTriDiag,
    SumOfKroneckers,
)
from gaussx_linalg._primitives._cholesky import DenseFallbackWarning
from gaussx_linalg._testing import (
    assert_sample_moments,
    empirical_moments,
    key_sequence,
    random_pd_matrix,
)


# ---------------------------------------------------------------------------
# Helpers: a small linear-Gaussian problem with an analytic posterior
# ---------------------------------------------------------------------------


def _linear_gaussian_problem(key, n_state=3, n_obs=2):
    """Prior N(mu, P), observation model (H, R), and the exact posterior."""
    k_mu, k_p, k_r, k_h, k_y = jr.split(key, 5)
    mu = jr.normal(k_mu, (n_state,))
    prior_cov = random_pd_matrix(k_p, n_state)
    obs_noise = random_pd_matrix(k_r, n_obs)
    obs_model = jr.normal(k_h, (n_obs, n_state))
    y = jr.normal(k_y, (n_obs,))

    innovation = obs_model @ prior_cov @ obs_model.T + obs_noise  # (M, M)
    gain = prior_cov @ obs_model.T @ jnp.linalg.inv(innovation)  # (N, M)
    post_mean = mu + gain @ (y - obs_model @ mu)
    post_cov = prior_cov - gain @ obs_model @ prior_cov
    return mu, prior_cov, obs_model, obs_noise, y, post_mean, post_cov, gain


def _draw_ensemble(key, mean, cov, n_ens):
    chol = jnp.linalg.cholesky(cov)
    return mean[None, :] + jr.normal(key, (n_ens, mean.shape[0])) @ chol.T


# ---------------------------------------------------------------------------
# Consistency: converges to the exact Kalman posterior as J -> infinity
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_converges_to_exact_kalman_posterior():
    # The property is not about which model, so the model is pinned; the
    # analysis is then bounded by its own sampling distribution
    # (`assert_sample_moments`, 7 sigma) rather than a relative threshold
    # against a random posterior mean (gh-401). The members share the sample
    # gain, so they are not exactly i.i.d. and the band is approximate; at
    # J = 200 000 the gain's sampling error is negligible against it.
    nextkey = key_sequence(0)
    mu, prior_cov, obs_model, obs_noise, y, post_mean, post_cov, _ = (
        _linear_gaussian_problem(nextkey())
    )
    k_ens, k_analysis = nextkey(), nextkey()
    n_ens = 200_000

    prior = _draw_ensemble(k_ens, mu, prior_cov, n_ens)  # (J, N)
    analysis = enkf_analysis(
        prior,
        einsum(prior, obs_model, "J N, M N -> J M"),
        y,
        lx.MatrixLinearOperator(obs_noise, lx.positive_semidefinite_tag),
        key=k_analysis,
    )

    assert_sample_moments(analysis, post_mean, post_cov)


# ---------------------------------------------------------------------------
# Spread: the perturbation is what makes the analysis covariance (I-KH)P
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_analysis_spread_is_not_underdispersive():
    """The stochastic update gives (I-KH)P; the deterministic one is smaller.

    Dropping the observation perturbation would pass a mean-only test but
    shrink the analysis covariance to (I-KH)P(I-KH)^T -- short by K R K^T.
    This test is what catches that.
    """
    # Pinned model, sampling-distribution bounds (gh-401); see
    # `test_converges_to_exact_kalman_posterior`.
    nextkey = key_sequence(1)
    mu, prior_cov, obs_model, obs_noise, y, post_mean, post_cov, gain = (
        _linear_gaussian_problem(nextkey())
    )
    k_ens, k_analysis = nextkey(), nextkey()
    n_ens = 200_000
    noise_op = lx.MatrixLinearOperator(obs_noise, lx.positive_semidefinite_tag)

    prior = _draw_ensemble(k_ens, mu, prior_cov, n_ens)  # (J, N)
    obs_prior = einsum(prior, obs_model, "J N, M N -> J M")  # (J, M)
    analysis = enkf_analysis(prior, obs_prior, y, noise_op, key=k_analysis)

    # The deterministic (unperturbed) update, using the exact gain so the
    # contrast is analytic rather than a second Monte-Carlo estimate. It is
    # an affine map of i.i.d. prior draws, so its members are exactly i.i.d.
    innovation = einx.subtract("M, J M -> J M", y, obs_prior)
    deterministic = prior + einsum(innovation, gain, "J M, N M -> J N")  # (J, N)

    # The stochastic analysis reproduces the true posterior covariance ...
    assert_sample_moments(analysis, post_mean, post_cov)

    # ... while the deterministic one collapses to the Joseph-squared form,
    # (I - KH) P (I - KH)^T, with the same mean (I - KH) mu + K y.
    spread = jnp.eye(mu.shape[0]) - einsum(gain, obs_model, "N M, M K -> N K")
    joseph = einsum(spread, prior_cov, spread, "N a, a b, K b -> N K")
    assert_sample_moments(deterministic, post_mean, joseph)

    # The shortfall is exactly K R K^T, so it is strictly under-dispersive.
    _, stochastic_cov = empirical_moments(analysis)
    _, deterministic_cov = empirical_moments(deterministic)
    assert jnp.trace(deterministic_cov) < jnp.trace(stochastic_cov)
    gain_noise = einsum(gain, obs_noise, gain, "N a, a b, K b -> N K")
    assert jnp.allclose(post_cov - joseph, gain_noise, atol=1e-10)


# ---------------------------------------------------------------------------
# Perturbation plumbing: determinism and the perturbed_obs / key equivalence
# ---------------------------------------------------------------------------


def _small_problem(getkey, n_ens=64, n_state=4, n_obs=3):
    k_prior, k_obs, k_y, k_r = jr.split(getkey(), 4)
    prior = jr.normal(k_prior, (n_ens, n_state))
    obs_prior = jr.normal(k_obs, (n_ens, n_obs))
    y = jr.normal(k_y, (n_obs,))
    noise = lx.MatrixLinearOperator(
        random_pd_matrix(k_r, n_obs), lx.positive_semidefinite_tag
    )
    return prior, obs_prior, y, noise


@pytest.mark.slow
def test_same_key_is_deterministic(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    key = getkey()
    a = enkf_analysis(prior, obs_prior, y, noise, key=key)
    b = enkf_analysis(prior, obs_prior, y, noise, key=key)
    assert jnp.array_equal(a, b)


def test_different_keys_differ(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    a = enkf_analysis(prior, obs_prior, y, noise, key=getkey())
    b = enkf_analysis(prior, obs_prior, y, noise, key=getkey())
    assert not jnp.allclose(a, b)


def test_perturbed_obs_reproduces_the_key_path(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    key = getkey()
    from_key = enkf_analysis(prior, obs_prior, y, noise, key=key)

    # Rebuild the same realisation by hand and pass it in explicitly, through
    # the same factor the implementation uses -- a PSD square root rather than
    # a Cholesky, so that a singular R still works (both satisfy L L^T = R, but
    # they are different factors and so give different draws for one key).
    from gaussx_infer._ensemble._enkf import _noise_factor

    n_ens, n_obs = obs_prior.shape
    factor = _noise_factor(noise).as_matrix()
    eps = jr.normal(key, (n_ens, n_obs), dtype=prior.dtype) @ factor.T
    from_explicit = enkf_analysis(
        prior, obs_prior, y, noise, perturbed_obs=y[None, :] + eps
    )
    assert jnp.allclose(from_key, from_explicit, atol=1e-12)


# ---------------------------------------------------------------------------
# Shapes, gain convention, localization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bessel", [True, False])
def test_matches_gain_applied_by_hand(getkey, bessel):
    """Pins the update formula and the Bessel convention against the gain."""
    prior, obs_prior, y, noise = _small_problem(getkey)
    perturbed = y[None, :] + 0.1 * jr.normal(getkey(), obs_prior.shape)

    analysis = enkf_analysis(
        prior, obs_prior, y, noise, perturbed_obs=perturbed, bessel=bessel
    )
    gain = ensemble_kalman_gain(prior, obs_prior, noise, bessel=bessel)
    expected = prior + (perturbed - obs_prior) @ gain.T
    assert jnp.allclose(analysis, expected, atol=1e-10)


@pytest.mark.parametrize("dense_innovation", [True, False])
def test_ensemble_kalman_gain_rejects_obs_noise_with_the_wrong_size(
    getkey, dense_innovation
):
    prior, obs_prior, _, _ = _small_problem(getkey, n_ens=16, n_state=5, n_obs=3)
    with pytest.raises(ValueError, match=r"obs_noise must be \(3, 3\)"):
        ensemble_kalman_gain(
            prior,
            obs_prior,
            lx.DiagonalLinearOperator(jnp.array([0.1])),
            dense_innovation=dense_innovation,
        )


def test_localized_kalman_gain_rejects_obs_noise_with_the_wrong_size(getkey):
    n_state, n_obs = 5, 3
    prior, obs_prior, _, _ = _small_problem(
        getkey, n_ens=16, n_state=n_state, n_obs=n_obs
    )
    with pytest.raises(ValueError, match=r"obs_noise must be \(3, 3\)"):
        localized_kalman_gain(
            prior,
            obs_prior,
            lx.DiagonalLinearOperator(jnp.array([0.1])),
            jnp.ones((n_state, n_obs)),
            jnp.ones((n_obs, n_obs)),
        )


@pytest.mark.parametrize(
    ("rho_xy", "rho_yy", "message"),
    [
        (jnp.ones((5, 1)), jnp.ones((3, 3)), r"rho_xy must have shape \(5, 3\)"),
        (jnp.ones((5, 3)), jnp.ones((1, 1)), r"rho_yy must have shape \(3, 3\)"),
    ],
)
def test_localized_kalman_gain_rejects_broadcastable_tapers(
    getkey, rho_xy, rho_yy, message
):
    prior, obs_prior, _, noise = _small_problem(getkey, n_ens=16, n_state=5, n_obs=3)
    with pytest.raises(ValueError, match=message):
        localized_kalman_gain(prior, obs_prior, noise, rho_xy, rho_yy)


def test_all_ones_localization_matches_no_localization(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    perturbed = y[None, :] + 0.1 * jr.normal(getkey(), obs_prior.shape)
    n_state, n_obs = prior.shape[1], obs_prior.shape[1]

    plain = enkf_analysis(prior, obs_prior, y, noise, perturbed_obs=perturbed)
    localized = enkf_analysis(
        prior,
        obs_prior,
        y,
        noise,
        perturbed_obs=perturbed,
        localization=jnp.ones((n_state, n_obs)),
        obs_localization=jnp.ones((n_obs, n_obs)),
    )
    assert jnp.allclose(plain, localized, atol=1e-8)


@pytest.mark.slow
def test_localization_suppresses_distant_updates(getkey):
    """A taper with a short radius must damp the far end of the state vector."""
    n_ens, n_state, n_obs = 128, 20, 1
    k_prior, k_y = jr.split(getkey(), 2)
    prior = jr.normal(k_prior, (n_ens, n_state))
    obs_prior = prior[:, :1]  # observe the first coordinate
    y = jr.normal(k_y, (n_obs,))
    noise = lx.DiagonalLinearOperator(0.1 * jnp.ones(n_obs))
    perturbed = jnp.broadcast_to(y[None, :], (n_ens, n_obs))

    coords = jnp.arange(n_state, dtype=prior.dtype)[:, None]
    # A compactly supported taper ρ = max(0, 1 − d / c)², zero beyond c = 3: (N, M).
    distances = jnp.abs(coords - coords[:1].T)
    rho_xy = jnp.maximum(0.0, 1.0 - distances / 3.0) ** 2

    plain = enkf_analysis(prior, obs_prior, y, noise, perturbed_obs=perturbed)
    localized = enkf_analysis(
        prior, obs_prior, y, noise, perturbed_obs=perturbed, localization=rho_xy
    )
    far_plain = jnp.abs(plain[:, -1] - prior[:, -1]).mean()
    far_local = jnp.abs(localized[:, -1] - prior[:, -1]).mean()
    assert far_local < 1e-12  # taper is exactly zero beyond the radius
    assert far_plain > far_local


# ---------------------------------------------------------------------------
# Errors and edge cases
# ---------------------------------------------------------------------------


def test_requires_exactly_one_perturbation_source(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    with pytest.raises(ValueError, match="exactly one of 'key'"):
        enkf_analysis(prior, obs_prior, y, noise)
    with pytest.raises(ValueError, match="exactly one of 'key'"):
        enkf_analysis(
            prior,
            obs_prior,
            y,
            noise,
            key=getkey(),
            perturbed_obs=jnp.zeros_like(obs_prior),
        )


def test_rejects_mismatched_ensemble_size(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    with pytest.raises(ValueError, match="same ensemble size"):
        enkf_analysis(prior, obs_prior[:-1], y, noise, key=getkey())


def test_rejects_mismatched_observation_shape(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    with pytest.raises(ValueError, match="observation must have shape"):
        enkf_analysis(prior, obs_prior, y[:-1], noise, key=getkey())


def test_rejects_mismatched_perturbed_obs_shape(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    with pytest.raises(ValueError, match="perturbed_obs must have shape"):
        enkf_analysis(
            prior, obs_prior, y, noise, perturbed_obs=jnp.zeros((obs_prior.shape[0], 1))
        )


@pytest.mark.slow
def test_two_members_run_one_raises(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey, n_ens=2)
    assert jnp.all(
        jnp.isfinite(enkf_analysis(prior, obs_prior, y, noise, key=getkey()))
    )

    single_prior, single_obs = prior[:1], obs_prior[:1]
    with pytest.raises(ValueError, match="Bessel correction requires"):
        enkf_analysis(single_prior, single_obs, y, noise, key=getkey())


def test_jit(getkey):
    prior, obs_prior, y, noise = _small_problem(getkey)
    key = getkey()
    jitted = eqx.filter_jit(enkf_analysis)
    out = jitted(prior, obs_prior, y, noise, key=key)
    assert out.shape == prior.shape
    assert jnp.allclose(out, enkf_analysis(prior, obs_prior, y, noise, key=key))


# ---------------------------------------------------------------------------
# The documented limitation: non-Gaussian bias that does not shrink with J
# ---------------------------------------------------------------------------


def _chipilski_problem():
    """The lognormal / logit-normal test case of Chipilski (2025).

    The latent state is ``zeta ~ N(mu, Sigma)``; the physical state is
    ``x = (exp(zeta_0), logistic(zeta_1))``. The first latent coordinate is
    observed with additive Gaussian noise of variance ``r``, i.e. the physical
    observation carries multiplicative lognormal noise.

    ``Sigma`` and ``r`` are recovered exactly from the latent posterior
    covariance the paper reports. ``mu`` and the observation are fixed by its
    reported posterior mean up to one free parameter, taken here as
    ``mu[0] = 0``. The resulting exact posterior mean in physical space
    reproduces the paper's ``[0.548062, 0.353937]`` to seven figures, which is
    what the assertions below anchor on.
    """
    prior_cov = jnp.array([[0.6, 0.25], [0.25, 0.4]])
    obs_var = 0.05
    mu = jnp.array([0.0, -23.0 / 60.0])
    y_latent = jnp.array([-0.6764811])

    gain = prior_cov[:, :1] / (prior_cov[0, 0] + obs_var)  # (2, 1)
    post_mean = mu + gain[:, 0] * (y_latent[0] - mu[0])
    post_cov = prior_cov - gain @ prior_cov[:1, :]

    # Exact posterior mean in physical space: closed form for the lognormal
    # coordinate, fine-grid quadrature for the logit-normal one.
    grid = jnp.linspace(-12.0, 12.0, 200_001)
    weights = jnp.exp(-0.5 * (grid - post_mean[1]) ** 2 / post_cov[1, 1])
    weights = weights / weights.sum()
    exact = jnp.array(
        [
            jnp.exp(post_mean[0] + post_cov[0, 0] / 2),
            (jax.nn.sigmoid(grid) * weights).sum(),
        ]
    )
    return mu, prior_cov, obs_var, y_latent, exact


def _to_physical(latent):
    return jnp.stack([jnp.exp(latent[:, 0]), jax.nn.sigmoid(latent[:, 1])], axis=1)


def test_chipilski_setup_reproduces_the_published_posterior():
    """Guards the test fixture itself against a silent drift in the constants."""
    *_, exact = _chipilski_problem()
    assert jnp.allclose(exact, jnp.array([0.548062, 0.353937]), atol=1e-6)


@pytest.mark.slow
def test_non_gaussian_bias_does_not_shrink_with_ensemble_size():
    """The physical-space update plateaus; the latent-space one converges.

    This is the limitation stated in the `enkf_analysis` docstring, and the
    property the downstream conjugate-transform filter exists to remove. A
    single-`J` mean test would not show it -- the point is the *plateau*.
    """
    mu, prior_cov, obs_var, y_latent, exact = _chipilski_problem()
    noise = lx.DiagonalLinearOperator(jnp.array([obs_var]))
    chol = jnp.linalg.cholesky(prior_cov)

    physical_errors, latent_errors = [], []
    for n_ens in (20_000, 200_000):
        k_prior, k_noise = jr.split(jr.key(0))
        latent = mu + jr.normal(k_prior, (n_ens, 2)) @ chol.T  # (J, 2)
        # One noise realisation, shared by both routes.
        perturbed_latent = y_latent[None, :] + jnp.sqrt(obs_var) * jr.normal(
            k_noise, (n_ens, 1)
        )  # (J, 1)

        # Latent coordinates: the prior is Gaussian there, so this is exact.
        latent_analysis = enkf_analysis(
            latent, latent[:, :1], y_latent, noise, perturbed_obs=perturbed_latent
        )
        latent_errors.append(
            jnp.linalg.norm(_to_physical(latent_analysis).mean(axis=0) - exact)
        )

        # Physical coordinates: the prior is lognormal / logit-normal there.
        physical = _to_physical(latent)  # (J, 2)
        perturbed_physical = jnp.exp(perturbed_latent)  # (J, 1)
        physical_noise = lx.DiagonalLinearOperator(
            jnp.array([jnp.var(perturbed_physical[:, 0])])
        )
        physical_analysis = enkf_analysis(
            physical,
            physical[:, :1],
            jnp.exp(y_latent),
            physical_noise,
            perturbed_obs=perturbed_physical,
        )
        physical_errors.append(jnp.linalg.norm(physical_analysis.mean(axis=0) - exact))

    # The latent-space error shrinks with J; the physical-space error does not.
    assert latent_errors[1] < latent_errors[0]
    assert latent_errors[1] < 0.001
    assert physical_errors[1] > 0.01
    assert physical_errors[1] > 0.5 * physical_errors[0]  # plateau, not decay
    assert physical_errors[1] > 10 * latent_errors[1]


# ---------------------------------------------------------------------------
# Operator handling: structure preserved, shape validated
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_diagonal_noise_is_not_materialised_in_the_low_rank_regime(getkey, monkeypatch):
    """With `J < M` the whole path must stay structure-preserving.

    That regime exists for `M` far too large to densify: a dense `(M, M)`
    Cholesky just to draw the perturbations would cost O(M^3) and OOM before
    the low-rank gain is ever formed. (The `J >= M` branch densifies the
    `(M, M)` innovation on purpose -- there `M` is small by construction.)
    """
    import lineax

    n_obs = 8
    prior, obs_prior, y, _ = _small_problem(
        getkey, n_ens=4, n_state=5, n_obs=n_obs
    )  # J = 4 < M = 8
    diagonal_noise = lx.DiagonalLinearOperator(0.1 + jnp.arange(n_obs) / 10.0)

    def _explode(self):
        raise AssertionError("obs_noise was materialised via as_matrix()")

    monkeypatch.setattr(lineax.DiagonalLinearOperator, "as_matrix", _explode)
    out = enkf_analysis(prior, obs_prior, y, diagonal_noise, key=getkey())
    assert out.shape == prior.shape
    assert jnp.all(jnp.isfinite(out))


@pytest.mark.slow
def test_structured_and_dense_noise_agree(getkey):
    """The structure-preserving factor must give the same draw as a dense one."""
    prior, obs_prior, y, _ = _small_problem(getkey, n_ens=32, n_state=5, n_obs=4)
    diag = jnp.array([0.1, 0.2, 0.3, 0.4])
    key = getkey()
    structured = enkf_analysis(
        prior, obs_prior, y, lx.DiagonalLinearOperator(diag), key=key
    )
    dense = enkf_analysis(
        prior,
        obs_prior,
        y,
        lx.MatrixLinearOperator(jnp.diag(diag), lx.positive_semidefinite_tag),
        key=key,
    )
    assert jnp.allclose(structured, dense, atol=1e-10)


def test_rejects_obs_noise_with_the_wrong_size(getkey):
    """A (1, 1) operator against M = 3 would broadcast into a plausible gain."""
    prior, obs_prior, y, _ = _small_problem(getkey, n_ens=16, n_state=5, n_obs=3)
    with pytest.raises(ValueError, match=r"obs_noise must be \(3, 3\)"):
        enkf_analysis(
            prior,
            obs_prior,
            y,
            lx.DiagonalLinearOperator(jnp.array([0.1])),
            perturbed_obs=jnp.zeros_like(obs_prior),
        )


def test_rejects_localization_tapers_with_the_wrong_shape(getkey):
    """Broadcast-compatible tapers give a plausible, wrong gain otherwise."""
    n_state, n_obs = 5, 3
    prior, obs_prior, y, noise = _small_problem(
        getkey, n_ens=16, n_state=n_state, n_obs=n_obs
    )
    perturbed = jnp.zeros_like(obs_prior)

    # (N, 1) would repeat one observation's taper across all M.
    with pytest.raises(ValueError, match=r"localization must have shape \(5, 3\)"):
        enkf_analysis(
            prior,
            obs_prior,
            y,
            noise,
            perturbed_obs=perturbed,
            localization=jnp.ones((n_state, 1)),
        )

    # (1, 1) would rescale every entry of the observation covariance.
    with pytest.raises(ValueError, match=r"obs_localization must have shape \(3, 3\)"):
        enkf_analysis(
            prior,
            obs_prior,
            y,
            noise,
            perturbed_obs=perturbed,
            localization=jnp.ones((n_state, n_obs)),
            obs_localization=jnp.ones((1, 1)),
        )


@pytest.mark.slow
def test_dense_innovation_override_agrees_with_the_shape_heuristic(getkey):
    """Forcing either route must not change the answer, only the cost."""
    prior, obs_prior, y, noise = _small_problem(getkey, n_ens=32, n_state=5, n_obs=4)
    perturbed = y[None, :] + 0.1 * jr.normal(getkey(), obs_prior.shape)
    kwargs = {"perturbed_obs": perturbed}

    heuristic = enkf_analysis(prior, obs_prior, y, noise, **kwargs)  # J >= M -> dense
    forced_dense = enkf_analysis(
        prior, obs_prior, y, noise, dense_innovation=True, **kwargs
    )
    forced_low_rank = enkf_analysis(
        prior, obs_prior, y, noise, dense_innovation=False, **kwargs
    )
    assert jnp.array_equal(heuristic, forced_dense)
    assert jnp.allclose(heuristic, forced_low_rank, atol=1e-8)


def test_dense_innovation_true_handles_singular_observation_noise(getkey):
    """The Woodbury route divides by zero on a singular R; the dense one does not.

    `C^HH + R` is invertible here even though `R` is not, so the answer exists
    -- it is only the low-rank route that cannot reach it.
    """
    n_state, n_obs = 4, 3
    k_prior, k_obs = jr.split(getkey())
    prior = jr.normal(k_prior, (2, n_state))  # J = 2 < M = 3
    obs_prior = jr.normal(k_obs, (2, n_obs))
    y = jnp.zeros(n_obs)
    singular = lx.DiagonalLinearOperator(jnp.array([1.0, 1.0, 0.0]))
    perturbed = jnp.zeros((2, n_obs))

    dense = enkf_analysis(
        prior,
        obs_prior,
        y,
        singular,
        perturbed_obs=perturbed,
        dense_innovation=True,
    )
    # The dense gain, from the innovation covariance C + R (J - 1 = 1 here).
    anomalies_x = prior - prior.mean(axis=0)
    anomalies_y = obs_prior - obs_prior.mean(axis=0)
    cross = anomalies_x.T @ anomalies_y
    innovation = anomalies_y.T @ anomalies_y + jnp.diag(jnp.array([1.0, 1.0, 0.0]))
    gain = cross @ jnp.linalg.inv(innovation)
    expected = prior + (perturbed - obs_prior) @ gain.T
    assert jnp.allclose(dense, expected, atol=1e-8)


def test_singular_dense_noise_perturbations_are_finite(getkey):
    """The documented singular-R escape hatch must survive the `key` path.

    Perturbations are drawn before `dense_innovation` is consulted, so a
    PD-only Cholesky of `diag(1, 1, 0)` would return a NaN factor and the
    analysis would be NaN no matter what the flag says.
    """
    n_state, n_obs = 4, 3
    k_prior, k_obs, k_draw = jr.split(getkey(), 3)
    prior = jr.normal(k_prior, (2, n_state))  # J = 2 < M = 3
    obs_prior = jr.normal(k_obs, (2, n_obs))
    singular = lx.MatrixLinearOperator(
        jnp.diag(jnp.array([1.0, 1.0, 0.0])), lx.positive_semidefinite_tag
    )
    out = enkf_analysis(
        prior,
        obs_prior,
        jnp.zeros(n_obs),
        singular,
        key=k_draw,
        dense_innovation=True,
    )
    assert jnp.all(jnp.isfinite(out))


def test_noise_factor_reproduces_the_covariance(getkey):
    """Whatever route the factor takes, ``L L^T`` must be ``R``.

    The singular cases are the point: a Cholesky-based factor returns ``NaN``
    for every one of them except the plain diagonal, whose elementwise
    ``sqrt`` happens to tolerate a zero.
    """
    from gaussx_infer._ensemble._enkf import _noise_factor

    singular_dense = lx.MatrixLinearOperator(
        jnp.diag(jnp.array([1.0, 0.0])), lx.positive_semidefinite_tag
    )
    for operator in (
        lx.MatrixLinearOperator(random_pd_matrix(getkey(), 4)),
        lx.DiagonalLinearOperator(jnp.array([0.1, 0.2, 0.3, 0.4])),
        lx.DiagonalLinearOperator(jnp.array([0.1, 0.0, 0.3, 0.4])),
        lx.MatrixLinearOperator(
            jnp.diag(jnp.array([1.0, 1.0, 0.0, 2.0])), lx.positive_semidefinite_tag
        ),
        # A singular *block* of an otherwise healthy structured operator: the
        # dense leaf is buried, so dispatching on the top-level type alone
        # would still route it into a PD-only factorisation.
        BlockDiag(lx.DiagonalLinearOperator(jnp.array([1.0, 2.0])), singular_dense),
        Kronecker(
            lx.MatrixLinearOperator(random_pd_matrix(getkey(), 2)), singular_dense
        ),
    ):
        factor = _noise_factor(operator).as_matrix()
        assert jnp.all(jnp.isfinite(factor))
        assert jnp.allclose(factor @ factor.T, operator.as_matrix(), atol=1e-6)


def test_singular_block_of_structured_noise_stays_finite(getkey):
    """The escape hatch must survive a singular block, not just a singular ``R``.

    `gaussx_linalg.cholesky` recurses into a `gaussx_linalg.BlockDiag` and hits
    `jnp.linalg.cholesky` on the dense block, so the analysis came back
    ``NaN`` even though the assembled innovation covariance is invertible.
    """
    n_state, n_obs = 5, 4
    k_prior, k_obs, k_draw = jr.split(getkey(), 3)
    obs_noise = BlockDiag(
        lx.DiagonalLinearOperator(jnp.array([1.0, 2.0])),
        lx.MatrixLinearOperator(
            jnp.diag(jnp.array([1.0, 0.0])), lx.positive_semidefinite_tag
        ),
    )
    out = enkf_analysis(
        jr.normal(k_prior, (3, n_state)),
        jr.normal(k_obs, (3, n_obs)),
        jnp.zeros(n_obs),
        obs_noise,
        key=k_draw,
        dense_innovation=True,
    )
    assert jnp.all(jnp.isfinite(out))


@pytest.mark.slow
def test_gradient_through_isotropic_noise_is_finite(getkey):
    """``R = sigma^2 I`` is the commonest EnKF covariance -- and all repeated
    eigenvalues, where a naive eigendecomposition derivative is ``NaN``.
    """
    n_obs = 3
    k_prior, k_obs, k_draw = jr.split(getkey(), 3)
    prior = jr.normal(k_prior, (6, 4))
    obs_prior = jr.normal(k_obs, (6, n_obs))

    def loss(variance):
        noise = lx.MatrixLinearOperator(variance * jnp.eye(n_obs))
        out = enkf_analysis(prior, obs_prior, jnp.ones(n_obs), noise, key=k_draw)
        return jnp.sum(out**2)

    grad = jax.grad(loss)(2.0)
    assert jnp.isfinite(grad)
    step = 1e-4
    expected = (loss(2.0 + step) - loss(2.0 - step)) / (2.0 * step)
    assert jnp.allclose(grad, expected, rtol=1e-4)


class TestNoiseFactorDispatch:
    """The factor must be exact, PSD-safe *and* structure-preserving.

    No single primitive is all three: `gaussx_linalg.cholesky` gives up PSD-safety at
    every dense leaf, and `gaussx_linalg.sqrt` gives up exactness for
    `SumOfKroneckers` and structure for `BlockTriDiag`. These pin the choice
    made per operator, since getting it wrong is silent in every case --
    approximate draws, a dense blow-up, or a trace-time crash.
    """

    def _block_tridiag(self, getkey, n_blocks=6, block=3):
        diagonal = jnp.stack(
            [
                random_pd_matrix(getkey(), block) + 2.0 * jnp.eye(block)
                for _ in range(n_blocks)
            ]
        )
        sub = jnp.stack(
            [0.05 * jr.normal(getkey(), (block, block)) for _ in range(n_blocks - 1)]
        )
        return BlockTriDiag(diagonal, sub)

    def test_block_tridiag_keeps_its_banded_factor(self, getkey):
        """Densifying costs ``O((N d)^3)`` against the banded ``O(N d^3)``.

        A block-tridiagonal ``R`` is chosen precisely when ``M`` is too large
        to materialise, so a dense fallback trades a NaN for an OOM.
        """
        from gaussx_infer._ensemble._enkf import _noise_factor

        operator = self._block_tridiag(getkey)
        factor = _noise_factor(operator)
        assert isinstance(factor, LowerBlockTriDiag)
        dense = factor.as_matrix()
        assert jnp.allclose(dense @ dense.T, operator.as_matrix(), atol=1e-6)

    def test_sum_of_kroneckers_factor_is_exact(self, getkey):
        """A truncated Lanczos square root would give the draws a covariance
        that is only approximately ``R``, biasing the analysis silently.
        """
        from gaussx_infer._ensemble._enkf import _noise_factor

        def kron(size):
            return Kronecker(
                lx.MatrixLinearOperator(
                    random_pd_matrix(getkey(), size), lx.positive_semidefinite_tag
                ),
                lx.MatrixLinearOperator(
                    random_pd_matrix(getkey(), size), lx.positive_semidefinite_tag
                ),
            )

        # Side 8 x 8 -> M = 64, past the default Lanczos order of 50, which is
        # where an approximate square root stops being incidentally exact.
        operator = SumOfKroneckers(kron(8), kron(8))
        with pytest.warns(DenseFallbackWarning):
            factor = _noise_factor(operator).as_matrix()
        reference = operator.as_matrix()
        error = jnp.abs(factor @ factor.T - reference).max()
        assert error < 1e-10 * jnp.abs(reference).max()

    @pytest.mark.slow
    def test_kronecker_sum_noise_survives_tracing(self, getkey):
        """`KroneckerSumSqrt` validates definiteness with a Python ``bool``.

        Under ``jit`` that value is a tracer, so building it while tracing
        raises before a single perturbation is drawn.
        """
        factors = [
            lx.MatrixLinearOperator(
                random_pd_matrix(getkey(), size), lx.positive_semidefinite_tag
            )
            for size in (3, 4)
        ]
        obs_noise = KroneckerSum(*factors)
        n_obs = obs_noise.in_size()
        prior = jr.normal(getkey(), (5, 7))
        obs_prior = jr.normal(getkey(), (5, n_obs))

        @eqx.filter_jit
        def analyse(noise, key):
            return enkf_analysis(
                prior,
                obs_prior,
                jnp.zeros(n_obs),
                noise,
                key=key,
                dense_innovation=True,
            )

        key = getkey()
        eager = enkf_analysis(
            prior,
            obs_prior,
            jnp.zeros(n_obs),
            obs_noise,
            key=key,
            dense_innovation=True,
        )
        assert jnp.allclose(analyse(obs_noise, key), eager, atol=1e-10)

    def test_block_tridiag_takes_the_dense_factor_when_the_gain_densifies(self, getkey):
        """Structure is only worth a NaN while it is still being preserved.

        Every gain route but Woodbury calls ``obs_noise.as_matrix()``, so once
        the caller has picked one of those the ``(M, M)`` allocation is
        happening regardless and the banded factor buys nothing.
        """
        from gaussx_infer._ensemble._enkf import _noise_factor

        operator = self._block_tridiag(getkey)
        assert isinstance(_noise_factor(operator), LowerBlockTriDiag)
        forced = _noise_factor(operator, allow_dense=True)
        assert isinstance(forced, lx.MatrixLinearOperator)
        dense = forced.as_matrix()
        assert jnp.allclose(dense @ dense.T, operator.as_matrix(), atol=1e-6)

    @pytest.mark.parametrize("route", ["dense_innovation", "localization"])
    def test_singular_block_tridiag_survives_the_densifying_routes(self, route, getkey):
        """A zero Schur complement makes the banded Cholesky return NaN.

        The innovation covariance is still invertible, so there is a perfectly
        good analysis on the other side of the factor.
        """
        block = 2
        obs_noise = BlockTriDiag(
            jnp.stack(
                [
                    2.0 * jnp.eye(block),
                    3.0 * jnp.eye(block),
                    jnp.diag(jnp.array([1.0, 0.0])),  # singular block
                ]
            ),
            jnp.zeros((2, block, block)),
        )
        n_obs = obs_noise.in_size()
        n_state = 5
        prior = jr.normal(getkey(), (3, n_state))
        obs_prior = jr.normal(getkey(), (3, n_obs))
        kwargs = (
            {"dense_innovation": True}
            if route == "dense_innovation"
            else {"localization": jnp.ones((n_state, n_obs))}
        )
        out = enkf_analysis(
            prior, obs_prior, jnp.zeros(n_obs), obs_noise, key=getkey(), **kwargs
        )
        assert jnp.all(jnp.isfinite(out))

    def test_sum_of_kroneckers_warning_is_silent_when_dense_is_already_paid(
        self, getkey
    ):
        """The warning tells the caller to draw perturbations themselves.

        That is only actionable while the gain path would have kept ``R``
        structured; otherwise it is advice that saves nothing.
        """
        from gaussx_infer._ensemble._enkf import _noise_factor

        def kron(size):
            return Kronecker(
                *(
                    lx.MatrixLinearOperator(
                        random_pd_matrix(getkey(), size), lx.positive_semidefinite_tag
                    )
                    for _ in range(2)
                )
            )

        operator = SumOfKroneckers(kron(3), kron(3))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DenseFallbackWarning)
            factor = _noise_factor(operator, allow_dense=True).as_matrix()
        assert jnp.allclose(factor @ factor.T, operator.as_matrix(), atol=1e-8)


@pytest.mark.parametrize("dense_innovation", [False, True])
def test_a_shaped_diagonal_noise_draws_stochastic_perturbations(
    getkey, dense_innovation
):
    """A (2, 3) diagonal R gives the factor that shape; observations stay flat."""
    dtype = jnp.result_type(float)
    prior = jr.normal(getkey(), (32, 4), dtype)
    obs_prior = jr.normal(getkey(), (32, 6), dtype)
    y = jr.normal(getkey(), (6,), dtype)
    variances = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype)
    key = getkey()
    analysis = enkf_analysis(
        prior,
        obs_prior,
        y,
        lx.DiagonalLinearOperator(variances),
        key=key,
        dense_innovation=dense_innovation,
    )
    assert analysis.shape == prior.shape
    assert jnp.all(jnp.isfinite(analysis))
    # The same variances, flattened to six, draw the same perturbations.
    flat = enkf_analysis(
        prior,
        obs_prior,
        y,
        lx.DiagonalLinearOperator(variances.reshape(6)),
        key=key,
        dense_innovation=dense_innovation,
    )
    assert jnp.allclose(analysis, flat, atol=1e-10)
