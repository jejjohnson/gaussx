"""Tests for the inducing-point plus Vecchia approximation: its three exact limits."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gaussx_linalg


def tolerance(tight, loose=5e-3):
    return tight if jax.config.jax_enable_x64 else loose


def matern32(length_scale):
    def kernel(left, right):
        gaps = einx.subtract("a d, b d -> a b d", left, right)
        r = jnp.sqrt(3.0 * einx.sum("a b [d]", gaps**2) + 1e-30) / length_scale
        return (1.0 + r) * jnp.exp(-r)

    return kernel


def two_scales(left, right):
    return matern32(0.8)(left, right) + 0.2 * matern32(0.1)(left, right)


N, NUGGET = 40, 0.05
X = jr.uniform(jr.key(0), (N, 2))
Z = jr.uniform(jr.key(1), (6, 2))
NONE = jnp.zeros((0, 2))
SIGMA = two_scales(X, X) + NUGGET * jnp.eye(N)


def nystrom(Z):
    cross = two_scales(X, Z)
    return cross @ jnp.linalg.solve(two_scales(Z, Z), cross.T)


def choose(Z, k, nugget=NUGGET):
    return gaussx_linalg.vif_neighbors(two_scales, X, Z, num_neighbors=k, nugget=nugget)


def dense(Z, k):
    """Σ̃ from its definition: U Uᵀ plus the Vecchia covariance of the remainder."""
    low_rank = np.asarray(nystrom(Z)) if Z.shape[0] else np.zeros((N, N))
    R = np.asarray(SIGMA) - low_rank
    whitener = np.eye(N)
    for i, row in enumerate(np.asarray(choose(Z, k))):
        c = row[row >= 0]
        weights = np.linalg.solve(R[np.ix_(c, c)], R[c, i])
        whitener[i, c] = -weights
        whitener[i] /= np.sqrt(R[i, i] - weights @ R[c, i])
    return low_rank + np.linalg.inv(whitener.T @ whitener)


CASES = {
    "both": (Z, 5),
    "FITC": (Z, 0),
    "Vecchia": (NONE, 5),
    "exact": (Z, N - 1),
    "independent": (NONE, 0),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_solve_logdet_and_operators_match_the_definition(case):
    places, k = CASES[case]
    S = dense(places, k)
    c = choose(places, k)
    factors = gaussx_linalg.vif_factors(two_scales, X, places, c, nugget=NUGGET)
    b = jr.normal(jr.key(2), (N,))
    tol = tolerance(1e-6)
    assert jnp.allclose(factors.solve(b), np.linalg.solve(S, b), rtol=tol, atol=tol)
    assert jnp.allclose(factors.logdet(), np.linalg.slogdet(S)[1], rtol=tol)
    P = gaussx_linalg.vif_precision(two_scales, X, places, c, nugget=NUGGET)
    assert jnp.allclose(P.as_matrix(), np.linalg.inv(S), rtol=tol, atol=10 * tol)
    C = gaussx_linalg.vif_covariance(two_scales, X, places, c, nugget=NUGGET)
    assert jnp.allclose(C.as_matrix(), S, rtol=tol, atol=tol)
    assert jnp.allclose(gaussx_linalg.solve(C, b), factors.solve(b), atol=10 * tol)


@pytest.mark.slow
def test_limits():
    tol = tolerance(1e-6)
    # no neighbours: FITC, Q + diag(K − Q) + τ² I
    low_rank = nystrom(Z)
    fitc = low_rank + jnp.diag(jnp.diag(SIGMA - low_rank))
    C = gaussx_linalg.vif_covariance(two_scales, X, Z, choose(Z, 0), nugget=NUGGET)
    assert jnp.allclose(C.as_matrix(), fitc, atol=tol)
    # no inducing inputs: Vecchia
    c = gaussx_linalg.vecchia_neighbors(two_scales, X, num_neighbors=5, nugget=NUGGET)
    np.testing.assert_array_equal(choose(NONE, 5), c)
    P = gaussx_linalg.vif_precision(two_scales, X, NONE, c, nugget=NUGGET)
    Q = gaussx_linalg.vecchia_precision(two_scales, X, c, nugget=NUGGET)
    assert jnp.allclose(P.as_matrix(), Q.as_matrix(), atol=10 * tol)
    # all neighbours: the kernel itself, for any Z
    c = choose(Z, N - 1)
    C = gaussx_linalg.vif_covariance(two_scales, X, Z, c, nugget=NUGGET)
    assert jnp.allclose(C.as_matrix(), SIGMA, atol=tol)


def test_neighbors_follow_the_remainder():
    nugget = 0.1 * jr.uniform(jr.key(3), (N,))
    R = np.asarray(two_scales(X, X) - nystrom(Z) + jnp.diag(nugget))
    found = np.asarray(choose(Z, 4, nugget))
    for i in range(4, N):
        related = np.abs(R[i, :i]) / np.sqrt(np.diag(R)[:i])
        np.testing.assert_array_equal(found[i], np.argsort(-related)[:4])


def test_solve_and_coefficients():
    factors = gaussx_linalg.vif_factors(two_scales, X, Z, choose(Z, 5), nugget=NUGGET)
    b = jr.normal(jr.key(2), (N,))
    exact = np.linalg.solve(dense(Z, 5), b)
    assert jnp.allclose(factors.solve(b), exact, atol=tolerance(1e-6))
    # E[a | y] = Uᵀ Σ̃⁻¹ y
    expected = factors.features.T @ factors.solve(b)
    assert jnp.allclose(factors.coefficients(b), expected, atol=tolerance(1e-8))


@pytest.mark.slow
@pytest.mark.x64_only(reason="central differences")
def test_log_density_gradient_through_jit_and_vmap():
    y = jnp.sin(5 * X[:, 0])
    c = choose(Z, 5)

    def score(settings):
        factors = gaussx_linalg.vif_factors(
            matern32(settings[0]), X, Z, c, nugget=settings[1], chunk_size=16
        )
        return -0.5 * (y @ factors.solve(y) + factors.logdet())

    at = jnp.array([[0.3, 0.1], [0.6, 0.2]])
    slopes = jax.jit(jax.vmap(jax.grad(score)))(at)
    for i in range(2):
        for j in range(2):
            step = jnp.zeros(2).at[j].set(1e-5)
            difference = (score(at[i] + step) - score(at[i] - step)) / 2e-5
            assert jnp.allclose(slopes[i, j], difference, rtol=1e-5)


@pytest.mark.slow
def test_dtype_is_preserved():
    x, z = X.astype(jnp.float32), Z.astype(jnp.float32)
    c = gaussx_linalg.vif_neighbors(two_scales, x, z, num_neighbors=3, nugget=0.1)
    factors = gaussx_linalg.vif_factors(two_scales, x, z, c, nugget=0.1)
    assert factors.logdet().dtype == factors.solve(x[:, 0]).dtype == jnp.float32


@pytest.mark.slow
def test_both_beat_each_alone_across_scales():
    # the claim of Gyger et al. (2026, §7.1) in miniature
    x = jr.uniform(jr.key(4), (1000, 2))
    S = two_scales(x, x)
    grid = (jnp.arange(8) + 0.5) / 8
    z = einx.id("a b d -> (a b) d", jnp.stack(jnp.meshgrid(grid, grid), 2))

    def error(places, k):
        c = gaussx_linalg.vif_neighbors(two_scales, x, places, num_neighbors=k)
        C = gaussx_linalg.vif_covariance(two_scales, x, places, c)
        return jnp.linalg.norm(C.as_matrix() - S) / jnp.linalg.norm(S)

    both = error(z, 15)
    assert both < error(z, 0)
    assert both < error(jnp.zeros((0, 2)), 15)


@pytest.mark.slow
def test_a_smooth_kernel_without_noise_stays_finite():
    # Z explains nearly everything, so the remainder is as small as the rounding of k
    def rbf(left, right):
        gaps = einx.subtract("a 1, b 1 -> a b", left, right)
        return jnp.exp(-0.5 * (gaps / 0.3) ** 2)

    points = jr.uniform(jr.key(3), (150, 1))
    places = jnp.linspace(0.0, 1.0, 10)[:, None]
    near = gaussx_linalg.vif_neighbors(rbf, points, places, num_neighbors=8)
    factors = gaussx_linalg.vif_factors(rbf, points, places, near)
    for part in jax.tree.leaves(factors):
        assert jnp.all(jnp.isfinite(part))
    floor = 100.0 * jnp.finfo(points.dtype).eps
    _, exact = jnp.linalg.slogdet(rbf(points, points) + floor * jnp.eye(150))
    # both log-determinants are sums of 150 logs near log(floor)
    assert jnp.allclose(factors.logdet(), exact, rtol=0.01)
