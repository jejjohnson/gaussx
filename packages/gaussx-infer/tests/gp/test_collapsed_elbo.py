"""Tests for the collapsed ELBO (Titsias bound)."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from gaussx_infer import (
    collapsed_elbo,
    collapsed_elbo_from_statistics,
    collapsed_upper_bound,
)
from gaussx_linalg._testing import key_sequence, psd_operator, random_kronecker_pd


def _exact_mll(K, y, noise_var):
    """Compute exact log marginal likelihood: log N(y | 0, K + sigma^2 I)."""
    N = y.shape[0]
    Ky = K + noise_var * jnp.eye(N)
    L = jnp.linalg.cholesky(Ky)
    alpha = jnp.linalg.solve(Ky, y)
    log_2pi = jnp.log(2.0 * jnp.pi)
    return -0.5 * (y @ alpha + 2.0 * jnp.sum(jnp.log(jnp.diag(L))) + N * log_2pi)


class TestCollapsedELBO:
    @pytest.mark.slow
    def test_m_equals_n_recovers_mll(self):
        """When M=N (all points are inducing), ELBO equals exact MLL."""
        nextkey = key_sequence(0)
        N = 10
        X = jax.random.normal(nextkey(), (N, 2))
        # RBF kernel
        dists = jnp.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
        K = jnp.exp(-0.5 * dists)
        noise_var = 0.1
        y = jax.random.normal(nextkey(), (N,))

        K_diag = jnp.diag(K)
        K_xz = K  # M=N, all points are inducing
        K_zz = K

        elbo_val = collapsed_elbo(y, K_diag, K_xz, K_zz, noise_var)
        mll_val = _exact_mll(K, y, noise_var)

        assert jnp.allclose(elbo_val, mll_val, atol=1e-4)

    @pytest.mark.slow
    def test_elbo_leq_mll(self):
        """ELBO is a lower bound on the MLL."""
        nextkey = key_sequence(0)
        N, M = 30, 10
        X = jax.random.normal(nextkey(), (N, 2))
        Z = X[:M]  # subset of data as inducing points
        noise_var = 0.1

        dists_ff = jnp.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
        K_ff = jnp.exp(-0.5 * dists_ff)
        dists_xz = jnp.sum((X[:, None] - Z[None, :]) ** 2, axis=-1)
        K_xz = jnp.exp(-0.5 * dists_xz)
        dists_zz = jnp.sum((Z[:, None] - Z[None, :]) ** 2, axis=-1)
        K_zz = jnp.exp(-0.5 * dists_zz)

        y = jax.random.normal(nextkey(), (N,))
        K_diag = jnp.diag(K_ff)

        elbo_val = collapsed_elbo(y, K_diag, K_xz, K_zz, noise_var)
        mll_val = _exact_mll(K_ff, y, noise_var)

        assert elbo_val <= mll_val + 1e-5

    def test_jit_compatible(self):
        """Under jax.jit the ELBO equals the eager value."""
        nextkey = key_sequence(0)
        N, M = 15, 5
        noise_var = 0.1
        y = jax.random.normal(nextkey(), (N,))
        K_diag = jnp.ones(N)
        K_xz = jax.random.normal(nextkey(), (N, M)) * 0.3
        K_zz = jnp.eye(M)

        val = jax.jit(collapsed_elbo)(y, K_diag, K_xz, K_zz, noise_var)
        eager = collapsed_elbo(y, K_diag, K_xz, K_zz, noise_var)
        assert jnp.allclose(val, eager, rtol=1e-6)

    @pytest.mark.slow
    def test_increasing_m_tightens_bound(self):
        """More inducing points yields a tighter (higher) ELBO."""
        nextkey = key_sequence(0)
        N = 30
        X = jax.random.normal(nextkey(), (N, 2))
        noise_var = 0.1
        y = jax.random.normal(nextkey(), (N,))

        dists_ff = jnp.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
        K_ff = jnp.exp(-0.5 * dists_ff)
        K_diag = jnp.diag(K_ff)

        elbos = []
        for M in [5, 10, 20]:
            Z = X[:M]
            dists_xz = jnp.sum((X[:, None] - Z[None, :]) ** 2, axis=-1)
            K_xz = jnp.exp(-0.5 * dists_xz)
            dists_zz = jnp.sum((Z[:, None] - Z[None, :]) ** 2, axis=-1)
            K_zz = jnp.exp(-0.5 * dists_zz)
            elbos.append(collapsed_elbo(y, K_diag, K_xz, K_zz, noise_var))

        # ELBO should increase (or stay same) with more inducing points
        assert elbos[1] >= elbos[0] - 1e-4
        assert elbos[2] >= elbos[1] - 1e-4


# gh-353: K_xx_diag name, operator K_zz, deprecated solver=.


def _small_problem():
    x = jnp.linspace(0.0, 5.0, 12)
    z = jnp.linspace(0.5, 4.5, 4)

    def k(a, b):
        return jnp.exp(-0.5 * einx.subtract("i, j -> i j", a, b) ** 2)

    return jnp.sin(x), jnp.ones(12), k(x, z), k(z, z)


def test_operator_k_zz_matches_array():
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    ref = collapsed_elbo(y, K_xx_diag, K_xz, K_zz, 0.3)
    assert jnp.allclose(
        collapsed_elbo(y, K_xx_diag, K_xz, psd_operator(K_zz), 0.3), ref
    )


def test_kronecker_k_zz_is_factorised_per_factor():
    """Only B = I + V Vᵀ / σ² is factorised at (16, 16); K_zz per factor."""
    K_zz = random_kronecker_pd(jr.key(0), (4, 4), jitter=1.0)
    K_xz = 0.3 * jr.normal(jr.key(1), (20, 16))
    y = jr.normal(jr.key(2), (20,))
    K_xx_diag = 4.0 * jnp.ones(20)
    structured = collapsed_elbo(y, K_xx_diag, K_xz, K_zz, 0.3, jitter=0.0)
    dense = collapsed_elbo(y, K_xx_diag, K_xz, K_zz.as_matrix(), 0.3, jitter=0.0)
    assert jnp.allclose(structured, dense, rtol=1e-10)
    jaxpr = str(
        jax.make_jaxpr(lambda yy: collapsed_elbo(yy, K_xx_diag, K_xz, K_zz, 0.3))(y)
    )
    chol = [ln for ln in jaxpr.splitlines() if "= cholesky" in ln]
    assert sum("[16,16]" in ln for ln in chol) == 1


@pytest.mark.x64_only(reason="1e-10 against a float64 dense reference")
def test_matches_titsias_reference_m_less_than_n():
    """gh-392: log N(y | 0, Q + s2 I) - tr(K - Q) / (2 s2) at M=4 < N=12."""
    x = jnp.linspace(0.0, 5.0, 12)
    z = jnp.linspace(0.5, 4.5, 4)

    def k(a, b):
        return jnp.exp(-0.5 * einx.subtract("i, j -> i j", a, b) ** 2)

    s2, jitter = 0.3, 1e-6
    K_xx, K_xz = k(x, x), k(x, z)
    K_zz = k(z, z)
    y = jnp.sin(x)
    Q = K_xz @ jnp.linalg.solve(K_zz + jitter * jnp.eye(4), K_xz.T)
    direct = jax.scipy.stats.multivariate_normal.logpdf(
        y, jnp.zeros(12), Q + s2 * jnp.eye(12)
    ) - 0.5 / s2 * jnp.trace(K_xx - Q)
    got = collapsed_elbo(y, jnp.diag(K_xx), K_xz, K_zz, s2, jitter=jitter)
    # Observed 3.6e-15 (gh-392).
    assert jnp.allclose(got, direct, rtol=0, atol=1e-10)


# gh-1065: noise per observation, the upper bound, uncertain inputs.


def _rbf(a, b):
    return jnp.exp(-0.5 * einx.subtract("i, j -> i j", a, b) ** 2)


def _exact_evidence(K, y, noise_vector):
    return jax.scipy.stats.multivariate_normal.logpdf(
        y, jnp.zeros(y.shape[0]), K + jnp.diag(noise_vector)
    )


NOISES = [
    pytest.param(0.3, id="scalar"),
    pytest.param(jnp.linspace(0.05, 0.8, 12), id="per-observation"),
]


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("num_inducing", [2, 4, 7])
def test_bounds_bracket_the_evidence(noise, num_inducing):
    x = jnp.linspace(0.0, 5.0, 12)
    z = jnp.linspace(0.3, 4.7, num_inducing)
    y = jnp.sin(2.0 * x)
    args = (y, jnp.ones(12), _rbf(x, z), _rbf(z, z), noise)
    exact = _exact_evidence(_rbf(x, x), y, jnp.broadcast_to(noise, (12,)))
    assert collapsed_elbo(*args) < exact < collapsed_upper_bound(*args)


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("bound", [collapsed_elbo, collapsed_upper_bound])
def test_bounds_are_exact_at_the_training_inputs(bound, noise):
    x = jnp.linspace(0.0, 11.0, 12)
    y, K = jnp.sin(x), _rbf(x, x)
    exact = _exact_evidence(K, y, jnp.broadcast_to(noise, (12,)))
    # Spacing 1 keeps K well conditioned; float32 differs by about 1e-4.
    assert jnp.allclose(
        bound(y, jnp.ones(12), K, K, noise, jitter=0.0), exact, atol=1e-3
    )


@pytest.mark.parametrize("bound", [collapsed_elbo, collapsed_upper_bound])
def test_constant_noise_vector_equals_scalar(bound):
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    scalar = bound(y, K_xx_diag, K_xz, K_zz, 0.3)
    vector = bound(y, K_xx_diag, K_xz, K_zz, 0.3 * jnp.ones(12))
    assert jnp.allclose(vector, scalar, rtol=1e-6)


@pytest.mark.x64_only(reason="1e-10 against a float64 dense reference")
def test_upper_bound_matches_dense_formula_with_noise_vector():
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    noise = jnp.linspace(0.05, 0.8, 12)
    Q = K_xz @ jnp.linalg.solve(K_zz + 1e-6 * jnp.eye(4), K_xz.T)
    t = jnp.sum((K_xx_diag - jnp.diag(Q)) / noise)
    _, logdet = jnp.linalg.slogdet(Q + jnp.diag(noise))
    quadratic = y @ jnp.linalg.solve(Q + (1.0 + t) * jnp.diag(noise), y)
    direct = -0.5 * (logdet + quadratic + 12 * jnp.log(2.0 * jnp.pi))
    got = collapsed_upper_bound(y, K_xx_diag, K_xz, K_zz, noise)
    assert jnp.allclose(got, direct, rtol=0, atol=1e-10)


@pytest.mark.parametrize("bound", [collapsed_elbo, collapsed_upper_bound])
def test_noise_of_the_wrong_length_raises(bound):
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    with pytest.raises(ValueError, match="one variance per observation"):
        bound(y, K_xx_diag, K_xz, K_zz, jnp.ones(5))


def test_statistics_with_known_inputs_equal_the_sum_over_outputs():
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    Y = jnp.column_stack([y, y**2, 0.5 - y])
    psi2 = einx.dot("n i, n j -> i j", K_xz, K_xz)
    got = collapsed_elbo_from_statistics(Y, jnp.sum(K_xx_diag), K_xz, psi2, K_zz, 0.3)
    each = [collapsed_elbo(Y[:, p], K_xx_diag, K_xz, K_zz, 0.3) for p in range(3)]
    assert jnp.allclose(got, sum(each), rtol=1e-4)


def test_statistics_refuse_a_noise_vector():
    _, K_xx_diag, K_xz, K_zz = _small_problem()
    psi0, psi2 = jnp.sum(K_xx_diag), jnp.eye(4)
    with pytest.raises(ValueError, match="one noise variance"):
        collapsed_elbo_from_statistics(
            jnp.ones((12, 1)), psi0, K_xz, psi2, K_zz, jnp.ones(12)
        )


def test_bounds_have_finite_noise_gradients():
    y, K_xx_diag, K_xz, K_zz = _small_problem()
    noise = jnp.linspace(0.05, 0.8, 12)

    def gap(noise):
        args = (y, K_xx_diag, K_xz, K_zz, noise)
        return collapsed_upper_bound(*args) - collapsed_elbo(*args)

    assert jnp.all(jnp.isfinite(jax.grad(gap)(noise)))


@pytest.mark.x64_only(reason="promotion to float64 only shows with x64 on")
@pytest.mark.parametrize("bound", [collapsed_elbo, collapsed_upper_bound])
def test_a_python_float_noise_keeps_float32(bound):
    arrays = [a.astype(jnp.float32) for a in _small_problem()]
    assert bound(*arrays, 0.3).dtype == jnp.float32
