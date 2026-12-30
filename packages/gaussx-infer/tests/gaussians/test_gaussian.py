"""Tests for Gaussian sugar: log-prob, entropy, KL, quadratic form, jitter."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_infer import (
    gaussian_entropy,
    gaussian_log_prob,
    kl_standard_normal,
    sample_mvn,
)
from gaussx_linalg._testing import psd_operator, random_pd_matrix, tree_allclose


def test_gaussian_log_prob_known():
    """Log-prob of N(0, I) at x=0 should be -N/2 log(2pi)."""
    N = 3
    mu = jnp.zeros(N)
    Sigma = lx.DiagonalLinearOperator(jnp.ones(N))
    x = jnp.zeros(N)
    result = gaussian_log_prob(mu, Sigma, x)
    expected = -0.5 * N * jnp.log(2.0 * jnp.pi)
    assert tree_allclose(result, expected, rtol=1e-5)


def test_gaussian_entropy_isotropic():
    """Entropy of N(0, sigma^2 I)."""
    N = 3
    sigma2 = 2.0
    Sigma = lx.DiagonalLinearOperator(jnp.full(N, sigma2))
    result = gaussian_entropy(Sigma)
    expected = 0.5 * (N * (1.0 + jnp.log(2.0 * jnp.pi)) + N * jnp.log(sigma2))
    assert tree_allclose(result, expected, rtol=1e-5)


def test_kl_standard_normal_zero_for_identity():
    """KL(N(0, I) || N(0, I)) = 0."""
    N = 4
    m = jnp.zeros(N)
    S = lx.DiagonalLinearOperator(jnp.ones(N))
    assert tree_allclose(kl_standard_normal(m, S), jnp.array(0.0), atol=1e-6)


def test_kl_standard_normal_known():
    """KL to standard normal for isotropic case."""
    N = 3
    sigma2 = 2.0
    m = jnp.array([1.0, 2.0, 3.0])
    S = lx.DiagonalLinearOperator(jnp.full(N, sigma2))
    result = kl_standard_normal(m, S)
    expected = 0.5 * (N * sigma2 + m @ m - N - N * jnp.log(sigma2))
    assert tree_allclose(result, expected, rtol=1e-5)


# A fresh interpreter re-imports gaussx and recompiles without the persistent
# cache: ~10 s in CI.
@pytest.mark.slow
def test_log_prob_is_exact_when_x64_is_enabled_after_import():
    """gh-369: the log(2 pi) constant must not freeze the import-time dtype.

    conftest.py enables x64 before gaussx is imported, which hides the bug,
    so the import-then-enable order runs in a fresh interpreter.
    """
    script = textwrap.dedent(
        """
        import jax
        import gaussx_linalg
        import gaussx_infer
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp, lineax as lx, numpy as np
        from scipy.stats import multivariate_normal

        n = 2000
        x = jnp.linspace(-1.0, 1.0, n)
        cov = lx.DiagonalLinearOperator(jnp.ones(n))
        ref = multivariate_normal(np.zeros(n), np.eye(n)).logpdf(np.asarray(x))
        lp = gaussx_infer.gaussian_log_prob(jnp.zeros(n), cov, x)
        lp_prec = gaussx_infer.GaussianMRF(jnp.zeros(n), cov).log_prob(x)
        assert lp.dtype == jnp.float64, lp.dtype
        # The bug was an offset of 3.1e-8 per dimension (8.8e-6 here).
        assert abs(float(lp) - ref) < 1e-9, float(lp) - ref
        assert abs(float(lp_prec) - ref) < 1e-9, float(lp_prec) - ref
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_log_prob_keeps_float32_under_x64():
    """gh-369: the Python-float constant stays weakly typed."""
    x = jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float32)
    cov = lx.DiagonalLinearOperator(jnp.ones(5, jnp.float32))
    assert gaussian_log_prob(jnp.zeros(5, jnp.float32), cov, x).dtype == jnp.float32


_SINGULAR_COVARIANCES = {
    "rank_one": jnp.ones((3, 3)),
    "ill_conditioned": jnp.eye(3) + 1e17 * jnp.ones((3, 3)),
}


@pytest.mark.parametrize("name", list(_SINGULAR_COVARIANCES))
@pytest.mark.parametrize("jit", [False, True])
def test_log_prob_of_singular_covariance_is_non_finite(name, jit):
    """gh-302: non-finite like numpyro, not an EquinoxRuntimeError."""
    cov = lx.MatrixLinearOperator(
        _SINGULAR_COVARIANCES[name], lx.positive_semidefinite_tag
    )
    x = jnp.array([0.1, -0.2, 0.3])

    def f(x):
        return gaussian_log_prob(jnp.zeros(3), cov, x)

    value = jax.jit(f)(x) if jit else f(x)
    assert not jnp.isfinite(value)


def test_log_prob_of_regular_covariance_is_unchanged():
    """gh-302: throw=False changes nothing for a well-posed solve."""
    a = jr.normal(jr.key(0), (4, 4))
    cov = lx.MatrixLinearOperator(a @ a.T + jnp.eye(4), lx.positive_semidefinite_tag)
    r = jr.normal(jr.key(1), (4,))
    solved = gaussx_linalg.solve(cov, r)
    reference = lx.linear_solve(cov, r, lx.AutoLinearSolver(well_posed=True)).value
    assert jnp.array_equal(solved, reference)


def test_gradient_through_a_singular_solve_is_non_finite():
    """gh-302 review: lineax's JVP/transpose solve with throw=True, so the
    default dense path avoids lineax and a gradient is nan, not a raise."""
    x = jnp.array([0.1, -0.2, 0.3])

    def f(S):
        cov = lx.MatrixLinearOperator(S, lx.positive_semidefinite_tag)
        return gaussian_log_prob(jnp.zeros(3), cov, x)

    grad = jax.grad(f)(jnp.ones((3, 3)))
    assert not jnp.all(jnp.isfinite(grad))


def test_explicit_solver_still_raises_when_it_fails():
    """gh-302 review: an explicit solver keeps lineax's error, so an
    unconverged iterative solve is not silently returned."""
    import equinox as eqx

    a = jr.normal(jr.key(0), (6, 6))
    cov = lx.MatrixLinearOperator(a @ a.T + jnp.eye(6), lx.positive_semidefinite_tag)
    solver = lx.CG(rtol=1e-14, atol=1e-14, max_steps=1)
    with pytest.raises(eqx.EquinoxRuntimeError):
        gaussx_linalg.solve(cov, jnp.ones(6), solver=solver)


@pytest.mark.parametrize(
    "tag",
    [lx.positive_semidefinite_tag, lx.lower_triangular_tag, lx.upper_triangular_tag],
)
def test_default_dense_solve_matches_lineax_by_tag(tag):
    a = jr.normal(jr.key(0), (5, 5))
    if tag is lx.positive_semidefinite_tag:
        matrix = a @ a.T + jnp.eye(5)
    elif tag is lx.lower_triangular_tag:
        matrix = jnp.tril(a) + 5 * jnp.eye(5)
    else:
        matrix = jnp.triu(a) + 5 * jnp.eye(5)
    op = lx.MatrixLinearOperator(matrix, tag)
    b = jr.normal(jr.key(1), (5,))
    reference = lx.linear_solve(op, b, lx.AutoLinearSolver(well_posed=True)).value
    assert jnp.allclose(gaussx_linalg.solve(op, b), reference, rtol=1e-12, atol=1e-12)


# -- PRNG key threading to stochastic logdets (gh-384) ----------------------


def _key_test_problem():
    op = psd_operator(random_pd_matrix(jr.key(0), 12, jitter=12.0))
    return op, jr.normal(jr.key(1), (12,), dtype=op.as_matrix().dtype)


def test_gaussian_log_prob_threads_the_key_to_the_probes():
    op, y = _key_test_problem()
    loc = jnp.zeros_like(y)
    cg = gaussx_linalg.CGSolver(num_probes=4, lanczos_order=4)
    k1, k2 = jr.key(10), jr.key(11)
    lp1 = gaussian_log_prob(loc, op, y, solver=cg, key=k1)
    lp2 = gaussian_log_prob(loc, op, y, solver=cg, key=k2)
    assert not tree_allclose(lp1, lp2)
    # The key reaches the probes: the log-prob is assembled from exactly
    # CGSolver().logdet(op, key=k1).
    quad = y @ cg.solve(op, y)
    expected = -0.5 * (12 * jnp.log(2 * jnp.pi) + cg.logdet(op, key=k1) + quad)
    assert tree_allclose(lp1, expected)
    # No key: unchanged, the strategy's own seed.
    no_key = -0.5 * (12 * jnp.log(2 * jnp.pi) + cg.logdet(op) + quad)
    assert tree_allclose(gaussian_log_prob(loc, op, y, solver=cg), no_key)


def test_entropy_and_kl_thread_the_key():
    op, y = _key_test_problem()
    cg = gaussx_linalg.CGSolver(num_probes=4, lanczos_order=4)
    k = jr.key(10)
    entropy = gaussian_entropy(op, solver=cg, key=k)
    assert tree_allclose(
        entropy, 0.5 * (12 * (1 + jnp.log(2 * jnp.pi)) + cg.logdet(op, key=k))
    )
    kl = kl_standard_normal(y, op, solver=cg, key=k)
    expected = 0.5 * (jnp.trace(op.as_matrix()) + y @ y - 12 - cg.logdet(op, key=k))
    assert tree_allclose(kl, expected)


def test_a_toeplitz_covariance_forms_no_dense_matrix():
    """gh-906: neither the density nor the draws of a long stationary series."""
    size = 4096
    column = jnp.exp(-jnp.arange(size) / 50.0).at[0].add(0.1)

    def log_prob(column):
        covariance = gaussx_linalg.Toeplitz(column)
        return gaussian_log_prob(jnp.zeros(size), covariance, jnp.ones(size))

    def draw(column):
        covariance = gaussx_linalg.Toeplitz(column)
        return sample_mvn(jnp.zeros(size), covariance, key=jr.key(0), num_samples=1)

    for function in (log_prob, jax.grad(log_prob), draw):
        assert f"{size},{size}" not in str(jax.make_jaxpr(function)(column))


def test_a_toeplitz_density_matches_the_dense_one():
    size = 256
    column = jnp.exp(-jnp.arange(size) / 50.0).at[0].add(0.1)
    covariance = gaussx_linalg.Toeplitz(column)
    dense = lx.MatrixLinearOperator(
        covariance.as_matrix(), lx.positive_semidefinite_tag
    )
    value = jr.normal(jr.key(0), (size,))
    result, exact = (
        gaussian_log_prob(jnp.zeros(size), operator, value)
        for operator in (covariance, dense)
    )
    assert jnp.allclose(result, exact, rtol=1e-5)
