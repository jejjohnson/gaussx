"""`condition_linear`: dense formulas, the selector case, transforms and structure."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._testing import random_pd_matrix


D_X, M = 6, 3


def _problem(key, *, noise: bool):
    k_cov, k_mean, k_h, k_y, k_r = jr.split(key, 5)
    cov = random_pd_matrix(k_cov, D_X)
    mean = jr.normal(k_mean, (D_X,))
    H = jr.normal(k_h, (M, D_X))
    y = jr.normal(k_y, (M,))
    R = random_pd_matrix(k_r, M) if noise else jnp.zeros((M, M))
    return mean, cov, H, y, R


def _dense_posterior(mean, cov, H, y, R):
    # S = H Σ Hᵀ + R, μ' = μ + Σ Hᵀ S⁻¹ (y − H μ), Σ' = Σ − Σ Hᵀ S⁻¹ H Σ
    S = H @ cov @ H.T + R
    gain = jnp.linalg.solve(S, H @ cov).T
    return mean + gain @ (y - H @ mean), cov - gain @ H @ cov


def _condition(mean, cov, H, y, R, *, noise: bool):
    state = gaussx_infer.GaussianState(
        mean=mean, cov=lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)
    )
    return gaussx_infer.condition_linear(
        state,
        lx.MatrixLinearOperator(H),
        y,
        noise=lx.MatrixLinearOperator(R) if noise else None,
    )


@pytest.mark.parametrize("noise", [False, True])
def test_matches_the_dense_formulas(noise: bool) -> None:
    mean, cov, H, y, R = _problem(jr.key(0), noise=noise)
    posterior = _condition(mean, cov, H, y, R, noise=noise)
    want_mean, want_cov = _dense_posterior(mean, cov, H, y, R)
    np.testing.assert_allclose(posterior.mean, want_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        posterior.cov.as_matrix(), want_cov, rtol=1e-10, atol=1e-10
    )


@pytest.mark.slow
def test_a_row_selector_equals_conditional() -> None:
    mean, cov, _, _, _ = _problem(jr.key(1), noise=False)
    observed = jnp.array([1, 4])
    values = jnp.array([0.3, -1.2])
    H = jnp.eye(D_X)[observed]
    posterior = _condition(mean, cov, H, values, None, noise=False)
    want_mean, want_cov = gaussx_infer.conditional(
        mean,
        lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag),
        observed,
        values,
    )
    free = jnp.array([0, 2, 3, 5])
    np.testing.assert_allclose(posterior.mean[free], want_mean, atol=1e-10)
    # the observed entries are pinned to their values with zero variance
    np.testing.assert_allclose(posterior.mean[observed], values, atol=1e-10)
    matrix = posterior.cov.as_matrix()
    np.testing.assert_allclose(matrix[free][:, free], want_cov.as_matrix(), atol=1e-10)
    np.testing.assert_allclose(matrix[observed][:, observed], 0.0, atol=1e-10)


def test_the_covariance_is_a_psd_low_rank_update_of_the_prior() -> None:
    mean, cov, H, y, R = _problem(jr.key(2), noise=True)
    posterior = _condition(mean, cov, H, y, R, noise=True)
    assert isinstance(posterior.cov, gaussx_linalg.LowRankUpdate)
    assert posterior.cov.rank == M
    assert lx.is_positive_semidefinite(posterior.cov)
    assert lx.is_symmetric(posterior.cov)


def test_redundant_exact_observations_raise() -> None:
    mean, cov, H, y, _ = _problem(jr.key(3), noise=False)
    # the third row repeats the first: S is singular without noise
    H = H.at[2].set(H[0])
    with pytest.raises(eqx.EquinoxRuntimeError, match="not positive definite"):
        _condition(mean, cov, H, y, None, noise=False)


def test_contradictory_repeated_observations_raise_despite_a_finite_factor() -> None:
    # S = [[2, 2], [2, 2]]: Cholesky leaves a finite round-off pivot, not a NaN
    prior = gaussx_infer.GaussianState(
        mean=jnp.zeros(2), cov=lx.DiagonalLinearOperator(jnp.ones(2))
    )
    H = lx.MatrixLinearOperator(jnp.ones((2, 2)))
    with pytest.raises(eqx.EquinoxRuntimeError, match="not positive definite"):
        gaussx_infer.condition_linear(prior, H, jnp.array([0.0, 1.0]))


def test_jit_and_grad_through_the_observations_and_the_mean() -> None:
    mean, cov, H, y, R = _problem(jr.key(4), noise=True)

    def total(mean, y):
        return jnp.sum(_condition(mean, cov, H, y, R, noise=True).mean)

    jitted = jax.jit(total)(mean, y)
    np.testing.assert_allclose(jitted, total(mean, y), rtol=1e-12)
    grad_mean, grad_y = jax.jit(jax.grad(total, argnums=(0, 1)))(mean, y)

    def dense_total(mean, y):
        return jnp.sum(_dense_posterior(mean, cov, H, y, R)[0])

    want_mean, want_y = jax.grad(dense_total, argnums=(0, 1))(mean, y)
    np.testing.assert_allclose(grad_mean, want_mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(grad_y, want_y, rtol=1e-10, atol=1e-12)


def _largest_intermediate(fn, *args) -> int:
    jaxpr = jax.make_jaxpr(fn)(*args)
    sizes = [
        int(np.prod(var.aval.shape))
        for eqn in jaxpr.jaxpr.eqns
        for var in eqn.outvars
        if hasattr(var.aval, "shape")
    ]
    return max(sizes)


@pytest.mark.parametrize("prior", ["diagonal", "low_rank"])
def test_no_dense_state_by_state_array_for_a_structured_prior(prior: str) -> None:
    big = 200
    key_u, key_h = jr.split(jr.key(5))
    if prior == "diagonal":
        cov = lx.DiagonalLinearOperator(jnp.linspace(1.0, 2.0, big))
    else:
        cov = gaussx_linalg.LowRankUpdate(
            lx.DiagonalLinearOperator(jnp.ones(big)), jr.normal(key_u, (big, 4))
        )
    H = lx.MatrixLinearOperator(jr.normal(key_h, (M, big)))

    def run(mean, y):
        state = gaussx_infer.GaussianState(mean=mean, cov=cov)
        posterior = gaussx_infer.condition_linear(state, H, y)
        return posterior.mean, posterior.cov.mv(mean)

    # the largest array is (D_x, M) or (D_x, k), far below D_x²
    assert _largest_intermediate(run, jnp.zeros(big), jnp.ones(M)) < big * 10


def test_float32_stays_float32() -> None:
    mean, cov, H, y, R = (
        jnp.asarray(a, jnp.float32) for a in _problem(jr.key(6), noise=True)
    )
    posterior = _condition(mean, cov, H, y, R, noise=True)
    assert posterior.mean.dtype == jnp.float32
    assert posterior.cov.as_matrix().dtype == jnp.float32
    # the values agree with the dense formulas, to float32 round-off
    want_mean, want_cov = _dense_posterior(mean, cov, H, y, R)
    np.testing.assert_allclose(posterior.mean, want_mean, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        posterior.cov.as_matrix(), want_cov, rtol=1e-4, atol=1e-4
    )
