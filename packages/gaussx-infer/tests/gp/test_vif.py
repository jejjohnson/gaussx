"""Tests for the prediction of the inducing-point plus Vecchia approximation."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import gaussx_infer
import gaussx_linalg


NUGGET = 0.05
X = jr.uniform(jr.key(0), (30, 2))
Z = jr.uniform(jr.key(1), (5, 2))
NEW = jr.uniform(jr.key(2), (7, 2), minval=-0.5, maxval=1.5)
Y = jnp.sin(5 * X[:, 0]) + X[:, 1]


def kernel(left, right):
    gaps = einx.subtract("a d, b d -> a b d", left, right)
    r = jnp.sqrt(3.0 * einx.sum("a b [d]", gaps**2) + 1e-30) / 0.4
    return (1.0 + r) * jnp.exp(-r)


def tolerance(tight, loose=5e-3):
    return tight if jax.config.jax_enable_x64 else loose


def predict(Z, k, k_new, **options):
    c = gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=k, nugget=NUGGET)
    factors = gaussx_linalg.vif_factors(kernel, X, Z, c, nugget=NUGGET)
    near = gaussx_linalg.vif_neighbors(
        kernel, X, Z, num_neighbors=k_new, nugget=NUGGET, new_inputs=NEW
    )
    return gaussx_infer.vif_predict(
        kernel, X, Z, factors, Y, NEW, near, nugget=NUGGET, **options
    )


@pytest.mark.parametrize(
    "places", [pytest.param(Z, marks=pytest.mark.slow), Z[:0]], ids=["Z", "no Z"]
)
def test_all_neighbors_give_the_exact_posterior(places):
    mean, variance = predict(places, 29, 30)
    gain = jnp.linalg.solve(kernel(X, X) + NUGGET * jnp.eye(30), kernel(X, NEW))
    tol = tolerance(1e-6)
    assert jnp.allclose(mean, gain.T @ Y, atol=tol)
    exact = 1.0 - einx.dot("n p, n p -> p", kernel(X, NEW), gain)
    assert jnp.allclose(variance, exact, atol=tol)


def test_no_neighbors_give_the_fitc_posterior():
    mean, variance = predict(Z, 0, 0)
    cross, new = kernel(X, Z), kernel(NEW, Z)
    K_ZZ = kernel(Z, Z)
    Q = cross @ jnp.linalg.solve(K_ZZ, cross.T)
    S = Q + jnp.diag(1.0 - jnp.diag(Q)) + NUGGET * jnp.eye(30)
    Q_new = new @ jnp.linalg.solve(K_ZZ, cross.T)
    tol = tolerance(1e-6)
    assert jnp.allclose(mean, Q_new @ jnp.linalg.solve(S, Y), atol=tol)
    exact = 1.0 - jnp.diag(Q_new @ jnp.linalg.solve(S, Q_new.T))
    assert jnp.allclose(variance, exact, atol=tol)


@pytest.mark.slow
def test_few_neighbors_condition_the_joint_approximation():
    # Σ̃ of the readings and one new place, which comes last in the order
    k = 4
    mean, variance = predict(Z, k, k, chunk_size=3)
    c = gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=k, nugget=NUGGET)
    near = gaussx_linalg.vif_neighbors(
        kernel, X, Z, num_neighbors=k, nugget=NUGGET, new_inputs=NEW
    )
    nugget = jnp.full(31, NUGGET).at[-1].set(0.0)
    for i in range(3):
        joint = gaussx_linalg.vif_covariance(
            kernel,
            jnp.concatenate([X, NEW[i : i + 1]]),
            Z,
            jnp.concatenate([c, near[i : i + 1]]),
            nugget=nugget,
        ).as_matrix()
        gain = jnp.linalg.solve(joint[:30, :30], joint[:30, 30])
        tol = tolerance(1e-6)
        assert jnp.allclose(mean[i], gain @ Y, atol=tol)
        assert jnp.allclose(
            variance[i], joint[30, 30] - gain @ joint[:30, 30], atol=tol
        )
