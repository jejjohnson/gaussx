"""Tests for `GaussianPrior`: whitening maps, log-density, draws, transforms."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from scipy.stats import multivariate_normal

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._testing import assert_sample_moments, random_pd_matrix


def _lower(key: jax.Array, n: int) -> lx.MatrixLinearOperator:
    """A lower Cholesky factor of a random positive-definite matrix."""
    factor = jnp.linalg.cholesky(random_pd_matrix(key, n, jitter=1.0))
    return lx.MatrixLinearOperator(factor, lx.lower_triangular_tag)


def _scales() -> dict[str, lx.AbstractLinearOperator]:
    """One scale L of each structure the prior is meant to keep, N = 6."""
    n = 6
    U = jr.normal(jr.key(5), (n, 2))
    return {
        "diagonal": lx.DiagonalLinearOperator(
            jnp.array([0.5, 1.0, 2.0, 4.0, 0.1, 10.0])
        ),
        "dense_lower": _lower(jr.key(1), n),
        # Square and non-singular but not triangular.
        "dense_general": lx.MatrixLinearOperator(
            random_pd_matrix(jr.key(2), n, jitter=1.0) + jnp.triu(jnp.ones((n, n)))
        ),
        "kronecker": gaussx_linalg.Kronecker(
            _lower(jr.key(3), 2), _lower(jr.key(4), 3)
        ),
        # L = D + U Uᵀ, low-rank plus diagonal.
        "low_rank_plus_diag": gaussx_linalg.LowRankUpdate(
            lx.DiagonalLinearOperator(jnp.linspace(0.5, 2.0, n)), U
        ),
    }


_SCALES = _scales()
_IDS = list(_SCALES)


def _lower_part(tree):
    """Zero the upper triangle of every lower-triangular-tagged matrix leaf."""

    def keep_lower(node):
        if isinstance(node, lx.MatrixLinearOperator) and (
            lx.lower_triangular_tag in node.tags
        ):
            return lx.MatrixLinearOperator(jnp.tril(node.matrix), node.tags)
        return node

    is_matrix = lambda node: isinstance(node, lx.MatrixLinearOperator)
    return jax.tree.map(keep_lower, tree, is_leaf=is_matrix)


def _prior(name: str) -> gaussx_infer.GaussianPrior:
    loc = jnp.linspace(-1.0, 1.0, 6)
    return gaussx_infer.GaussianPrior(loc, _SCALES[name])


@pytest.mark.x64_only(reason="1e-12 round-trip tolerance")
@pytest.mark.parametrize("name", _IDS)
def test_whiten_unwhiten_round_trip(name):
    prior = _prior(name)
    white = jr.normal(jr.key(10), (6,))
    value = prior.unwhiten(white)
    # z = μ + L ω, against the dense L
    dense = prior.loc + prior.scale.as_matrix() @ white
    assert jnp.allclose(value, dense, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(prior.whiten(value), white, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(prior.unwhiten(prior.whiten(dense)), dense, atol=1e-12)


@pytest.mark.x64_only(reason="1e-10 agreement with scipy")
@pytest.mark.parametrize("name", _IDS)
def test_log_prob_matches_scipy(name):
    prior = _prior(name)
    value = jr.normal(jr.key(11), (6,))
    scale = prior.scale.as_matrix()
    covariance = scale @ scale.T
    expected = multivariate_normal.logpdf(value, prior.loc, covariance)
    assert jnp.allclose(prior.log_prob(value), expected, rtol=1e-10, atol=1e-10)
    # The same density through the covariance operator.
    via_cov = gaussx_infer.gaussian_log_prob(prior.loc, prior.covariance, value)
    assert jnp.allclose(prior.log_prob(value), via_cov, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(prior.covariance.as_matrix(), covariance, atol=1e-12)


@pytest.mark.parametrize("name", ["diagonal", "kronecker", "low_rank_plus_diag"])
def test_sample_moments(name):
    prior = _prior(name)
    draws = prior.sample(jr.key(12), (4096,))
    assert draws.shape == (4096, 6)
    scale = prior.scale.as_matrix()
    # Bounds from each estimator's own sampling distribution (7σ, gh-220).
    assert_sample_moments(draws, prior.loc, scale @ scale.T)


def test_sample_batch_shape_and_dtype():
    prior = gaussx_infer.GaussianPrior.diagonal(
        jnp.zeros(3, dtype=jnp.float32), jnp.ones(3, dtype=jnp.float32)
    )
    draws = prior.sample(jr.key(0), (4, 2))
    assert draws.shape == (4, 2, 3)
    assert draws.dtype == jnp.float32
    assert prior.sample(jr.key(0)).shape == (3,)
    assert prior.log_prob(jnp.zeros(3, dtype=jnp.float32)).dtype == jnp.float32


@pytest.mark.slow
@pytest.mark.parametrize("name", ["diagonal", "kronecker", "low_rank_plus_diag"])
def test_jit_vmap_grad(name):
    prior = _prior(name)
    whites = jr.normal(jr.key(13), (3, 6))

    eager = jax.vmap(prior.unwhiten)(whites)
    jitted = jax.jit(jax.vmap(lambda p, w: p.unwhiten(w), in_axes=(None, 0)))
    assert jnp.allclose(jitted(prior, whites), eager, atol=1e-5)

    values = eager
    log_probs = jax.jit(jax.vmap(lambda p, z: p.log_prob(z), in_axes=(None, 0)))
    assert jnp.allclose(
        log_probs(prior, values),
        jnp.stack([prior.log_prob(z) for z in values]),
        atol=1e-4,
    )

    # ∇_z log 𝒩(z; μ, Σ) = −Σ⁻¹ (z − μ)
    scale = prior.scale.as_matrix()
    covariance = scale @ scale.T
    grad_value = jax.jit(jax.grad(lambda z: prior.log_prob(z)))(values[0])
    expected = -jnp.linalg.solve(covariance, values[0] - prior.loc)
    assert jnp.allclose(grad_value, expected, rtol=1e-4, atol=1e-4)

    # ∇ through the prior's own parameters agrees with the dense density.
    def dense_log_prob(module, z):
        L = module.scale.as_matrix()
        return jax.scipy.stats.multivariate_normal.logpdf(z, module.loc, L @ L.T)

    grads = jax.jit(jax.grad(lambda p: p.log_prob(values[1])))(prior)
    dense_grads = jax.grad(lambda p: dense_log_prob(p, values[1]))(prior)
    # A lower-triangular tag says the entries above the diagonal are zero,
    # so the density has no derivative there; compare the lower triangle.
    grads, dense_grads = _lower_part(grads), _lower_part(dense_grads)
    leaves = jax.tree.leaves(grads)
    dense_leaves = jax.tree.leaves(dense_grads)
    assert len(leaves) == len(dense_leaves)
    for got, want in zip(leaves, dense_leaves, strict=True):
        assert jnp.allclose(got, want, rtol=1e-4, atol=1e-4)


def test_diagonal_constructor():
    std = jnp.array([1.0, 0.1, 10.0])
    prior = gaussx_infer.GaussianPrior.diagonal(jnp.zeros(3), std)
    assert isinstance(prior.scale, lx.DiagonalLinearOperator)
    assert jnp.allclose(prior.whiten(std), jnp.ones(3))


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="loc has shape"):
        gaussx_infer.GaussianPrior(jnp.zeros(4), lx.DiagonalLinearOperator(jnp.ones(3)))
    rectangular = lx.MatrixLinearOperator(jnp.ones((3, 2)))
    with pytest.raises(ValueError, match="square"):
        gaussx_infer.GaussianPrior(jnp.zeros(2), rectangular)


def test_loc_defaults_to_zeros():
    scale = _SCALES["kronecker"]
    prior = gaussx_infer.GaussianPrior(scale=scale)
    assert prior.loc.shape == (6,)
    assert prior.loc.dtype == scale.in_structure().dtype
    assert jnp.all(prior.loc == 0)
    assert jnp.allclose(prior.unwhiten(jnp.ones(6)), scale.mv(jnp.ones(6)))
    with pytest.raises(TypeError, match="scale"):
        gaussx_infer.GaussianPrior()


@pytest.mark.x64_only(reason="1e-10 agreement with scipy")
@pytest.mark.parametrize("kind", ["diagonal", "low_rank_non_symmetric"])
def test_log_prob_negative_determinant(kind):
    n = 4
    if kind == "diagonal":
        scale = lx.DiagonalLinearOperator(jnp.array([1.0, -2.0, 0.5, 3.0]))
    else:
        D = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0, 0.5, 3.0]))
        U = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [-4.0, 0.0]])
        V = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        scale = gaussx_linalg.LowRankUpdate(D, U, None, V)
    dense = scale.as_matrix()
    assert jnp.linalg.det(dense) < 0
    prior = gaussx_infer.GaussianPrior(jnp.zeros(n), scale)
    value = jr.normal(jr.key(21), (n,))
    expected = multivariate_normal.logpdf(value, jnp.zeros(n), dense @ dense.T)
    assert jnp.allclose(prior.log_prob(value), expected, rtol=1e-10, atol=1e-10)
