"""hessian_operator: a matrix-free Hessian of a scalar function (gh-956)."""

from __future__ import annotations

import jax
import jax.flatten_util
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import CGSolver, hessian_operator, hutchinson_hessian_diag, solve
from gaussx_linalg._einx import reduce
from gaussx_linalg._testing import random_pd_matrix


def _eps(array: jax.Array) -> float:
    return float(jnp.finfo(array.dtype).eps)


def _rosenbrock(theta: jax.Array) -> jax.Array:
    return jnp.sum(100.0 * (theta[1:] - theta[:-1] ** 2) ** 2 + (1.0 - theta[:-1]) ** 2)


def test_quadratic_hessian_is_its_matrix():
    matrix = random_pd_matrix(jr.key(0), 6)
    offset = jnp.arange(6.0, dtype=matrix.dtype)

    def quadratic(theta):
        return 0.5 * theta @ matrix @ theta - offset @ theta

    H = hessian_operator(quadratic, jnp.zeros(6, dtype=matrix.dtype))
    norm = float(jnp.linalg.norm(matrix, 2))
    assert jnp.allclose(H.as_matrix(), matrix, atol=10 * _eps(matrix) * norm)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("linearise", [True, False])
def test_rosenbrock_matches_jax_hessian(seed, linearise):
    point = jr.normal(jr.key(seed), (5,))
    H = hessian_operator(_rosenbrock, point, linearise=linearise)
    reference = jax.hessian(_rosenbrock)(point)
    scale = float(jnp.abs(reference).max())
    assert jnp.allclose(H.as_matrix(), reference, atol=100 * _eps(point) * scale)


def test_default_tag_is_symmetric_only():
    H = hessian_operator(_rosenbrock, jnp.ones(4))
    assert lx.is_symmetric(H)
    assert not lx.is_positive_semidefinite(H)
    assert jnp.allclose(H.T.as_matrix(), H.as_matrix())
    psd = hessian_operator(_rosenbrock, jnp.ones(4), tags=lx.positive_semidefinite_tag)
    assert lx.is_positive_semidefinite(psd)


def test_linearise_options_agree():
    point = jr.normal(jr.key(4), (5,))
    direction = jr.normal(jr.key(5), (5,))
    stored = hessian_operator(_rosenbrock, point, linearise=True).mv(direction)
    recomputed = hessian_operator(_rosenbrock, point, linearise=False).mv(direction)
    assert jnp.allclose(stored, recomputed, rtol=100 * _eps(point))


def test_pytree_point_keeps_its_structure():
    def fn(params):
        return jnp.sum(params["a"] ** 4) + jnp.sum(params["a"]) * jnp.sum(
            params["b"] ** 2
        )

    point = {"a": jnp.array([1.0, 2.0]), "b": jnp.array([0.5, -1.0, 2.0])}
    H = hessian_operator(fn, point)
    direction = {"a": jnp.array([1.0, 0.0]), "b": jnp.array([0.0, 1.0, 0.0])}
    product = H.mv(direction)
    assert jax.tree.structure(product) == jax.tree.structure(point)
    flat_point, unflatten = jax.flatten_util.ravel_pytree(point)
    flat_direction, _ = jax.flatten_util.ravel_pytree(direction)
    reference = jax.hessian(lambda flat: fn(unflatten(flat)))(flat_point)
    flat_product, _ = jax.flatten_util.ravel_pytree(product)
    assert jnp.allclose(flat_product, reference @ flat_direction, rtol=1e-5)


def test_hutchinson_diagonal_from_the_operator():
    matrix = random_pd_matrix(jr.key(7), 8)

    def quadratic(theta):
        return 0.5 * theta @ matrix @ theta

    H = hessian_operator(quadratic, jnp.zeros(8, dtype=matrix.dtype))
    estimate = hutchinson_hessian_diag(
        H.mv, jr.key(8), 8, n_samples=4000, dtype=matrix.dtype
    )
    # Rademacher Hutchinson: sd_i = √(Σ_{j≠i} A_ij²) / √P
    off_diagonal = matrix - jnp.diag(jnp.diag(matrix))
    stderr = jnp.sqrt(reduce(off_diagonal**2, "i j -> i", "sum") / 4000)
    assert bool(jnp.all(jnp.abs(estimate - jnp.diag(matrix)) < 5 * stderr + 1e-6))


def test_jit_and_vmap():
    point = jr.normal(jr.key(9), (4,))
    directions = jr.normal(jr.key(10), (3, 4))

    @jax.jit
    def apply(point, direction):
        return hessian_operator(_rosenbrock, point).mv(direction)

    batched = jax.vmap(apply, in_axes=(None, 0))(point, directions)
    looped = jnp.stack([apply(point, d) for d in directions])
    assert jnp.allclose(batched, looped, rtol=100 * _eps(point))


def test_cg_solve_differentiates_through_the_operator():
    """d/ds of the Newton step for f_s(θ) = ½ θᵀ (A + s I) θ − bᵀ θ."""
    matrix = random_pd_matrix(jr.key(11), 5) + 5.0 * jnp.eye(5)
    offset = jnp.ones(5, dtype=matrix.dtype)

    def step_norm(shift):
        def fn(theta):
            return 0.5 * theta @ (matrix + shift * jnp.eye(5)) @ theta - offset @ theta

        H = hessian_operator(
            fn, jnp.zeros(5, dtype=matrix.dtype), tags=lx.positive_semidefinite_tag
        )
        step = solve(H, offset, solver=CGSolver(rtol=1e-6, atol=1e-6))
        return jnp.sum(step**2)

    shift = jnp.asarray(0.5, dtype=matrix.dtype)
    gradient = jax.grad(step_norm)(shift)
    reference = jax.grad(
        lambda s: jnp.sum(jnp.linalg.solve(matrix + s * jnp.eye(5), offset) ** 2)
    )(shift)
    assert jnp.allclose(gradient, reference, rtol=1e-3)
