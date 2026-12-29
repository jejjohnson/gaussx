"""`sample_mvn` of a sum, an interpolated covariance and a pure product."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_infer._gaussians import _matrix_free_draws as matrix_free
from gaussx_linalg._einx import rearrange


PSD = lx.positive_semidefinite_tag


def _kernel(n, scale=0.2):
    points = jnp.linspace(0.0, 1.0, n)
    return jnp.exp(-(jnp.subtract.outer(points, points) ** 2) / (2 * scale**2))


def _product(matrix):
    structure = jax.ShapeDtypeStruct((len(matrix),), matrix.dtype)
    return lx.FunctionLinearOperator(lambda v: matrix @ v, structure, PSD)


def _check_covariance(covariance, dense, count=20_000):
    n = len(dense)
    draws = gaussx_infer.sample_mvn(
        jnp.zeros(n), covariance, key=jr.key(0), num_samples=count
    )
    # each entry of the sample covariance has a standard error of at most
    # √(2 / count) max diag(Σ); five of them leave room for all n² entries
    bound = 5 * jnp.sqrt(2 / count) * jnp.max(jnp.diag(dense))
    assert jnp.max(jnp.abs(draws.T @ draws / count - dense)) < bound


def _refuse(self):
    raise AssertionError("formed the matrix")


def test_a_sum_is_drawn_part_by_part(monkeypatch):
    toeplitz = gaussx_linalg.Toeplitz(jnp.array([2.0, 0.5, 0.1, 0.0]), tags=PSD)
    first = lx.MatrixLinearOperator(_kernel(4), PSD)
    noise = lx.DiagonalLinearOperator(jnp.full(4, 0.3))
    total = lx.AddLinearOperator(lx.AddLinearOperator(first, 2.0 * toeplitz), noise)
    dense = total.as_matrix()
    monkeypatch.setattr(lx.AddLinearOperator, "as_matrix", _refuse)
    monkeypatch.setattr(gaussx_linalg.Toeplitz, "as_matrix", _refuse)
    _check_covariance(total, dense)


def test_a_sum_with_a_part_that_is_no_covariance_is_drawn_whole():
    first = lx.MatrixLinearOperator(2.0 * jnp.eye(3), PSD)
    second = lx.MatrixLinearOperator(-_kernel(3, 0.1), lx.symmetric_tag)
    total = lx.AddLinearOperator(first, second)
    _check_covariance(total, total.as_matrix())


def test_an_interpolated_covariance_is_drawn_on_its_grid(monkeypatch):
    column = jnp.exp(-jnp.linspace(0.0, 3.0, 8))
    grid = gaussx_linalg.Toeplitz(column, tags=PSD)
    indices = jr.randint(jr.key(1), (5, 2), 0, 8)
    weights = jr.uniform(jr.key(2), (5, 2))
    covariance = gaussx_linalg.InterpolatedOperator(grid, indices, weights)
    dense = covariance.as_matrix()
    monkeypatch.setattr(gaussx_linalg.InterpolatedOperator, "as_matrix", _refuse)
    _check_covariance(covariance, dense)


def test_the_krylov_draw_is_that_of_the_dense_root():
    n = 24
    matrix = _kernel(n, 0.1) + 0.1 * jnp.eye(n)
    key, count = jr.key(3), 6
    values, basis = jnp.linalg.eigh(matrix)
    noise = jr.normal(key, (n, count), matrix.dtype)
    exact = (((basis * jnp.sqrt(values)) @ basis.T) @ noise).T
    draws = matrix_free.krylov_draws(_product(matrix), key, count, 22)
    assert jnp.allclose(draws, exact, atol=1e-3)


@pytest.mark.slow
def test_the_gradient_of_a_krylov_draw_is_that_of_the_dense_root():
    n, key = 24, jr.key(3)
    matrix = _kernel(n, 0.1)
    weights = jr.normal(jr.key(4), (n,), matrix.dtype)

    def krylov(scale):
        covariance = _product(_kernel(n, scale) + 0.1 * jnp.eye(n))
        return jnp.sum(matrix_free.krylov_draws(covariance, key, 1, n) @ weights)

    def dense(scale):
        matrix = _kernel(n, scale) + 0.1 * jnp.eye(n)
        noise = jr.normal(key, (n, 1), matrix.dtype)
        root = gaussx_linalg.sqrt(lx.MatrixLinearOperator(matrix, lx.symmetric_tag))
        return jnp.sum(weights @ (root.as_matrix() @ noise))

    got, expected = jax.jit(jax.grad(krylov))(0.1), jax.grad(dense)(0.1)
    assert jnp.allclose(got, expected, rtol=1e-3, atol=1e-3)


def test_too_few_steps_raise():
    matrix = _product(jnp.diag(jnp.logspace(-2, 2, 40)))
    with pytest.raises(Exception, match="lanczos_order"):
        matrix_free.krylov_draws(matrix, jr.key(0), 2, 3)


def test_which_covariances_are_drawn_by_products():
    def product(n):
        structure = jax.ShapeDtypeStruct((n,), jnp.result_type(float))
        return lx.FunctionLinearOperator(lambda v: 2.0 * v, structure, PSD)

    takes = matrix_free.takes_krylov_draws
    assert takes(product(2000), 1, 100)
    assert not takes(product(500), 1, 100)
    # one dense root is cheaper than a million products, while it fits
    assert not takes(product(2000), 10_000, 100)
    assert takes(product(50_000), 100_000, 100)


def test_a_large_product_is_never_formed():
    n = 1500
    structure = jax.ShapeDtypeStruct((n,), jnp.result_type(float))
    covariance = lx.FunctionLinearOperator(
        lambda v: 1.5 * v + 0.5 * (jnp.roll(v, 1) + jnp.roll(v, -1)), structure, PSD
    )

    def draw(key):
        return gaussx_infer.sample_mvn(jnp.zeros(n), covariance, key=key)

    assert f"{n},{n}" not in str(jax.make_jaxpr(draw)(jr.key(0)))
    # var(x) = 1.5 for every entry
    assert abs(jnp.var(jax.jit(draw)(jr.key(0))) - 1.5) < 0.4


def test_rounding_in_float32_does_not_raise():
    # √γ of the many eigenvalues γ ≈ 0 is good to √(ε ‖Σ‖) only
    n = 1500
    points = jnp.linspace(0, 1, n, dtype=jnp.float32)
    covariance = gaussx_linalg.Toeplitz(jnp.exp(-(points**2) / 0.02), tags=PSD)
    draw = jax.jit(
        lambda key: matrix_free.krylov_draws(covariance, key, 1, 100, True)[0]
    )
    for seed in range(8):
        assert jnp.all(jnp.isfinite(draw(jr.key(seed))))


def test_an_unused_fallback_does_not_raise_under_vmap():
    n = 1100
    diagonal = jnp.logspace(-3, 4, n)

    def draw(scale):
        blocks = rearrange(scale * diagonal, "n -> n 1 1")
        covariance = gaussx_linalg.BlockTriDiag(blocks, jnp.zeros((n - 1, 1, 1)))
        return gaussx_infer.sample_mvn(
            jnp.zeros(n), covariance, key=jr.key(0), lanczos_order=5
        )[0]

    # one compilation for both, or this takes more than 5 s
    @jax.jit
    def draw_both(scales):
        return jax.vmap(draw)(scales)[1], draw(scales[1])

    batched, single = draw_both(jnp.array([1.0, 2.0]))
    assert jnp.allclose(batched, single, rtol=1e-4)
