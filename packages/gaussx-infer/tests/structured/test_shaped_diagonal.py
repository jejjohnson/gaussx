"""Primitives on a diagonal whose array or pytree has a shape (#663, #682).

``lx.DiagonalLinearOperator(d)`` with d of shape (T, N) acts on (T, N) arrays,
and its matrix is diag(vec d), of size T N. ``lx.diagonal`` flattens d, so a
fast path that rebuilds or divides by it used to break on the shaped vector.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_infer
from gaussx_linalg._testing import assert_sample_moments, default_tolerances


def _diagonal() -> jax.Array:
    return jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.result_type(float))


def _assert_close(actual, expected) -> None:
    rtol, atol = default_tolerances(expected)
    assert actual.shape == expected.shape
    assert jnp.allclose(actual, expected, rtol=rtol, atol=atol)


def test_sample_mvn_of_a_dense_fallback_with_a_shaped_structure():
    """d + d has a (2, 3) structure, and its dense root acts on flat noise."""
    diagonal = lx.DiagonalLinearOperator(_diagonal())
    draws = gaussx_infer.sample_mvn(
        jnp.zeros(6, dtype=_diagonal().dtype),
        diagonal + diagonal,
        key=jr.key(0),
        num_samples=4,
    )
    assert draws.shape == (4, 6)
    assert jnp.all(jnp.isfinite(draws))


def test_gaussian_log_prob_takes_the_flattened_value():
    """log N(y; 0, diag(d)) = −½ (yᵀ D⁻¹ y + ln det D + M ln 2π)."""
    operator = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(_diagonal()), lx.positive_semidefinite_tag
    )
    value = jnp.ones(6, dtype=jnp.result_type(float))
    actual = gaussx_infer.gaussian_log_prob(jnp.zeros_like(value), operator, value)
    expected = -0.5 * (
        jnp.sum(1.0 / _diagonal())
        + jnp.sum(jnp.log(_diagonal()))
        + 6 * jnp.log(2.0 * jnp.pi)
    )
    _assert_close(actual, expected)


def test_sample_mvn_stays_flat_with_the_right_moments():
    operator = lx.DiagonalLinearOperator(_diagonal())
    draws = gaussx_infer.sample_mvn(
        jnp.zeros(6, dtype=_diagonal().dtype),
        operator,
        key=jr.key(0),
        num_samples=20_000,
    )
    assert draws.shape == (20_000, 6)
    # the moment bound comes from the estimator's own sampling distribution
    assert_sample_moments(draws, jnp.zeros(6), operator.as_matrix())
