"""Tests for the partial inverse of a stopped solve."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_infer import (
    BayesCGSolver,
    bayes_cg,
    extend_partial_inverse,
    partial_inverse,
    predict_mean,
    predict_variance,
)
from gaussx_linalg._testing import psd_operator, random_kronecker_pd


def _gp(num=40, noise=0.1):
    """A 1-D Matérn-3/2 GP on scattered inputs, with five test inputs."""
    x = jnp.sort(jr.uniform(jr.key(0), (num,), maxval=10.0))
    x_test = jnp.linspace(0.5, 9.5, 5)

    def kernel(a, b):
        scaled = jnp.sqrt(3.0) * jnp.abs(einx.subtract("i, j -> i j", a, b))
        return (1 + scaled) * jnp.exp(-scaled)

    covariance = kernel(x, x) + noise * jnp.eye(num)
    y = jnp.sin(x) + jnp.sqrt(noise) * jr.normal(jr.key(1), (num,))
    return covariance, y, kernel(x_test, x), jnp.ones(5)


def _dense(covariance, y, K_cross, prior):
    """The finished posterior, by dense solves."""
    mean = K_cross @ jnp.linalg.solve(covariance, y)
    solved = jnp.linalg.solve(covariance, K_cross.T)
    return mean, prior - jnp.diag(K_cross @ solved)


def _tolerance():
    # cond(Σ_y) ~ 1e2 here, so a few hundred ulp of either float
    return 1e3 * jnp.finfo(jnp.zeros(()).dtype).eps


@pytest.mark.parametrize(
    ("readings", "steps"), [(6, 0), (0, 6), (4, 3)], ids=["readings", "steps", "both"]
)
def test_directions_are_conjugate(readings, steps):
    """Sᵀ Σ_y S = I, and the stored products and residual match S."""
    covariance, y, _, _ = _gp()
    inverse = partial_inverse(
        psd_operator(covariance), y, readings=readings, steps=steps
    )
    S = inverse.directions
    atol = _tolerance()
    assert S.shape == (40, readings + steps)
    assert jnp.allclose(S.T @ covariance @ S, jnp.eye(readings + steps), atol=atol)
    assert jnp.allclose(inverse.products, covariance @ S, atol=atol)
    assert jnp.allclose(inverse.alpha, S @ (S.T @ y), atol=atol)
    assert jnp.allclose(inverse.residual, y - covariance @ inverse.alpha, atol=atol)


def test_readings_are_the_exact_gp_on_those_readings():
    """Without steps the result is the dense GP that saw only the pivots."""
    covariance, y, K_cross, prior = _gp()
    inverse = partial_inverse(psd_operator(covariance), y, readings=8)
    kept = jnp.flatnonzero(jnp.any(inverse.directions != 0, 1))
    assert kept.shape == (8,)
    mean, variance = _dense(
        covariance[jnp.ix_(kept, kept)], y[kept], K_cross[:, kept], prior
    )
    atol = _tolerance()
    assert jnp.allclose(predict_mean(inverse, K_cross), mean, atol=atol)
    assert jnp.allclose(predict_variance(inverse, K_cross, prior), variance, atol=atol)


def test_steps_are_conjugate_gradients():
    """Without readings the weights are the CG iterate."""
    covariance, y, _, _ = _gp()
    operator = psd_operator(covariance)
    solver = BayesCGSolver(max_steps=5, delay=1, rtol=0.0, atol=0.0)
    iterate, _ = bayes_cg(operator, y, solver=solver)
    inverse = partial_inverse(operator, y, steps=5)
    assert jnp.allclose(inverse.alpha, iterate.mean, atol=_tolerance())


def test_variance_shrinks_to_the_exact_one_from_above():
    """More directions never widen the variance, and all N finish it."""
    covariance, y, K_cross, prior = _gp()
    mean, variance = _dense(covariance, y, K_cross, prior)
    inverse = partial_inverse(psd_operator(covariance), y, readings=5)
    atol = _tolerance()
    wider = predict_variance(inverse, K_cross, prior)
    for _ in range(3):
        inverse = extend_partial_inverse(inverse, readings=5, steps=5)
        narrower = predict_variance(inverse, K_cross, prior)
        assert jnp.all(narrower <= wider + atol)
        assert jnp.all(narrower >= variance - atol)
        wider = narrower
    inverse = extend_partial_inverse(inverse, readings=10)
    assert jnp.allclose(predict_variance(inverse, K_cross, prior), variance, atol=atol)
    assert jnp.allclose(predict_mean(inverse, K_cross), mean, atol=atol)


@pytest.mark.parametrize("kind", ["readings", "steps"])
def test_extending_equals_not_having_stopped(kind):
    covariance, y, _, _ = _gp()
    operator = psd_operator(covariance)
    at_once = partial_inverse(operator, y, **{kind: 7})
    resumed = extend_partial_inverse(
        partial_inverse(operator, y, **{kind: 3}), **{kind: 4}
    )
    atol = _tolerance()
    assert jnp.allclose(resumed.directions, at_once.directions, atol=atol)
    assert jnp.allclose(resumed.alpha, at_once.alpha, atol=atol)


@pytest.mark.parametrize("kind", ["readings", "steps"])
def test_directions_past_the_end_change_nothing(kind):
    """Beyond N directions the columns are zero, not round-off noise."""
    covariance, y, K_cross, prior = _gp(num=8)
    operator = psd_operator(covariance)
    inverse = partial_inverse(operator, y, readings=8)
    longer = extend_partial_inverse(inverse, **{kind: 4})
    assert jnp.all(longer.directions[:, 8:] == 0)
    _, variance = _dense(covariance, y, K_cross, prior)
    assert jnp.allclose(
        predict_variance(longer, K_cross, prior), variance, atol=_tolerance()
    )


def test_zero_targets_give_zero_weights():
    """y = 0 leaves the steps nothing to follow, and no NaN."""
    covariance, y, _, _ = _gp(num=8)
    inverse = partial_inverse(psd_operator(covariance), 0 * y, readings=2, steps=2)
    assert jnp.all(inverse.alpha == 0)
    assert jnp.all(jnp.isfinite(inverse.directions))


def test_structured_and_matrix_free_operators_agree_with_dense():
    operator = random_kronecker_pd(jr.key(2), (3, 4))
    dense = operator.as_matrix()
    y = jr.normal(jr.key(3), (12,))
    expected = partial_inverse(psd_operator(dense), y, readings=3, steps=2)
    structured = partial_inverse(operator, y, readings=3, steps=2)
    by_column = partial_inverse(
        operator, y, readings=3, steps=2, column=lambda n: dense[:, n]
    )
    scale = jnp.max(jnp.abs(expected.alpha))
    atol = _tolerance() * scale
    assert jnp.allclose(structured.alpha, expected.alpha, atol=atol)
    assert jnp.allclose(by_column.alpha, expected.alpha, atol=atol)


def test_matrix_free_readings_never_apply_the_operator():
    """``diagonal`` and ``column`` are all that the readings look at."""
    covariance, y, _, _ = _gp(num=8)

    # one product with it would turn everything into NaN
    operator = lx.FunctionLinearOperator(
        lambda v: jnp.nan * v, jax.eval_shape(lambda: y), lx.positive_semidefinite_tag
    )
    inverse = partial_inverse(
        operator,
        y,
        readings=8,
        diagonal=jnp.diag(covariance),
        column=lambda n: covariance[:, n],
    )
    assert jnp.allclose(
        inverse.alpha, jnp.linalg.solve(covariance, y), atol=_tolerance()
    )


@pytest.mark.parametrize("extensions", [((0, 15), (45, 0)), ((10, 0), (50, 0))])
def test_ill_conditioned_float32_stays_conjugate(extensions):
    """Going on after a stop takes in no round-off as a new direction."""
    x = jnp.linspace(0.0, 10.0, 100, dtype=jnp.float32)
    distance = einx.subtract("i, j -> i j", x, x)
    # smooth kernel with little noise: cond ~ 1e7, near 1 / eps in float32
    covariance = jnp.exp(-0.5 * distance**2) + 1e-6 * jnp.eye(100, dtype=jnp.float32)
    operator = psd_operator(covariance)
    (first, more) = extensions
    inverse = partial_inverse(operator, jnp.sin(x), readings=first[0], steps=first[1])
    inverse = extend_partial_inverse(inverse, readings=more[0], steps=more[1])
    S = inverse.directions
    kept = jnp.any(S != 0, 0).astype(jnp.float32)
    # each entry is held below √ε = 3e-4 when stored; the products add round-off
    assert jnp.allclose(S.T @ inverse.products, jnp.diag(kept), atol=1e-2)


@pytest.mark.x64_only(reason="float64 operator with float32 targets")
def test_float32_targets_follow_the_operator():
    covariance, y, _, _ = _gp(num=8)
    operator = psd_operator(covariance)
    expected = partial_inverse(operator, y, readings=2, steps=2)
    mixed = partial_inverse(operator, y.astype(jnp.float32), readings=2, steps=2)
    assert mixed.alpha.dtype == jnp.float64
    # y is rounded to float32
    assert jnp.allclose(mixed.alpha, expected.alpha, atol=1e-5)


def test_jit_and_vmap():
    covariance, y, K_cross, _ = _gp(num=12)

    def predict(targets):
        inverse = partial_inverse(
            psd_operator(covariance), targets, readings=3, steps=2
        )
        return predict_mean(inverse, K_cross)

    batch = jnp.stack([y, 2 * y, y[::-1]])
    together = jax.jit(jax.vmap(predict))(batch)
    assert jnp.allclose(together[1], predict(batch[1]), atol=_tolerance())
    assert jnp.allclose(together[2], predict(batch[2]), atol=_tolerance())


@pytest.mark.x64_only(reason="central differences need float64")
def test_gradient_matches_central_differences():
    covariance, y, K_cross, prior = _gp(num=12)

    def loss(log_scale):
        operator = psd_operator(jnp.exp(log_scale) * covariance + 0.1 * jnp.eye(12))
        inverse = partial_inverse(operator, y, readings=3, steps=2)
        mean = predict_mean(inverse, K_cross)
        return jnp.sum(mean**2) + jnp.sum(predict_variance(inverse, K_cross, prior))

    step = 1e-5
    slope = (loss(step) - loss(-step)) / (2 * step)
    # truncation error of the central difference is O(step²) ~ 1e-10
    assert jnp.allclose(jax.grad(loss)(0.0), slope, rtol=1e-6)


@pytest.mark.x64_only(reason="float32 under x64")
def test_float32_stays_float32():
    covariance, y, K_cross, prior = (array.astype(jnp.float32) for array in _gp())
    inverse = partial_inverse(psd_operator(covariance), y, readings=3, steps=2)
    assert inverse.directions.dtype == jnp.float32
    assert predict_variance(inverse, K_cross, prior).dtype == jnp.float32


@pytest.mark.parametrize("counts", [(0, 0), (-1, 3), (3, -1)])
def test_bad_counts_raise(counts):
    covariance, y, _, _ = _gp(num=8)
    readings, steps = counts
    with pytest.raises(ValueError, match="positive number of directions"):
        partial_inverse(psd_operator(covariance), y, readings=readings, steps=steps)
