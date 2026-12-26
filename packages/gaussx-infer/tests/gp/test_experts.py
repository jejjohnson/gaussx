"""Tests for combining the predictions of GP experts."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from gaussx_infer import combine_experts, nested_experts
from gaussx_infer._einx import einsum, rearrange, reduce


PRIOR = 2.0
RULES = ["product", "average", "committee", "robust_committee"]


def _kernel(a, b):
    scaled = jnp.sqrt(3.0) * jnp.abs(einx.subtract("i, j -> i j", a, b))
    return PRIOR * (1 + scaled) * jnp.exp(-scaled)


def _experts(num=30, parts=3, noise=0.3):
    """A 1-D GP cut into parts: every expert's prediction, and the full one."""
    x = jnp.sort(jr.uniform(jr.key(0), (num,), maxval=6.0))
    x_test = jnp.linspace(0.3, 5.7, 7)
    y = jnp.sin(x) + jnp.sqrt(noise) * jr.normal(jr.key(1), (num,))
    covariance = _kernel(x, x) + noise * jnp.eye(num)
    cross = _kernel(x_test, x)
    # expert j: weights on its own readings, zero elsewhere (J, Nt, N)
    size = num // parts
    weights = []
    for j in range(parts):
        own = slice(j * size, (j + 1) * size)
        solved = jnp.linalg.solve(covariance[own, own], cross[:, own].T).T
        weights.append(jnp.zeros((7, num)).at[:, own].set(solved))
    weights = jnp.stack(weights)
    means = weights @ y
    c = einsum(weights, cross, "j t n, t n -> j t")
    M = einsum(weights, covariance, weights, "j t a, a b, k t b -> t j k")
    full = jnp.linalg.solve(covariance, cross.T).T
    exact = full @ y, PRIOR - einsum(full, cross, "t n, t n -> t")
    return means, PRIOR - c, M, c, exact


def _tolerance(factor=1e3):
    # the systems have a condition number of about 1e2
    return factor * jnp.finfo(jnp.zeros(()).dtype).eps


def test_votes_match_the_formulas():
    """Each rule against its votes and prior term, written out."""
    means, variances = jnp.array([[1.0], [3.0]]), jnp.array([[0.5], [1.0]])
    gained = 0.5 * jnp.log(PRIOR / variances)
    expected = {
        "product": (jnp.ones((2, 1)), 0.0),
        "average": (jnp.full((2, 1), 0.5), 0.0),
        "committee": (jnp.ones((2, 1)), -1 / PRIOR),
        "robust_committee": (gained, float(1 - gained.sum()) / PRIOR),
    }
    for rule, (votes, prior_term) in expected.items():
        precision = float((votes / variances).sum()) + prior_term
        mean, variance = combine_experts(means, variances, PRIOR, rule=rule)
        assert jnp.allclose(variance, 1 / precision, atol=_tolerance())
        assert jnp.allclose(
            mean, (votes * means / variances).sum() / precision, atol=_tolerance()
        )


@pytest.mark.parametrize("rule", ["average", "committee", "robust_committee"])
def test_experts_that_know_nothing_give_the_prior(rule):
    mean, variance = combine_experts(
        jnp.zeros((5, 3)), jnp.full((5, 3), PRIOR), PRIOR, rule=rule
    )
    assert jnp.allclose(mean, 0.0)
    assert jnp.allclose(variance, PRIOR, atol=_tolerance())


@pytest.mark.parametrize("rule", ["product", "average", "committee"])
def test_one_expert_is_left_alone(rule):
    means, variances, *_ = _experts(parts=1)
    mean, variance = combine_experts(means, variances, PRIOR, rule=rule)
    assert jnp.allclose(mean, means[0], atol=_tolerance())
    assert jnp.allclose(variance, variances[0], atol=_tolerance())


def test_committee_is_exact_for_independent_readings_of_one_value():
    """One noisy reading of f per expert is where the committee's assumption holds."""
    noise, y = 0.5, jnp.array([[1.0], [2.0], [4.0]])
    gain = PRIOR / (PRIOR + noise)
    variances = jnp.full((3, 1), PRIOR * (1 - gain))
    mean, variance = combine_experts(gain * y, variances, PRIOR, rule="committee")
    exact = 1 / (1 / PRIOR + 3 / noise)
    assert jnp.allclose(variance, exact, atol=_tolerance())
    assert jnp.allclose(mean, exact * y.sum() / noise, atol=_tolerance())


def test_a_variance_above_the_prior_gets_no_vote():
    mean, variance = combine_experts(
        jnp.array([[1.0], [9.0]]), jnp.array([[1.0], [PRIOR * 1.01]]), PRIOR
    )
    alone = combine_experts(jnp.array([[1.0]]), jnp.array([[1.0]]), PRIOR)
    assert jnp.allclose(mean, alone[0], atol=_tolerance())
    assert jnp.allclose(variance, alone[1], atol=_tolerance())


def test_unknown_rule_raises():
    with pytest.raises(ValueError, match="rule must be"):
        combine_experts(jnp.zeros((2, 1)), jnp.ones((2, 1)), 1.0, rule="vote")


def test_nested_is_the_posterior_given_the_means():
    """Against a dense conditional at each input, and between its two bounds."""
    means, variances, M, c, exact = _experts()
    mean, variance = nested_experts(means, M, c, PRIOR)
    for t in range(means.shape[1]):
        votes = jnp.linalg.solve(M[t], c[:, t])
        assert jnp.allclose(mean[t], votes @ means[:, t], atol=_tolerance(1e4))
        assert jnp.allclose(variance[t], PRIOR - votes @ c[:, t], atol=_tolerance(1e4))
    assert jnp.all(variance >= exact[1] - _tolerance())
    assert jnp.all(variance <= reduce(variances, "j t -> t", "min") + _tolerance())


def test_nested_with_one_reading_each_is_exact():
    means, _, M, c, exact = _experts(num=8, parts=8)
    mean, variance = nested_experts(means, M, c, PRIOR)
    assert jnp.allclose(mean, exact[0], atol=_tolerance(1e4))
    assert jnp.allclose(variance, exact[1], atol=_tolerance(1e4))


def test_nested_ignores_an_expert_that_knows_nothing():
    """A zero row leaves the answer and its gradient alone, without a NaN."""
    means, _, M, c, _ = _experts()
    padded = jnp.zeros((M.shape[0], 4, 4)).at[:, :3, :3].set(M)
    extra = jnp.zeros((1, means.shape[1]))
    args = jnp.concatenate([means, extra]), padded, jnp.concatenate([c, extra])
    for got, want in zip(
        nested_experts(*args, PRIOR), nested_experts(means, M, c, PRIOR), strict=True
    ):
        assert jnp.allclose(got, want, atol=_tolerance())
    slope = jax.grad(lambda M: nested_experts(args[0], M, args[2], PRIOR)[1].sum())(
        padded
    )
    assert jnp.all(jnp.isfinite(slope))


def test_nested_far_from_every_reading_gives_the_prior():
    """Products that underflow in float32 used to leave a matrix that is not PD."""
    size = jnp.array([1e-18, 1e-19, 3e-19], dtype=jnp.float32)
    M = einx.multiply("j, k -> j k", size, size) * (0.5 + 0.5 * jnp.eye(3))
    M = rearrange(M.astype(jnp.float32), "j k -> 1 j k")
    means = rearrange(size, "j -> j 1")
    c = rearrange(jnp.diag(M[0]), "j -> j 1")
    mean, variance = nested_experts(means, M, c, PRIOR)
    assert jnp.allclose(mean, 0.0, atol=1e-6)
    assert jnp.allclose(variance, PRIOR)


@pytest.mark.parametrize("rule", RULES)
def test_jit_and_gradient(rule):
    means, variances, *_ = _experts()

    def total(v):
        mean, variance = combine_experts(means, v, PRIOR, rule=rule)
        return mean.sum() + variance.sum()

    slope = jax.jit(jax.grad(total))(variances)
    step = 1e-3 if variances.dtype == jnp.float64 else 1e-2
    bumped = variances.at[1, 2].add(step), variances.at[1, 2].add(-step)
    difference = (total(bumped[0]) - total(bumped[1])) / (2 * step)
    # central differences: O(step²) plus round-off / step
    assert jnp.allclose(slope[1, 2], difference, rtol=2e-2, atol=1e-3)


def test_robust_votes_survive_a_ratio_beyond_float32():
    """The prior over the variance overflows in float32, its logarithm does not."""
    one = jnp.ones((1, 1), jnp.float32)
    mean, variance = combine_experts(
        one, 1e-20 * one, jnp.float32(1e20), rule="robust_committee"
    )
    # one expert with 20 log 10 nats, and a prior that adds nothing here
    assert jnp.allclose(mean, 1.0, rtol=1e-6)
    assert jnp.allclose(1e20 * variance, 1 / (20 * jnp.log(10.0)), rtol=1e-5)


@pytest.mark.parametrize("rule", RULES)
def test_a_precise_expert_with_a_large_mean_stays_finite(rule):
    """The precision fits in float32, the precision times the mean does not."""
    one = jnp.ones((1, 1), jnp.float32)
    mean, _ = combine_experts(1e4 * one, 1e-35 * one, jnp.float32(1.0), rule=rule)
    assert jnp.allclose(mean, 1e4, rtol=1e-5)
