"""Tests for the moment-matched Gaussian quantiles of an ensemble."""

import einx
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

import gaussx_infer


LEVELS = jnp.array([0.025, 0.1, 0.5, 0.9, 0.975])


def _eps() -> float:
    return float(jnp.finfo(jnp.result_type(float)).eps)


class TestGaussianApprox:
    def test_single_component_is_exact(self):
        means, stds = jnp.array([[1.5], [-0.5]]), jnp.array([[0.7], [2.0]])
        x = gaussx_infer.mixture_quantile_gaussian_approx(means, stds, LEVELS)
        expected = einx.add(
            "b 1, b q -> b q",
            means,
            einx.multiply("b 1, q -> b q", stds, norm.ppf(LEVELS)),
        )
        assert x.shape == (2, 5)
        np.testing.assert_allclose(x, expected, rtol=10 * _eps(), atol=10 * _eps())

    def test_moments_match_mixture(self):
        """Mean and variance are the mixture's first two moments."""
        means = jnp.array([[-1.0, 1.0, 3.0]])
        stds = jnp.array([[0.5, 1.0, 2.0]])
        mu = float(jnp.mean(means))
        var = float(jnp.mean(stds**2 + means**2)) - mu**2
        x = gaussx_infer.mixture_quantile_gaussian_approx(
            means, stds, jnp.array([0.5, norm.cdf(1.0)])
        )
        np.testing.assert_allclose(x[0], [mu, mu + np.sqrt(var)], rtol=1e-5)


class TestReviewEdgeCases:
    def test_gaussian_approx_promotes_low_precision_inputs(self):
        x = gaussx_infer.mixture_quantile_gaussian_approx(
            jnp.array([[300.0]], jnp.float16),
            jnp.array([[300.0]], jnp.float16),
            jnp.array([0.5], jnp.float32),
        )
        assert jnp.isfinite(x).all()
        np.testing.assert_allclose(x, [[300.0]], rtol=1e-3)


def test_gaussian_approx_scale_does_not_overflow():
    # gh-121 review: stds**2 overflows float32 at 1e30; the rescaled norm
    # keeps the single-component quantiles exact.
    x = gaussx_infer.mixture_quantile_gaussian_approx(
        jnp.array([[0.0]], dtype=jnp.float32),
        jnp.array([[1e30]], dtype=jnp.float32),
        jnp.array([0.5, 0.8413447], dtype=jnp.float32),
    )
    assert jnp.all(jnp.isfinite(x))
    assert jnp.allclose(x[0], jnp.array([0.0, 1e30]), rtol=1e-5)
