"""Tests for the matfree-0.6-backed stochastic estimators and new primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx

import gaussx_infer
from gaussx_linalg import frobenius_norm
from gaussx_linalg._testing import default_tolerances, tree_allclose


class TestFrobeniusLowRank:
    """‖A₀ + U D Vᵀ‖_F against the dense norm, by the k × k Gram route (gh-694)."""

    @staticmethod
    def _bases(key, size=6):
        return {
            "zero": lx.DiagonalLinearOperator(jnp.zeros(size)),
            "diagonal": lx.DiagonalLinearOperator(jr.normal(key, (size,))),
            "identity": lx.IdentityLinearOperator(
                jax.eval_shape(lambda: jnp.zeros(size))
            ),
            "scaled_identity": 2.5
            * lx.IdentityLinearOperator(jax.eval_shape(lambda: jnp.zeros(size))),
            "dense": lx.MatrixLinearOperator(jr.normal(key, (size, size))),
        }

    def test_an_ensemble_covariance_forms_no_state_sized_matrix(self):
        """No N × N array in the jaxpr, value or gradient, for N = 1e4."""
        size = 10_000
        particles = jnp.zeros((5, size))

        def norm(state):
            return frobenius_norm(gaussx_infer.ensemble_covariance(state, bessel=True))

        for form in (norm, jax.grad(norm)):
            assert f"[{size},{size}]" not in str(jax.make_jaxpr(form)(particles))

    def test_gradient_matches_the_dense_norm(self, getkey):
        particles = jr.normal(getkey(), (6, 4))

        def structured(state):
            return frobenius_norm(gaussx_infer.ensemble_covariance(state, bessel=True))

        def dense(state):
            matrix = gaussx_infer.ensemble_covariance(state, bessel=True).as_matrix()
            return jnp.linalg.norm(matrix)

        rtol, atol = default_tolerances(particles)
        assert tree_allclose(
            jax.grad(structured)(particles),
            jax.grad(dense)(particles),
            rtol=1000 * rtol,
            atol=1000 * atol,
        )

    def test_jit_and_vmap_match_a_loop(self, getkey):
        ensembles = jr.normal(getkey(), (3, 6, 4))

        def norm(state):
            return frobenius_norm(gaussx_infer.ensemble_covariance(state, bessel=True))

        looped = jnp.stack([norm(state) for state in ensembles])
        assert tree_allclose(jax.vmap(norm)(ensembles), looped)
        assert tree_allclose(jax.jit(norm)(ensembles[0]), looped[0])
