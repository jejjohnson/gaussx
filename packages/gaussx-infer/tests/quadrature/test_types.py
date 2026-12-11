"""Tests for GaussianState and PropagationResult types."""

import jax.numpy as jnp
import lineax as lx

from gaussx_infer._quadrature._types import GaussianState


class TestGaussianState:
    def test_is_pytree(self):
        """GaussianState should be a valid JAX PyTree."""
        import jax

        mean = jnp.ones(2)
        cov = lx.MatrixLinearOperator(jnp.eye(2))
        state = GaussianState(mean=mean, cov=cov)
        leaves, treedef = jax.tree.flatten(state)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jnp.allclose(rebuilt.mean, mean)
        assert jnp.allclose(rebuilt.cov.as_matrix(), jnp.eye(2))
