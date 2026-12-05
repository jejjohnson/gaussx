"""Gradients through preconditioned CG solves (gh-312).

A data-dependent preconditioner is built from the traced system operator, so
it carries a tangent; lineax's ``options`` used to reject it. The CG solution
does not depend on the preconditioner, so its gradient must match the dense
solve's.
"""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg


_X = jnp.linspace(0.0, 1.0, 30)


_Y = jnp.sin(6.0 * _X)


# Tight CG tolerances so the iterative gradient matches dense to 1e-5.
_TOL = {"rtol": 1e-10, "atol": 1e-10, "max_steps": 500}


def _kernel(lengthscale):
    d = einx.subtract("row, col -> row col", _X, _X)
    return jnp.exp(-0.5 * d**2 / lengthscale**2) + 0.1 * jnp.eye(_X.shape[0])


def _op(lengthscale):
    return lx.MatrixLinearOperator(_kernel(lengthscale), lx.positive_semidefinite_tag)


@pytest.mark.slow
def test_gaussian_log_prob_grad_with_preconditioned_cg():
    def log_prob(lengthscale, solver):
        return gaussx_infer.gaussian_log_prob(
            jnp.zeros(_X.shape[0]), _op(lengthscale), _Y, solver=solver
        )

    # The logdet is stochastic for CG, so compare against the same strategy's
    # logdet paired with a dense solve: only the solve's gradient is at issue.
    # The default lanczos_order=30 = n exhausts the Krylov space of this
    # low-rank-ish Gram; its gradient used to be NaN there (gh-520).
    pcg = gaussx_linalg.PreconditionedCGSolver(preconditioner_rank=5, shift=0.1, **_TOL)
    composed = gaussx_linalg.ComposedSolver(
        solve_strategy=gaussx_linalg.DenseSolver(), logdet_strategy=pcg
    )
    grad = jax.grad(log_prob)(0.3, pcg)
    assert jnp.isfinite(grad)
    assert jnp.allclose(grad, jax.grad(log_prob)(0.3, composed), rtol=1e-5)
