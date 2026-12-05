"""Tests for ComposedSolver strategy."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import lineax as lx

from gaussx_infer._gaussians import gaussian_entropy, gaussian_log_prob
from gaussx_linalg._strategies import ComposedSolver, DenseSolver
from gaussx_linalg._testing import tree_allclose


def test_gaussian_log_prob_end_to_end(getkey):
    """gaussian_log_prob through ComposedSolver matches DenseSolver."""
    n = 4
    A = jr.normal(getkey(), (n, n))
    M = A @ A.T + n * jnp.eye(n)
    op = lx.MatrixLinearOperator(M, lx.positive_semidefinite_tag)
    mu = jnp.zeros(n)
    x = jr.normal(getkey(), (n,))

    dense = DenseSolver()
    composed = ComposedSolver(solve_strategy=dense, logdet_strategy=dense)

    lp_ref = gaussian_log_prob(mu, op, x, solver=dense)
    lp_composed = gaussian_log_prob(mu, op, x, solver=composed)
    assert tree_allclose(lp_composed, lp_ref, rtol=1e-5)


def test_gaussian_entropy_end_to_end(getkey):
    """gaussian_entropy through ComposedSolver matches DenseSolver."""
    n = 4
    A = jr.normal(getkey(), (n, n))
    M = A @ A.T + n * jnp.eye(n)
    op = lx.MatrixLinearOperator(M, lx.positive_semidefinite_tag)

    dense = DenseSolver()
    composed = ComposedSolver(solve_strategy=dense, logdet_strategy=dense)

    h_ref = gaussian_entropy(op, solver=dense)
    h_composed = gaussian_entropy(op, solver=composed)
    assert tree_allclose(h_composed, h_ref, rtol=1e-5)
