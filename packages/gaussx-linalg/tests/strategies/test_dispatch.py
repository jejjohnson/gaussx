"""Tests for solver dispatch: recipes/sugar accept solver= parameter."""

from __future__ import annotations

import jax.random as jr

from gaussx_linalg._strategies import DenseSolver
from gaussx_linalg._testing import random_pd_operator, tree_allclose


# ── Sugar: gaussian_log_prob ───────────────────────────────────────


def test_quadratic_form_with_solver(getkey):
    """quadratic_form(solver=DenseSolver()) should match default."""
    from gaussx_linalg._linalg._quadratic import quadratic_form

    op = random_pd_operator(getkey(), 5, jitter=5)
    x = jr.normal(getkey(), (5,))
    ref = quadratic_form(op, x)
    got = quadratic_form(op, x, solver=DenseSolver())
    assert tree_allclose(got, ref)


# ── Sugar: log_marginal_likelihood ─────────────────────────────────


# ── Recipes: natural params ────────────────────────────────────────


# ── Recipes: Kalman filter ─────────────────────────────────────────
