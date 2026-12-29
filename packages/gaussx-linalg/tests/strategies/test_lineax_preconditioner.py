"""`LineaxSolver` hands its preconditioner to CG, GMRES and BiCGStab (gh-1039).

The system is one implicit time step of advection and diffusion, which is not
symmetric; its diffusion part, which is, preconditions it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import (
    JacobiPreconditioner,
    LineaxSolver,
    OperatorPreconditioner,
    linear_solve,
    linear_solve_with_info,
)
from gaussx_linalg._testing import tree_allclose


_SIZE = 60


def _tolerance() -> float:
    return 1e-8 if jnp.zeros(()).dtype == jnp.float64 else 1e-3


def _diffusion():
    eye = jnp.eye(_SIZE)
    laplacian = 2 * eye - jnp.eye(_SIZE, k=1) - jnp.eye(_SIZE, k=-1)
    return eye + 20 * laplacian


def _step(speed):
    """I + diffusion + advection with the current ``speed``."""
    return _diffusion() + speed * (jnp.eye(_SIZE) - jnp.eye(_SIZE, k=-1))


def _preconditioner():
    inverse = jnp.linalg.inv(_diffusion())
    return OperatorPreconditioner(lambda v: inverse @ v)


def _solver(name):
    tolerance = _tolerance()
    return {
        "gmres": lx.GMRES(tolerance, tolerance, restart=20, max_steps=400),
        "bicgstab": lx.BiCGStab(tolerance, tolerance, max_steps=400),
        "cg": lx.CG(tolerance, tolerance, max_steps=400),
    }[name]


def _system(name, speed=0.5):
    if name == "cg":
        return lx.MatrixLinearOperator(
            _diffusion() + speed * jnp.eye(_SIZE), lx.positive_semidefinite_tag
        )
    return lx.MatrixLinearOperator(_step(speed))


@pytest.mark.parametrize("name", ["gmres", "bicgstab", "cg"])
def test_fewer_steps_and_the_same_solution(name):
    system = _system(name)
    rhs = jr.normal(jr.key(0), (_SIZE,))
    exact = jnp.linalg.solve(system.matrix, rhs)
    plain = linear_solve_with_info(system, rhs, solver=_solver(name))
    ahead = linear_solve_with_info(
        system, rhs, solver=_solver(name), preconditioner=_preconditioner()
    )
    assert ahead[1].iterations < plain[1].iterations
    assert ahead[1].converged
    assert tree_allclose(ahead[0], exact, rtol=30 * _tolerance())
    # the residual is the one of A x = b, not of M⁻¹ A x = M⁻¹ b
    residual = jnp.linalg.norm(system.mv(ahead[0]) - rhs)
    assert jnp.allclose(ahead[1].residual_norm, residual, atol=10 * _tolerance())


@pytest.mark.parametrize(
    "name",
    [
        "gmres",
        pytest.param(
            "bicgstab",
            marks=pytest.mark.x64_only(
                reason="lineax's BiCGStab calls a float32 residual near its "
                "rounding a breakdown, with and without a preconditioner"
            ),
        ),
    ],
)
def test_the_gradient_uses_the_transposed_system(name):
    rhs = jr.normal(jr.key(0), (_SIZE,))
    weights = jr.normal(jr.key(1), (_SIZE,))

    def loss(speed, use):
        system = _system(name, speed)
        if not use:
            return weights @ jnp.linalg.solve(system.matrix, rhs)
        return weights @ linear_solve(
            system, rhs, solver=_solver(name), preconditioner=_preconditioner()
        )

    speeds = jnp.array([0.3, 0.8])
    slopes = jax.jit(jax.vmap(jax.grad(lambda s: loss(s, True))))(speeds)
    exact = jax.vmap(jax.grad(lambda s: loss(s, False)))(speeds)
    assert tree_allclose(slopes, exact, rtol=30 * _tolerance())


def test_a_nonsymmetric_preconditioner_is_transposed_for_the_adjoint():
    rhs, weights = jr.normal(jr.key(0), (2, _SIZE))
    lower = jnp.linalg.inv(jnp.tril(_step(0.5)))
    preconditioner = OperatorPreconditioner(lx.MatrixLinearOperator(lower))

    def loss(speed):
        return weights @ linear_solve(
            _system("gmres", speed),
            rhs,
            solver=_solver("gmres"),
            preconditioner=preconditioner,
        )

    exact = jax.grad(lambda s: weights @ jnp.linalg.solve(_step(s), rhs))(0.5)
    assert jnp.allclose(jax.grad(loss)(0.5), exact, rtol=30 * _tolerance())


def test_a_solver_that_reads_none_refuses_one():
    preconditioner = JacobiPreconditioner(jnp.ones(_SIZE))
    with pytest.raises(ValueError, match=r"LU\) takes no preconditioner"):
        LineaxSolver(lx.LU(), preconditioner)
    with pytest.raises(ValueError, match=r"LU\) takes no preconditioner"):
        LineaxSolver(lx.LU()).with_preconditioner(preconditioner)
    carrying = LineaxSolver(_solver("gmres"), preconditioner)
    with pytest.raises(ValueError, match="JacobiPreconditioner"):
        carrying.with_preconditioner(preconditioner)
