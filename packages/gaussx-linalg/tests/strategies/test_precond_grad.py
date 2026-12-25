"""Gradients through preconditioned CG solves (gh-312).

A data-dependent preconditioner is built from the traced system operator, so
it carries a tangent; lineax's ``options`` used to reject it. The CG solution
does not depend on the preconditioner, so its gradient must match the dense
solve's.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg


_X = jnp.linspace(0.0, 1.0, 30)
_Y = jnp.sin(6.0 * _X)
# Tight CG tolerances so the iterative gradient matches dense to 1e-5.
_TOL = {"rtol": 1e-10, "atol": 1e-10, "max_steps": 500}


def _kernel(lengthscale):
    d = _X[:, None] - _X[None, :]
    return jnp.exp(-0.5 * d**2 / lengthscale**2) + 0.1 * jnp.eye(_X.shape[0])


def _op(lengthscale):
    return lx.MatrixLinearOperator(_kernel(lengthscale), lx.positive_semidefinite_tag)


def _strategies():
    return {
        "jacobi": lambda op: gaussx_linalg.CGSolver(
            preconditioner=gaussx_linalg.JacobiPreconditioner(), **_TOL
        ),
        "partial_cholesky": lambda op: gaussx_linalg.CGSolver(
            preconditioner=gaussx_linalg.PartialCholeskyPreconditioner(
                rank=5, shift=0.1
            ),
            **_TOL,
        ),
        "preconditioned_cg": lambda op: gaussx_linalg.PreconditionedCGSolver(
            preconditioner_rank=5, shift=0.1, **_TOL
        ),
        # Built inside the differentiated function, from the traced operator.
        "nystrom": lambda op: gaussx_linalg.CGSolver(
            preconditioner=gaussx_linalg.NystromPreconditioner.from_operator(
                lx.MatrixLinearOperator(
                    op.as_matrix() - 0.1 * jnp.eye(op.in_size()),
                    lx.positive_semidefinite_tag,
                ),
                rank=5,
                shift=0.1,
                key=jr.key(0),
            ),
            **_TOL,
        ),
    }


@pytest.mark.parametrize("name", list(_strategies()))
@pytest.mark.parametrize("jit", [pytest.param(False, marks=pytest.mark.slow), True])
def test_grad_wrt_hyperparameter_matches_dense(name, jit):
    make = _strategies()[name]

    def loss(lengthscale, iterative):
        op = _op(lengthscale)
        strategy = make(op) if iterative else gaussx_linalg.DenseSolver()
        return _Y @ strategy.solve(op, _Y)

    grad = jax.grad(loss)
    if jit:
        grad = jax.jit(grad, static_argnums=1)
    expected = grad(0.3, False)
    assert jnp.allclose(grad(0.3, True), expected, rtol=1e-5)


@pytest.mark.parametrize("name", list(_strategies()))
def test_grad_wrt_rhs_matches_dense(name):
    op = _op(0.3)
    strategy = _strategies()[name](op)

    def loss(b, s):
        return jnp.sum(s.solve(op, b) ** 2)

    expected = jax.grad(loss)(_Y, gaussx_linalg.DenseSolver())
    assert jnp.allclose(jax.grad(loss)(_Y, strategy), expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize(
    "preconditioner",
    [
        gaussx_linalg.PartialCholeskyPreconditioner(rank=5, shift=0.1),
        gaussx_linalg.PartialCholeskyPreconditioner(
            rank=5, shift=jnp.linspace(0.05, 0.1, _X.shape[0])
        ),
    ],
    ids=["scalar-shift", "vector-shift"],
)
def test_solve_gradient_does_not_differentiate_the_build(preconditioner):
    # gh-1007: the gradient was stopped on M⁻¹ after its build, so the pivoting
    # loop was differentiated and its tangents thrown away. The build runs one
    # loop over the pivots; its tangent would be a second scan of that length.
    solver = gaussx_linalg.CGSolver(preconditioner=preconditioner, **_TOL)

    def scans(function):
        # without jit, where nothing removes an unused result
        return str(jax.make_jaxpr(function)(0.3)).count("length=5")

    def loss(lengthscale):
        return _Y @ solver.solve(_op(lengthscale), _Y)

    assert scans(loss) == 1
    assert scans(jax.grad(loss)) == 1


@pytest.mark.parametrize("per_point", [False, True], ids=["scalar", "vector"])
def test_preconditioner_logdet_gradient_matches_differences(per_point):
    # gh-1007: log det M is differentiated through the k pivot columns only.
    # M = K_:,S (K_SS)⁻¹ K_S,: + diag(d) with the pivots S held fixed.
    shift = jnp.linspace(0.05, 0.1, _X.shape[0]) if per_point else jnp.asarray(0.1)
    noise = shift * jnp.ones(_X.shape[0])
    # uneven, so that no two pivots tie and a small step cannot swap them
    x = _X**1.3

    def system(lengthscale):
        gaps = x[:, None] - x[None, :]
        return jnp.exp(-jnp.abs(gaps) / lengthscale) + jnp.diag(noise)

    preconditioner = gaussx_linalg.PartialCholeskyPreconditioner(rank=5, shift=shift)

    def ours(lengthscale):
        op = lx.MatrixLinearOperator(system(lengthscale), lx.positive_semidefinite_tag)
        return preconditioner.logdet(op)

    # central differences, whose error is O(ε²) = 1e-8 relative to the slope
    step = 1e-4
    expected = (ours(0.31 + step) - ours(0.31 - step)) / (2 * step)
    assert jnp.allclose(jax.grad(ours)(0.31), expected, rtol=1e-5)
