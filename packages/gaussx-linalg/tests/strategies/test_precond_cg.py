"""Tests for PreconditionedCGSolver strategy."""

from __future__ import annotations

import einx
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import NystromPreconditioner, PartialCholeskyPreconditioner
from gaussx_linalg._strategies import PreconditionedCGSolver, SLQLogdet
from gaussx_linalg._testing import (
    dense_logdet,
    random_pd_matrix,
    random_pd_operator,
    tree_allclose,
)


# Stochastic logdet tests bound |est − exact| by the estimator's own standard
# error (gh-409, as gh-303 did for test_slq_logdet.py): the matrix and the
# probes are pinned, the strategy's logdet is checked to be that SLQ estimate,
# and lanczos_order >= n makes the quadrature exact, so there is no Lanczos
# bias term. Over 1000 random matrices |err| / SEM peaked at 3.4 (gh-303).
K_SEM = 5.0


@pytest.mark.slow
def test_solve_psd_no_precond(getkey):
    """Without preconditioning (rank=0), should still solve correctly."""
    solver = PreconditionedCGSolver(preconditioner_rank=0, rtol=1e-8, atol=1e-8)
    mat = random_pd_matrix(getkey(), 5)
    op = lx.MatrixLinearOperator(mat, lx.positive_semidefinite_tag)
    v = jr.normal(getkey(), (5,))
    expected = jnp.linalg.solve(mat, v)
    assert tree_allclose(solver.solve(op, v), expected, rtol=1e-4)


@pytest.mark.slow
def test_solve_psd_with_precond(getkey):
    """The preconditioned branch should still converge to the correct solve."""
    solver = PreconditionedCGSolver(
        preconditioner_rank=3,
        rtol=1e-8,
        atol=1e-8,
        max_steps=2000,
    )
    mat = random_pd_matrix(getkey(), 6)
    op = lx.MatrixLinearOperator(mat, lx.positive_semidefinite_tag)
    v = jr.normal(getkey(), (6,))
    expected = jnp.linalg.solve(mat, v)
    assert tree_allclose(solver.solve(op, v), expected, rtol=1e-4)


@pytest.mark.slow
def test_logdet_psd():
    """Stochastic logdet is within K_SEM standard errors of the exact one."""
    solver = PreconditionedCGSolver(num_probes=50, lanczos_order=20)
    op = random_pd_operator(jr.key(0), 15)
    # PreconditionedCGSolver.logdet with no key is SLQ seeded from its seed.
    est, sem = SLQLogdet(num_probes=50, lanczos_order=20).logdet_and_error(op)
    assert tree_allclose(solver.logdet(op), est)
    assert jnp.abs(est - dense_logdet(op)) <= K_SEM * sem


@pytest.mark.slow
def test_logdet_respects_explicit_key(getkey):
    """Passing different keys should change the stochastic estimate."""
    solver = PreconditionedCGSolver(seed=42, num_probes=5, lanczos_order=8)
    mat = random_pd_matrix(getkey(), 20)
    op = lx.MatrixLinearOperator(mat, lx.positive_semidefinite_tag)

    ld1 = solver.logdet(op, key=jr.PRNGKey(1))
    ld2 = solver.logdet(op, key=jr.PRNGKey(2))
    assert not tree_allclose(ld1, ld2)


def _rbf_system():
    """The #345 reproduction: an RBF kernel on 200 points plus 1e-2 noise."""
    n, noise = 200, 1e-2
    x = jnp.sort(jr.uniform(jr.key(0), (n,)) * 10)
    kernel = jnp.exp(-0.5 * einx.subtract("i, j -> i j", x, x) ** 2)
    return kernel, noise


@pytest.mark.slow
def test_full_rank_preconditioner_is_exactly_the_inverse():
    # #345: the noise was counted twice, giving inv(K + 2σ²I) at full rank.
    kernel, noise = _rbf_system()
    n = kernel.shape[0]
    psd = lx.positive_semidefinite_tag
    system = kernel + noise * jnp.eye(n)
    expected = jnp.linalg.inv(system)

    lazy = PartialCholeskyPreconditioner(rank=n, shift=noise).as_operator(
        lx.MatrixLinearOperator(system, psd)
    )
    built = PartialCholeskyPreconditioner.from_operator(
        lx.MatrixLinearOperator(kernel, psd), rank=n, shift=noise
    ).as_operator()

    assert lazy is not None
    for pre in (lazy, built):
        P = pre.as_matrix()
        assert float(jnp.max(jnp.abs(P - expected)) / jnp.max(jnp.abs(P))) < 1e-10


@pytest.mark.slow
@pytest.mark.parametrize("built", [False, True])
def test_rank_20_preconditioner_takes_few_cg_steps(built):
    # #345 measured 19 steps here with the double-counted noise; 4 without.
    kernel, noise = _rbf_system()
    n = kernel.shape[0]
    psd = lx.positive_semidefinite_tag
    system = lx.MatrixLinearOperator(kernel + noise * jnp.eye(n), psd)
    if built:
        pre = PartialCholeskyPreconditioner.from_operator(
            lx.MatrixLinearOperator(kernel, psd), rank=20, shift=noise
        ).as_operator()
    else:
        pre = PartialCholeskyPreconditioner(rank=20, shift=noise).as_operator(system)
    b = jr.normal(jr.key(1), (n,))
    sol = lx.linear_solve(
        system,
        b,
        lx.CG(rtol=1e-8, atol=1e-8, max_steps=5000),
        options={"preconditioner": pre},
        throw=False,
    )
    assert int(sol.stats["num_steps"]) <= 6


@pytest.mark.slow
def test_solver_uses_a_prebuilt_preconditioner():
    kernel, noise = _rbf_system()
    n = kernel.shape[0]
    psd = lx.positive_semidefinite_tag
    system = kernel + noise * jnp.eye(n)
    pre = PartialCholeskyPreconditioner.from_operator(
        lx.MatrixLinearOperator(kernel, psd), rank=20, shift=noise
    )
    solver = PreconditionedCGSolver(preconditioner=pre, rtol=1e-10, atol=1e-10)
    b = jr.normal(jr.key(2), (n,))
    x = solver.solve(lx.MatrixLinearOperator(system, psd), b)
    assert tree_allclose(x, jnp.linalg.solve(system, b), rtol=1e-6)


@pytest.mark.slow
def test_solver_uses_a_prebuilt_nystrom_preconditioner():
    # Built on K with shift σ², passed to the solver of K + σ²I (#345).
    kernel, noise = _rbf_system()
    n = kernel.shape[0]
    psd = lx.positive_semidefinite_tag
    system = kernel + noise * jnp.eye(n)
    pre = NystromPreconditioner.from_operator(
        lx.MatrixLinearOperator(kernel, psd), rank=30, shift=noise, key=jr.key(0)
    )
    solver = PreconditionedCGSolver(preconditioner=pre, rtol=1e-10, atol=1e-10)
    b = jr.normal(jr.key(2), (n,))
    x = solver.solve(lx.MatrixLinearOperator(system, psd), b)
    assert tree_allclose(x, jnp.linalg.solve(system, b), rtol=1e-6)
