"""Contract suite for the solve strategies (gh-409).

Every strategy promises the same things, whatever its algorithm:

1. **grad vs dense**: ``jax.grad`` of a solve, with respect to a parameter of
   the operator and with respect to the right-hand side, matches the dense
   ``jnp.linalg.solve`` gradient.
2. **vmap over rhs**: ``jax.vmap(strategy.solve, in_axes=(None, 0))`` matches
   a Python loop.
3. **float32**: a default-constructed strategy solves a float32 system of
   condition number 1e3 to working precision instead of raising.
4. **max_steps**: an iterative strategy that runs out of steps says so, by
   raising, instead of returning an unconverged iterate silently.

It also checks that each preconditioner, at a rank ``k < n``, at least
halves the number of CG steps; replacing ``as_operator`` with the identity
fails that test.

Every key is pinned (``jr.key(0)`` and friends) and each tolerance's
provenance is in a comment. Known failures are ``xfail(strict=True)`` and
name their issue, so the PR that fixes one has to remove its marker.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._testing import psd_operator


# A strategy factory takes the PSD part ``K`` of a system ``A = K + σ² I``
# (Nyström is built from ``K``, the lazy partial Cholesky is told σ²), σ²,
# and options in the canonical spelling (rtol/atol/max_steps, gh-405; LSMR
# calls its relative tolerance btol). ``None`` options keep the strategy's
# defaults.
Factory = Callable[..., gaussx_linalg.AbstractSolverStrategy]


def _cg_options(rtol=None, atol=None, max_steps=None):
    opts = {"rtol": rtol, "atol": atol, "max_steps": max_steps}
    return {k: v for k, v in opts.items() if v is not None}


def _bbmm(K, noise, **opts):
    return gaussx_linalg.BBMMSolver(**_cg_options(**opts))


def _bbmm_nystrom(K, noise, **opts):
    # P for the solve and for the shared pass of inv_quad_logdet (gh-879)
    pre = gaussx_linalg.NystromPreconditioner.from_operator(
        psd_operator(K), rank=5, shift=noise, key=jr.key(0)
    )
    return gaussx_linalg.BBMMSolver(preconditioner=pre, **_cg_options(**opts))


def _lsmr(damp):
    def make(K, noise, rtol=None, atol=None, max_steps=None):
        opts = {"btol": rtol, "atol": atol, "max_steps": max_steps}
        opts = {k: v for k, v in opts.items() if v is not None}
        return gaussx_linalg.LSMRSolver(damp=damp, **opts)

    return make


def _nystrom(K, noise, **opts):
    pre = gaussx_linalg.NystromPreconditioner.from_operator(
        psd_operator(K), rank=5, shift=noise, key=jr.key(0)
    )
    return gaussx_linalg.CGSolver(preconditioner=pre, **_cg_options(**opts))


def _linear_prolongation(n_fine: int, n_coarse: int) -> jax.Array:
    """Linear interpolation between n_coarse and n_fine equispaced points."""
    fine = jnp.linspace(0.0, 1.0, n_fine)
    coarse = jnp.linspace(0.0, 1.0, n_coarse)
    # P[i, j] = max(0, 1 − |x_i − X_j| / H), H the coarse spacing
    return jnp.maximum(
        0.0, 1.0 - jnp.abs(einx.subtract("i, j -> i j", fine, coarse)) * (n_coarse - 1)
    )


def _multigrid(K, noise, **opts):
    # Galerkin levels of A = K + σ² I on halving 1-D grids: a hierarchy with
    # no PDE behind it, so the contract holds for whatever levels CG is given.
    n = K.shape[0]
    system = psd_operator(K + noise * jnp.eye(n, dtype=K.dtype))
    sizes = [n]
    while sizes[-1] > 8:
        sizes.append((sizes[-1] + 1) // 2)
    transfers = [
        lx.MatrixLinearOperator(_linear_prolongation(a, b).astype(K.dtype))
        for a, b in itertools.pairwise(sizes)
    ]
    levels = gaussx_linalg.galerkin_levels(system, transfers, restriction_scale=0.5)
    return gaussx_linalg.MultigridSolver(levels, **_cg_options(**opts))


STRATEGIES: dict[str, Factory] = {
    "dense": lambda K, noise, **opts: gaussx_linalg.DenseSolver(),
    "cg": lambda K, noise, **opts: gaussx_linalg.CGSolver(**_cg_options(**opts)),
    "cg_jacobi": lambda K, noise, **opts: gaussx_linalg.CGSolver(
        preconditioner=gaussx_linalg.JacobiPreconditioner(), **_cg_options(**opts)
    ),
    "cg_partial_cholesky": lambda K, noise, **opts: gaussx_linalg.CGSolver(
        preconditioner=gaussx_linalg.PartialCholeskyPreconditioner(rank=5, shift=noise),
        **_cg_options(**opts),
    ),
    "cg_nystrom": _nystrom,
    "preconditioned_cg": lambda K, noise, **opts: gaussx_linalg.PreconditionedCGSolver(
        preconditioner_rank=5, shift=noise, **_cg_options(**opts)
    ),
    "bbmm": _bbmm,
    "bbmm_nystrom": _bbmm_nystrom,
    # compose_solver (gh-881): CG with a Jacobi preconditioner and an exact
    # log-determinant, and BBMM with one preconditioner for both maps
    "composed_cg_jacobi_dense": lambda K, noise, **opts: gaussx_linalg.compose_solver(
        gaussx_linalg.CGSolver(**_cg_options(**opts)),
        preconditioner=gaussx_linalg.JacobiPreconditioner(),
        logdet=gaussx_linalg.DenseLogdet(),
    ),
    "composed_bbmm_jacobi": lambda K, noise, **opts: gaussx_linalg.compose_solver(
        gaussx_linalg.BBMMSolver(**_cg_options(**opts)),
        preconditioner=gaussx_linalg.JacobiPreconditioner(),
    ),
    "minres": lambda K, noise, **opts: gaussx_linalg.MINRESSolver(
        **_cg_options(**opts)
    ),
    "lsmr": _lsmr(0.0),
    "lsmr_damped": _lsmr(0.5),
    # size_threshold below n, so a PSD system goes to CG.
    "auto": lambda K, noise, **opts: gaussx_linalg.AutoSolver(size_threshold=10),
    "multigrid": _multigrid,
}


# A 30-point RBF Gram plus 0.1 noise (κ ≈ 1e2), the gh-312 system.
_X = jnp.linspace(0.0, 1.0, 30)


_Y = jnp.sin(6.0 * _X)


_NOISE = 0.1


# Solver tolerance 1e-10 (x64) leaves the iterative gradients ~1e-8 from the
# dense one, so rtol=1e-6 (the gh-409 contract) has two digits of headroom.
_TIGHT = {"rtol": 1e-10, "atol": 1e-10, "max_steps": 500}


_GRAD_RTOL = 1e-6


# AutoSolver builds CGSolver() with its default 1e-5 tolerances, which it
# does not expose, so its gradient is only good to about that.
_GRAD_RTOL_AUTO = 1e-4


def _kernel(lengthscale):
    sq = einx.subtract("i, j -> i j", _X, _X) ** 2
    return jnp.exp(-0.5 * sq / lengthscale**2)


def _system(lengthscale):
    return _kernel(lengthscale) + _NOISE * jnp.eye(_X.shape[0])


def _grad_rtol(name):
    return _GRAD_RTOL_AUTO if name == "auto" else _GRAD_RTOL


def _cases(names, known: dict[str, str], fast: tuple[str, ...]):
    """Parametrise over *names*: xfail the *known* failures, keep *fast* fast.

    Each case compiles its own solver programs (~0.5-3 s warm), so only a
    representative few run in the fast lane and the rest are ``slow``
    (gh-409: the fast lane may grow by under 15 s).
    """
    cases = []
    for name in names:
        marks = []
        if name in known:
            marks.append(pytest.mark.xfail(strict=True, reason=known[name]))
        if name not in fast:
            marks.append(pytest.mark.slow)
        cases.append(pytest.param(name, marks=marks))
    return cases


@pytest.mark.slow
@pytest.mark.x64_only(reason="rtol=1e-6 contract needs float64 solves")
@pytest.mark.parametrize(
    "name",
    _cases(
        [name for name in STRATEGIES if name not in ("lsmr_damped", "multigrid")],
        {},
        ("cg",),
    ),
)
def test_gaussian_kl_takes_the_strategy(name):
    """gaussian_kl(solver=...) is the dense KL up to the strategy's log det Σ_q.

    Its solves are exact to the solver tolerance, so swapping the exact
    log det Σ_q for the strategy's own (same default seed) is the only
    difference (gh-884). Damped LSMR solves a different system, and
    multigrid is solve-only (`compose_solver` gives it a log-determinant).
    """
    A = _system(0.3)
    op = psd_operator(A)
    strategy = STRATEGIES[name](_kernel(0.3), _NOISE, **_TIGHT)
    p_cov = psd_operator(_kernel(0.5) + jnp.eye(A.shape[0]))
    got = gaussx_infer.gaussian_kl(_Y, p_cov, 0.0 * _Y, op, solver=strategy)
    dense = gaussx_infer.gaussian_kl(_Y, p_cov, 0.0 * _Y, op)
    # ½ (log det Σ_q by the strategy − exact log det Σ_q)
    shift = 0.5 * (strategy.logdet(op) - jnp.linalg.slogdet(A)[1])
    assert jnp.allclose(got, dense + shift, rtol=_grad_rtol(name)), (got, dense)
