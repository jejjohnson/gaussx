"""`HadamardProduct` and `hadamard_product` against dense products (gh-1047).

Inputs are pinned; tolerances are round-off bounds from `default_tolerances`.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._testing import (
    default_tolerances,
    random_kronecker_pd,
    random_pd_operator,
)


def _close(actual, expected):
    rtol, atol = default_tolerances(expected)
    return jnp.allclose(actual, expected, rtol=rtol, atol=atol)


def _taper():
    return random_kronecker_pd(jr.key(0), (4, 5))


def _root(size=20, rank=3, seed=1):
    return jr.normal(jr.key(seed), (size, rank))


def test_two_roots_and_transpose_of_a_rectangular_product():
    A = lx.MatrixLinearOperator(jr.normal(jr.key(0), (4, 6)))
    R, S = _root(4), _root(6, seed=2)
    P = gaussx_linalg.HadamardProduct(A, R, S)
    expected = A.matrix * (R @ S.T)
    assert _close(P.as_matrix(), expected)
    assert _close(P.mv(jnp.arange(6.0)), expected @ jnp.arange(6.0))
    assert _close(P.T.mv(jnp.arange(4.0)), expected.T @ jnp.arange(4.0))
    assert not lx.is_symmetric(P)


def test_product_never_forms_the_matrix():
    n = 400
    taper = random_kronecker_pd(jr.key(0), (20, 20))
    P = gaussx_linalg.HadamardProduct(taper, _root(n))
    calls = (P.mv, lambda _: gaussx_linalg.diag(P), lambda _: gaussx_linalg.trace(P))
    for call in calls:
        jaxpr = jax.make_jaxpr(call)(jnp.ones(n))
        sizes = [v.aval.size for eqn in jaxpr.eqns for v in eqn.outvars]
        assert max(sizes) < n * n


def test_schur_tags():
    A = _taper()
    P = gaussx_linalg.HadamardProduct(A, _root())
    assert lx.is_positive_semidefinite(P) and lx.is_symmetric(P)
    assert lx.is_positive_semidefinite(P.T)
    assert lx.is_negative_semidefinite(gaussx_linalg.HadamardProduct(-A, _root()))
    untagged = lx.MatrixLinearOperator(A.as_matrix())
    assert not lx.is_symmetric(gaussx_linalg.HadamardProduct(untagged, _root()))


@pytest.mark.parametrize("bad", [jnp.ones(20), jnp.ones((19, 3))])
def test_wrong_factor_raises(bad):
    with pytest.raises(ValueError, match="HadamardProduct"):
        gaussx_linalg.HadamardProduct(_taper(), bad)


def test_cg_solve_with_noise_and_its_gradient():
    A, b = _taper(), jnp.ones(20)

    def quadratic(root, solver):
        P = gaussx_linalg.HadamardProduct(A, root)
        noisy = gaussx_linalg.add_jitter(P, 1.0)
        return b @ gaussx_linalg.solve(noisy, b, solver=solver)

    with_cg = jax.jit(jax.value_and_grad(quadratic), static_argnums=1)
    value, grad = with_cg(_root(), gaussx_linalg.CGSolver(max_steps=200))
    exact, exact_grad = jax.value_and_grad(quadratic)(_root(), None)
    # CG stops at its own tolerance, 1e-5 of the right-hand side
    assert jnp.allclose(value, exact, rtol=1e-3)
    assert jnp.allclose(grad, exact_grad, atol=1e-2)


def test_vmap_over_roots():
    roots = jnp.stack([_root(seed=1), _root(seed=2)])
    A, v = _taper(), jnp.ones(20)
    batched = jax.vmap(lambda R: gaussx_linalg.HadamardProduct(A, R).mv(v))(roots)
    for product, R in zip(batched, roots, strict=True):
        assert _close(product, (A.as_matrix() * (R @ R.T)) @ v)


def _low_rank():
    return gaussx_linalg.low_rank_plus_diag(jnp.ones(20), _root(), psd=True)


@pytest.mark.parametrize(
    ("other", "kind"),
    [
        (lambda: random_kronecker_pd(jr.key(3), (4, 5)), gaussx_linalg.Kronecker),
        (
            lambda: lx.DiagonalLinearOperator(jnp.arange(1.0, 21.0)),
            lx.DiagonalLinearOperator,
        ),
        (_low_rank, lx.AddLinearOperator),
    ],
    ids=["kronecker", "diagonal", "low_rank"],
)
def test_two_operators_keep_structure(other, kind):
    A, B = _taper(), other()
    expected = A.as_matrix() * B.as_matrix()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        products = [
            gaussx_linalg.hadamard_product(A, B),
            gaussx_linalg.hadamard_product(B, A),
        ]
    for P in products:
        inner = P.operator if isinstance(P, lx.TaggedLinearOperator) else P
        assert isinstance(inner, kind)
        assert _close(P.as_matrix(), expected)
        assert _close(P.mv(jnp.ones(20)), expected @ jnp.ones(20))
        assert lx.is_positive_semidefinite(P)


def test_two_operators_without_structure_warn():
    A, B = _taper(), gaussx_linalg.Toeplitz(jnp.linspace(1.0, 0.0, 20))
    with pytest.warns(gaussx_linalg.DenseFallbackWarning, match="hadamard_product"):
        P = gaussx_linalg.hadamard_product(A, B)
    assert _close(P.as_matrix(), A.as_matrix() * B.as_matrix())


def test_two_stored_matrices_do_not_warn_and_shapes_must_match():
    A, B = random_pd_operator(jr.key(0), 4), random_pd_operator(jr.key(1), 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = gaussx_linalg.hadamard_product(A, B)
    assert _close(P.as_matrix(), A.as_matrix() * B.as_matrix())
    with pytest.raises(ValueError, match="one shape"):
        gaussx_linalg.hadamard_product(A, _taper())
