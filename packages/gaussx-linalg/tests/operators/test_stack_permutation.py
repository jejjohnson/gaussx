"""`VStack`, `Permutation` and the orthonormal tag (gh-1048, gh-1049).

Inputs are pinned; tolerances are round-off bounds from `default_tolerances`.
"""

from __future__ import annotations

import re

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg._testing import (
    default_tolerances,
    random_block_diag_pd,
    random_kronecker_pd,
    random_pd_operator,
)


def _close(actual, expected):
    rtol, atol = default_tolerances(expected)
    return jnp.allclose(actual, expected, rtol=rtol, atol=atol)


def _factorisations(function, *args):
    text = str(jax.make_jaxpr(function)(*args))
    return len(re.findall(r"\b(lu|cholesky|eigh|geqrf|triangular_solve)\b", text))


# ----------------------------------------------------------------- VStack


def _stack():
    points = gaussx_linalg.interpolation_operator(
        jnp.array([[0], [1], [2]]), jnp.ones((3, 1)), 6
    )
    everywhere = lx.DiagonalLinearOperator(jnp.arange(1.0, 7.0))
    means = lx.MatrixLinearOperator(jr.normal(jr.key(0), (2, 6)))
    return gaussx_linalg.VStack(points, everywhere, means)


def test_stack_matches_dense_and_transposes_back():
    H = _stack()
    dense = jnp.concatenate([part.as_matrix() for part in H.operators])
    x, u = jr.normal(jr.key(1), (6,)), jr.normal(jr.key(2), (11,))
    assert _close(H.as_matrix(), dense)
    assert _close(H.mv(x), dense @ x)
    assert _close(H.T.mv(u), dense.T @ u)
    assert _close(H.T.as_matrix(), dense.T)
    assert H.T.T is H.T.stack
    assert (H.out_size(), H.in_size()) == (11, 6)


def test_stack_under_jit_grad_and_vmap():
    H, x = _stack(), jr.normal(jr.key(1), (6,))

    @eqx.filter_jit
    @eqx.filter_grad
    def loss_grad(stack):
        return jnp.sum(stack.mv(x) ** 2)

    diagonal_grad = loss_grad(H).operators[1].diagonal
    # d/dd ∑ (d x)² = 2 d x²
    assert _close(diagonal_grad, 2 * jnp.arange(1.0, 7.0) * x**2)
    batch = jr.normal(jr.key(3), (4, 6))
    assert _close(jax.vmap(H.mv)(batch), batch @ H.as_matrix().T)


def test_stack_validation():
    with pytest.raises(ValueError, match="at least one"):
        gaussx_linalg.VStack()
    with pytest.raises(ValueError, match="number of columns"):
        gaussx_linalg.VStack(
            lx.MatrixLinearOperator(jnp.ones((2, 3))),
            lx.MatrixLinearOperator(jnp.ones((2, 4))),
        )


# ------------------------------------------------------------ Permutation


def _permutation(size=6):
    return gaussx_linalg.Permutation(jr.permutation(jr.key(0), size))


def test_permutation_solves_without_a_factorisation():
    P, b = _permutation(), jr.normal(jr.key(1), (6,))
    x = gaussx_linalg.solve(P, b)
    assert jnp.array_equal(x, b[jnp.argsort(P.index)])
    assert jnp.array_equal(gaussx_linalg.inv(P).as_matrix(), P.as_matrix().T)
    assert gaussx_linalg.logdet(P) == 0.0
    calls = (gaussx_linalg.solve, lambda op, _: gaussx_linalg.logdet(op))
    assert all(_factorisations(call, P, b) == 0 for call in calls)


def test_permutation_index_is_validated_and_gets_no_gradient():
    for bad in (jnp.ones(3), jnp.ones((2, 2), int)):
        with pytest.raises(ValueError, match="integer positions"):
            gaussx_linalg.Permutation(bad)
    grads = eqx.filter_grad(lambda P: jnp.sum(P.mv(jnp.ones(6))))(_permutation())
    assert grads.index is None


@pytest.mark.parametrize("name", ["dense", "diagonal", "kronecker"])
def test_reordered_covariance(name):
    """P A Pᵀ keeps the tag of A, and the solve that A has."""
    A = {
        "dense": lambda: random_pd_operator(jr.key(0), 6),
        "diagonal": lambda: lx.TaggedLinearOperator(
            lx.DiagonalLinearOperator(jnp.arange(1.0, 7.0)),
            lx.positive_semidefinite_tag,
        ),
        "kronecker": lambda: random_kronecker_pd(jr.key(0), (2, 3)),
    }[name]()
    P, b = _permutation(), jnp.arange(6.0)
    reordered = gaussx_linalg.sandwich(P, A)
    expected = A.as_matrix()[jnp.ix_(P.index, P.index)]
    assert _close(reordered.as_matrix(), expected)
    assert lx.is_positive_semidefinite(reordered)
    assert _close(expected @ gaussx_linalg.solve(reordered, b), b)
    assert _close(gaussx_linalg.logdet(reordered), jnp.linalg.slogdet(expected)[1])
    if name == "kronecker":
        jaxpr = jax.make_jaxpr(gaussx_linalg.solve)(reordered, b)
        sizes = [v.aval.size for eqn in jaxpr.eqns for v in eqn.outvars]
        assert max(sizes) < 36


# --------------------------------------------------------- orthonormal tag


def _orthonormal(rows, cols, seed=0):
    Q, _ = jnp.linalg.qr(jr.normal(jr.key(seed), (rows, cols)))
    return lx.MatrixLinearOperator(Q, gaussx_linalg.orthonormal_tag)


@pytest.mark.parametrize(
    "build",
    [
        lambda Q: Q,
        lambda Q: Q.T,
        lambda Q: -Q,
        lambda Q: Q @ Q,
        lambda Q: gaussx_linalg.Kronecker(Q, _permutation(3)),
        lambda Q: gaussx_linalg.BlockDiag(Q, Q),
        lambda Q: lx.TaggedLinearOperator(
            lx.MatrixLinearOperator(Q.matrix), gaussx_linalg.orthonormal_tag
        ),
    ],
    ids=["matrix", "transpose", "negated", "product", "kronecker", "blocks", "tagged"],
)
def test_square_orthonormal_operators_solve_by_transpose(build):
    Q = build(_orthonormal(4, 4))
    b = jr.normal(jr.key(1), (Q.in_size(),))
    assert gaussx_linalg.is_orthonormal(Q)
    assert _close(Q.mv(gaussx_linalg.solve(Q, b)), b)
    assert _close(gaussx_linalg.inv(Q).as_matrix(), Q.as_matrix().T)
    assert gaussx_linalg.logdet(Q) == 0.0
    solve = eqx.filter_jit(lambda op, v: gaussx_linalg.solve(op, v))
    assert _close(solve(Q, b), Q.as_matrix().T @ b)
    assert _factorisations(lambda v: gaussx_linalg.solve(Q, v), b) == 0


def test_tall_orthonormal_operator_is_not_orthogonal():
    Q = _orthonormal(5, 3)
    assert gaussx_linalg.is_orthonormal(Q)
    assert not gaussx_linalg.is_orthonormal(Q.T)
    assert gaussx_linalg.is_orthonormal(Q.T.T)
    assert not gaussx_linalg.is_orthonormal(Q @ Q.T)
    plain = lx.MatrixLinearOperator(Q.matrix)
    for call in (lambda op: gaussx_linalg.solve(op, jnp.ones(5)), gaussx_linalg.logdet):
        errors = []
        for operator in (plain, Q):
            with pytest.raises(Exception) as caught:
                call(operator)
            errors.append(type(caught.value))
        assert errors[0] is errors[1]


def test_factorisation_count_sees_a_dense_solve():
    A = lx.MatrixLinearOperator(_orthonormal(4, 4).matrix)
    assert _factorisations(gaussx_linalg.solve, A, jnp.ones(4)) > 0


def test_untagged_parts_are_not_orthonormal():
    Q = _orthonormal(3, 3)
    A = random_pd_operator(jr.key(0), 3)
    for operator in (A, Q @ A, gaussx_linalg.BlockDiag(Q, A), 2.0 * Q):
        assert not gaussx_linalg.is_orthonormal(operator)


def test_eigen_form_solves_with_products_only():
    A = random_pd_operator(jr.key(0), 6)
    values, vectors = gaussx_linalg.eig(A)
    Q = lx.MatrixLinearOperator(vectors, gaussx_linalg.orthonormal_tag)
    covariance = Q @ lx.DiagonalLinearOperator(values) @ Q.T
    b = jnp.arange(6.0)
    assert _close(A.mv(gaussx_linalg.solve(covariance, b)), b)
    assert _close(gaussx_linalg.logdet(covariance), gaussx_linalg.logdet(A))
    assert _factorisations(lambda v: gaussx_linalg.solve(covariance, v), b) == 0


def test_logdet_gradient_along_rotations_is_zero():
    """The derivative of log |det Q(t)| along a rotation is the promised 0."""

    def logdet(angle, tag):
        c, s = jnp.cos(angle), jnp.sin(angle)
        Q = lx.MatrixLinearOperator(jnp.array([[c, -s], [s, c]]), tag)
        return gaussx_linalg.logdet(Q)

    tagged = jax.grad(logdet)(0.3, gaussx_linalg.orthonormal_tag)
    assert tagged == 0.0
    assert jnp.allclose(jax.grad(logdet)(0.3, ()), 0.0, atol=1e-6)


def test_vmapped_solve_with_an_orthonormal_operator():
    Q, batch = _orthonormal(4, 4), jr.normal(jr.key(1), (3, 4))
    solved = jax.vmap(lambda b: gaussx_linalg.solve(Q, b))(batch)
    assert _close(solved, batch @ Q.matrix)


def test_stacked_gain_equals_the_dense_one():
    """G = Σ Hᵀ (H Σ Hᵀ + R)⁻¹ with a stacked H and one R block per part."""
    H = _stack()
    prior = random_pd_operator(jr.key(4), 6)
    noise = random_block_diag_pd(jr.key(5), (3, 6, 2))
    innovation = gaussx_linalg.sandwich(H, prior) + noise
    cross = jax.vmap(lambda row: H.mv(row))(prior.as_matrix())
    gain = gaussx_linalg.solve_rows(innovation, cross)
    dense_h = H.as_matrix()
    dense = dense_h @ prior.as_matrix() @ dense_h.T + noise.as_matrix()
    expected = jnp.linalg.solve(dense, dense_h @ prior.as_matrix()).T
    assert _close(gain, expected)


def test_sums_and_shifts_lose_the_orthonormal_tag():
    """A sum of orthonormal operators is not orthonormal (review of gh-1049)."""
    tag = gaussx_linalg.orthonormal_tag
    b = jnp.array([1.0, 2.0])

    def sparse(columns, values):
        rows = np.arange(2)
        return gaussx_linalg.SparseOperator.from_coo(
            rows, np.array(columns), jnp.array(values), (2, 2), tags=tag
        )

    union = sparse([0, 1], [1.0, 1.0]).union(sparse([1, 0], [1.0, -1.0]))
    assert not gaussx_linalg.is_orthonormal(union)
    assert _close(gaussx_linalg.solve(union, b), jnp.linalg.solve(union.as_matrix(), b))

    shift = gaussx_linalg.circulant(jnp.array([0.0, 1.0, 0.0, 0.0]), tags=tag)
    assert gaussx_linalg.is_orthonormal(shift)
    moved = shift.with_eigenvalues(shift.eigenvalues + 3.0)
    assert not gaussx_linalg.is_orthonormal(moved)
    assert _close(gaussx_linalg.logdet(moved), jnp.log(80.0))


def test_complex_unitary_matrix_is_not_solved_by_its_transpose():
    key_real, key_imag = jr.split(jr.key(0))
    Z = jr.normal(key_real, (4, 4)) + 1j * jr.normal(key_imag, (4, 4))
    Q = lx.MatrixLinearOperator(jnp.linalg.qr(Z)[0], gaussx_linalg.orthonormal_tag)
    b = jnp.arange(4.0) + 0j
    assert jnp.allclose(Q.mv(gaussx_linalg.solve(Q, b)), b, atol=1e-4)
