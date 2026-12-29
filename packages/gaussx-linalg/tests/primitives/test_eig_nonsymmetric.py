"""`eig` and `eigvals` with ``rank=`` for an operator that is not symmetric.

The references are ``jnp.linalg.eig`` of the dense matrix.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg


def _tol():
    return 1e-8 if jnp.result_type(float) == jnp.float64 else 2e-3


def _propagator(n=30):
    # a stable, non-normal matrix with leading values 0.95 exp(±0.5 i) and 0.8
    angle = 0.5
    cos, sin = 0.95 * jnp.cos(angle), 0.95 * jnp.sin(angle)
    M = jnp.diag(jnp.linspace(-0.5, 0.5, n)).at[2, 2].set(0.8)
    M = M.at[:2, :2].set(jnp.array([[cos, -sin], [sin, cos]]))
    change = jnp.eye(n) + 0.3 * jr.normal(jr.key(0), (n, n)) / jnp.sqrt(n)
    return change @ M @ jnp.linalg.inv(change)


def _leading(matrix, count):
    values = jnp.linalg.eigvals(matrix)
    return values[jnp.argsort(-jnp.abs(values))][:count]


def _match(got, expected):
    # a conjugate pair has no order
    key = lambda values: jnp.lexsort((values.imag, -jnp.round(jnp.abs(values), 3)))
    return jnp.allclose(got[key(got)], expected[key(expected)], atol=_tol())


def test_leading_values_of_a_propagator():
    M = _propagator()
    A = lx.MatrixLinearOperator(M)
    values, vectors, info = gaussx_linalg.eig_with_info(A, rank=3, oversample=25)
    assert jnp.issubdtype(values.dtype, jnp.complexfloating)
    assert info.converged
    assert _match(values, _leading(M, 3))
    assert jnp.allclose(M @ vectors, vectors * values, atol=_tol())


def test_eigvals_finds_the_same_values():
    M = _propagator()
    A = lx.MatrixLinearOperator(M)
    assert _match(gaussx_linalg.eigvals(A, rank=3, oversample=25), _leading(M, 3))


def test_a_rotation_has_a_conjugate_pair():
    A = lx.MatrixLinearOperator(jnp.array([[0.0, -1.0], [1.0, 0.0]]))
    values, _ = gaussx_linalg.eig(A, rank=2)
    assert _match(values, jnp.array([1j, -1j]))


def test_a_symmetric_matrix_without_its_tag():
    basis, _ = jnp.linalg.qr(jr.normal(jr.key(3), (30, 30)))
    matrix = (basis * jnp.linspace(-3.0, 1.0, 30)) @ basis.T
    values = gaussx_linalg.eigvals(lx.MatrixLinearOperator(matrix), rank=1, rtol=1e-3)
    # largest magnitude, not largest value
    assert jnp.allclose(values, -3.0, atol=_tol())


def test_a_low_rank_matrix_ends_the_krylov_space_early():
    left, right = jr.normal(jr.key(0), (2, 40, 2))
    M = left @ right.T / 40
    values, vectors = gaussx_linalg.eig(lx.MatrixLinearOperator(M), rank=2)
    assert _match(values, _leading(M, 2))
    assert jnp.allclose(M @ vectors, vectors * values, atol=_tol())


@pytest.mark.slow
def test_too_few_steps_are_reported_and_restarts_help():
    M = 0.98 * jr.normal(jr.key(0), (100, 100)) / 10
    A = lx.MatrixLinearOperator(M)
    _, _, info = gaussx_linalg.eig_with_info(A, rank=3)
    assert not info.converged and info.depth == 23
    values, _, info = gaussx_linalg.eig_with_info(A, rank=2, max_oversample=98)
    assert info.converged and info.depth > 23
    # the second value may be cut from its partner, so compare magnitudes
    assert jnp.allclose(
        jnp.abs(values), jnp.abs(_leading(M, 2)), atol=1e-3 if _tol() > 1e-5 else 1e-6
    )
    with pytest.raises(Exception, match="rtol"):
        gaussx_linalg.eig(A, rank=3, rtol=1e-6)


def test_the_gradient_of_a_value_is_the_dense_one():
    M = _propagator()

    def growth(M):
        return jnp.abs(
            gaussx_linalg.eigvals(lx.MatrixLinearOperator(M), rank=1, oversample=27)[0]
        )

    gradient = jax.jit(jax.grad(growth))
    got = gradient(M)
    expected = jax.grad(lambda M: jnp.max(jnp.abs(jnp.linalg.eigvals(M))))(M)
    assert jnp.allclose(got, expected, atol=100 * _tol())
    # low rank: the Krylov space is closed, and a direction out of it counts
    left, right = jr.normal(jr.key(1), (2, 30, 2))
    M = left @ right.T / 30
    got = gradient(M)
    expected = jax.grad(lambda M: jnp.max(jnp.abs(jnp.linalg.eigvals(M))))(M)
    assert jnp.allclose(got, expected, atol=100 * _tol())


def test_the_gradient_of_a_tie_at_the_cut_pairs_the_right_vectors():
    # +1 and −1: the runs on A and on Aᵀ may keep different ones
    change = jnp.eye(6) + 0.2 * jr.normal(jr.key(5), (6, 6))
    inverse = jnp.linalg.inv(change)
    M = change @ jnp.diag(jnp.array([1.0, -1.0, 0.3, 0.2, 0.1, 0.05])) @ inverse
    exact = [
        sign * jnp.outer(inverse[i], change[:, i]) for i, sign in ((0, 1), (1, -1))
    ]

    @jax.jit
    @jax.grad
    def gradient(M, key):
        A = lx.MatrixLinearOperator(M)
        return jnp.abs(gaussx_linalg.eigvals(A, rank=1, key=key)[0])

    for seed in range(4):
        got = gradient(M, jr.key(seed))
        assert min(jnp.max(jnp.abs(got - one)) for one in exact) < 100 * _tol()


def test_a_derivative_that_would_be_wrong_raises():
    A = 0.98 * jr.normal(jr.key(0), (100, 100)) / 10

    def growth(M):
        return jnp.abs(gaussx_linalg.eigvals(lx.MatrixLinearOperator(M), rank=1)[0])

    with pytest.raises(Exception, match="did not converge"):
        jax.grad(growth)(A)
    with pytest.raises(NotImplementedError, match="eigvals"):
        jax.grad(
            lambda M: jnp.abs(
                gaussx_linalg.eig(lx.MatrixLinearOperator(M), rank=1)[0][0]
            )
        )(A)


def test_vmap_and_structured_order_by_magnitude():
    M = _propagator(12)
    stack = jnp.stack([M, 0.5 * M])
    values = jax.vmap(
        lambda M: gaussx_linalg.eigvals(lx.MatrixLinearOperator(M), rank=2)
    )(stack)
    assert jnp.allclose(jnp.abs(values[1]), 0.5 * jnp.abs(values[0]), atol=_tol())
    # the blocks are decomposed exactly, and the order is still by magnitude
    blocks = gaussx_linalg.BlockDiag(
        lx.MatrixLinearOperator(jnp.array([[0.0, -2.0], [2.0, 0.0]])),
        lx.MatrixLinearOperator(jnp.array([[1.0, 1.0], [0.0, 0.5]])),
    )
    assert jnp.allclose(jnp.abs(gaussx_linalg.eigvals(blocks, rank=2)), 2.0)


def test_a_complex_operator_is_refused():
    A = lx.MatrixLinearOperator(jnp.array([[0.0, 1j], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="real operator"):
        gaussx_linalg.eigvals(A, rank=1)
