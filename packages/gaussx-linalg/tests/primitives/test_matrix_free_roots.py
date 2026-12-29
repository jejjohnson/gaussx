"""Square roots, diagonals and blocks of operators that are only products."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._primitives._diag import diagonal_is_exact, matrix_free_diag
from gaussx_linalg._primitives._matrix_free import is_large_matrix_free


def _tol():
    return 1e-8 if jnp.result_type(float) == jnp.float64 else 2e-3


def _covariance(n, scale=0.2, noise=0.1):
    points = jnp.linspace(0.0, 1.0, n)
    squares = jnp.subtract.outer(points, points) ** 2
    return jnp.exp(-squares / (2 * scale**2)) + noise * jnp.eye(n)


def _ring(n):
    # 1.5 I minus a smoothing on a ring: eigenvalues in [0.5, 2.5]
    def product(v):
        return 1.5 * v + 0.5 * (jnp.roll(v, 1) + jnp.roll(v, -1))

    structure = jax.ShapeDtypeStruct((n,), jnp.result_type(float))
    return lx.FunctionLinearOperator(product, structure, lx.positive_semidefinite_tag)


@pytest.mark.parametrize("inverse", [False, True])
def test_lanczos_is_the_dense_root(inverse):
    K = _covariance(30)
    values, basis = jnp.linalg.eigh(K)
    exact = (basis * values ** (-0.5 if inverse else 0.5)) @ basis.T
    root = gaussx_linalg.sqrt_inv_matmul if inverse else gaussx_linalg.sqrt_matmul
    B = jr.normal(jr.key(0), (30, 2))
    A = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
    got = jax.jit(lambda B: root(A, B, method="lanczos", rtol=1e-2))(B)
    assert jnp.allclose(got, exact @ B, atol=_tol())


def test_rtol_raises_and_bad_arguments_are_refused():
    A = lx.MatrixLinearOperator(_covariance(60, noise=1e-3))
    b = jr.normal(jr.key(0), (60, 1))
    with pytest.raises(Exception, match="lanczos_order"):
        gaussx_linalg.sqrt_inv_matmul(
            A, b, method="lanczos", lanczos_order=5, rtol=1e-3
        )
    with pytest.raises(ValueError, match="method"):
        gaussx_linalg.sqrt_matmul(A, b, method="newton")
    with pytest.raises(ValueError, match="N, C"):
        gaussx_linalg.sqrt_matmul(A, b[:, 0], method="lanczos")


def test_the_gradient_through_lanczos_is_the_dense_one():
    b = jr.normal(jr.key(0), (12, 1))
    weights = jr.normal(jr.key(1), (12, 1))

    def krylov(scale):
        A = lx.MatrixLinearOperator(_covariance(12, scale))
        return jnp.sum(weights * gaussx_linalg.sqrt_matmul(A, b, method="lanczos"))

    def dense(scale):
        A = lx.MatrixLinearOperator(_covariance(12, scale), lx.symmetric_tag)
        return jnp.sum(weights * (gaussx_linalg.sqrt(A).as_matrix() @ b))

    assert jnp.allclose(
        jax.grad(krylov)(0.3), jax.grad(dense)(0.3), rtol=1e-3, atol=_tol()
    )


def test_a_large_product_is_never_formed():
    n = 1200
    A = _ring(n)
    assert is_large_matrix_free(A)
    assert not is_large_matrix_free(_ring(100))
    assert not is_large_matrix_free(lx.MatrixLinearOperator(jnp.zeros((n, n))))
    b = jr.normal(jr.key(0), (n, 1))
    for method in ("contour", "lanczos"):
        text = str(
            jax.make_jaxpr(
                lambda b, method=method: gaussx_linalg.sqrt_inv_matmul(
                    A, b, method=method
                )
            )(b)
        )
        assert f"{n},{n}" not in text


@pytest.mark.slow
def test_the_contour_of_a_large_product_agrees_with_lanczos():
    A = _ring(1200)
    b = jr.normal(jr.key(0), (1200, 1))
    contour = gaussx_linalg.sqrt_inv_matmul(A, b)
    krylov = gaussx_linalg.sqrt_inv_matmul(A, b, method="lanczos", rtol=1e-5)
    # CG stops at 1e-3 in float32
    assert jnp.allclose(contour, krylov, atol=1e-7 if _tol() < 1e-5 else 1e-2)


# ---------------------------------------------------------------------------
# diagonals and blocks
# ---------------------------------------------------------------------------


def _interpolated(base):
    size = base.in_size()
    indices = jr.randint(jr.key(0), (7, 3), 0, size)
    return gaussx_linalg.InterpolatedOperator(
        base, indices, jr.normal(jr.key(1), (7, 3))
    )


TOEPLITZ = gaussx_linalg.Toeplitz(jnp.array([2.0, 1.0, 0.5, 0.1]))


@pytest.mark.parametrize(
    "base",
    [
        TOEPLITZ,
        gaussx_linalg.Kronecker(TOEPLITZ, TOEPLITZ),
        lx.MatrixLinearOperator(_covariance(5)),
    ],
)
def test_diagonal_of_an_interpolated_operator(base, monkeypatch):
    A = _interpolated(base)
    exact = jnp.diag(A.as_matrix())
    assert diagonal_is_exact(A)

    def refuse(self):
        raise AssertionError("formed the matrix")

    monkeypatch.setattr(gaussx_linalg.InterpolatedOperator, "as_matrix", refuse)
    monkeypatch.setattr(gaussx_linalg.Toeplitz, "as_matrix", refuse)
    assert jnp.allclose(gaussx_linalg.diag(A), exact, atol=_tol())
    assert jnp.allclose(gaussx_linalg.diag(A, stochastic=True), exact, atol=_tol())
    assert jnp.allclose(matrix_free_diag(A, estimate=True), exact, atol=_tol())


def test_diagonal_of_an_interpolated_operator_without_blocks():
    A = _interpolated(_ring(6))
    assert not diagonal_is_exact(A)
    exact = jnp.diag(A.as_matrix())
    assert jnp.allclose(gaussx_linalg.diag(A), exact, atol=_tol())
    assert jnp.allclose(matrix_free_diag(A, estimate=False), exact, atol=_tol())


def test_diagonal_of_a_product():
    D = lx.DiagonalLinearOperator(jnp.arange(1.0, 5.0))
    first = lx.MatrixLinearOperator(jr.normal(jr.key(0), (4, 2)))
    second = lx.MatrixLinearOperator(jr.normal(jr.key(1), (2, 4)))
    scaled = D @ TOEPLITZ @ D
    for product in (scaled, first @ second, _ring(4) @ _ring(4)):
        exact = jnp.diag(product.as_matrix())
        assert jnp.allclose(gaussx_linalg.diag(product), exact, atol=_tol())
    # the scaled kernel is exact although an estimate was allowed
    got = gaussx_linalg.diag(scaled, stochastic=True, num_probes=2)
    assert jnp.allclose(got, 2.0 * jnp.arange(1.0, 5.0) ** 2, atol=_tol())


def test_block_of_a_toeplitz_matrix():
    rows, columns = jnp.array([3, 0, -1]), jnp.array([1, 2])
    got = gaussx_linalg.submatrix(TOEPLITZ, rows, columns)
    assert jnp.allclose(got, TOEPLITZ.as_matrix()[jnp.ix_(rows, columns)])


def _stored_block():
    """A block of condition number 1e4, too much for float32 CG, and A^−½ 1."""
    basis = jnp.linalg.qr(jr.normal(jr.key(0), (50, 50)))[0]
    values = jnp.logspace(-4, 0, 50)
    block = (basis * values) @ basis.T
    root = (basis * values**-0.5) @ basis.T
    block = lx.MatrixLinearOperator(
        0.5 * (block + block.T), lx.positive_semidefinite_tag
    )
    return block, jnp.sum(root, 1)


def test_a_large_block_diagonal_keeps_its_direct_solves():
    block, expected = _stored_block()
    A = gaussx_linalg.BlockDiag(*[block] * 22)
    assert not is_large_matrix_free(A)
    rhs = jnp.ones((1100, 1))
    got = jax.jit(gaussx_linalg.sqrt_inv_matmul)(A, rhs)
    assert jnp.allclose(got[:50, 0], expected, rtol=2e-2, atol=2e-2)


def test_a_stored_block_keeps_its_direct_solve_next_to_a_matrix_free_one():
    block, expected = _stored_block()
    mixed = gaussx_linalg.BlockDiag(block, _ring(1100))
    assert is_large_matrix_free(mixed)
    got = gaussx_linalg.sqrt_inv_matmul(mixed, jnp.ones((1150, 1)))
    assert jnp.allclose(got[:50, 0], expected, rtol=2e-2, atol=2e-2)
    # the ring times a constant is 2.5 times it
    assert jnp.allclose(got[50:], 2.5**-0.5, atol=_tol())


def test_a_small_loss_has_the_same_relative_gradient():
    rhs = jr.normal(jr.key(1), (1100, 1))
    weights = jnp.roll(rhs, 1)

    @jax.jit
    @jax.grad
    def slope(scale, size):
        A = _ring(1100)
        operator = lx.FunctionLinearOperator(
            lambda v: scale * A.mv(v), A.in_structure(), lx.positive_semidefinite_tag
        )
        return size * jnp.sum(gaussx_linalg.sqrt_inv_matmul(operator, rhs) * weights)

    assert jnp.allclose(slope(1.0, 1e-9) / 1e-9, slope(1.0, 1.0), rtol=1e-3)
