"""Tests for svd primitive."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import BlockDiag, Kronecker, svd, svd_with_info
from gaussx_linalg._einx import einsum
from gaussx_linalg._testing import random_pd_matrix, tree_allclose


def test_svd_diagonal():
    d = jnp.array([3.0, -1.0, 2.0])
    op = lx.DiagonalLinearOperator(d)
    U, s, Vt = svd(op)
    # s should be abs(d)
    assert tree_allclose(s, jnp.abs(d))
    # Reconstruct
    reconstructed = U @ jnp.diag(s) @ Vt
    assert tree_allclose(reconstructed, jnp.diag(d), rtol=1e-5)


def test_svd_dense(getkey):
    mat = jr.normal(getkey(), (4, 4)) + 2 * jnp.eye(4)
    op = lx.MatrixLinearOperator(mat)
    U, s, Vt = svd(op)
    reconstructed = U @ jnp.diag(s) @ Vt
    assert tree_allclose(reconstructed, mat, rtol=1e-4)


def test_svd_rectangular(getkey):
    mat = jr.normal(getkey(), (3, 5))
    op = lx.MatrixLinearOperator(mat)
    U, s, Vt = svd(op)
    reconstructed = U @ jnp.diag(s) @ Vt
    assert tree_allclose(reconstructed, mat, rtol=1e-4)


# ---------------------------------------------------------------------------
# rank: exact structured decomposition first, then the top-k (gh-383)
# ---------------------------------------------------------------------------


def _psd(key, n):
    return lx.MatrixLinearOperator(
        random_pd_matrix(key, n), lx.positive_semidefinite_tag
    )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda: Kronecker(_psd(jr.key(0), 3), _psd(jr.key(1), 4)), id="kronecker"
        ),
        pytest.param(
            lambda: BlockDiag(
                lx.DiagonalLinearOperator(jnp.arange(1.0, 7.0)),
                lx.DiagonalLinearOperator(-jnp.arange(1.0, 7.0)),
            ),
            id="block_diag",
        ),
        pytest.param(
            lambda: lx.DiagonalLinearOperator(jnp.array([3.0, -1.0, 6.0, 2.0, -5.0])),
            id="diagonal",
        ),
        pytest.param(
            lambda: lx.TaggedLinearOperator(
                Kronecker(_psd(jr.key(0), 3), _psd(jr.key(1), 4)),
                lx.positive_semidefinite_tag,
            ),
            id="tagged_kronecker",
        ),
    ],
)
def test_svd_rank_structured_is_exact_top_k(build):
    op = build()
    k = 2
    U, s, Vt = svd(op, rank=k)
    assert U.shape == (op.out_size(), k)
    assert s.shape == (k,)
    assert Vt.shape == (k, op.in_size())
    top = jnp.linalg.svd(op.as_matrix(), compute_uv=False)[:k]
    assert tree_allclose(s, top)
    # The truncated factors reproduce the top-k action exactly.
    dense_k = einsum(U * s, Vt, "m k, k n -> m n")
    U_ref, s_ref, Vt_ref = jnp.linalg.svd(op.as_matrix())
    expected = einsum(U_ref[:, :k] * s_ref[:k], Vt_ref[:k], "m k, k n -> m n")
    assert tree_allclose(dense_k, expected)


def test_svd_rank_dense_shape():
    op = _psd(jr.key(2), 12)
    U, s, Vt = svd(op, rank=2)
    assert (U.shape, s.shape, Vt.shape) == ((12, 2), (2,), (2, 12))


def test_svd_rank_dense_full_rank_matches_dense_svd():
    # A truncation to K = N is the full decomposition: the Golub-Kahan
    # estimate with N steps reproduces the dense singular values and A.
    A = random_pd_matrix(jr.key(2), 6)
    U, s, Vt = svd(lx.MatrixLinearOperator(A), rank=6)
    assert tree_allclose(s, jnp.linalg.svd(A, compute_uv=False))
    assert tree_allclose(einsum(U * s, Vt, "m k, k n -> m n"), A)


# ---------------------------------------------------------------------------
# rank: enough Krylov depth for every returned value (gh-1032)
# ---------------------------------------------------------------------------


def _with_spectrum(values, m, n):
    left = jnp.linalg.qr(jr.normal(jr.key(0), (m, len(values))))[0]
    right = jnp.linalg.qr(jr.normal(jr.key(1), (n, len(values))))[0]
    return (left * values) @ right.T


@pytest.mark.parametrize("shape", [(60, 60), (80, 50), (50, 80)])
def test_partial_values_have_converged(shape):
    values = 0.9 ** jnp.arange(50)
    A = lx.MatrixLinearOperator(_with_spectrum(values, *shape))
    U, s, Vt, info = svd_with_info(A, rank=5)
    # the residual, checked at √ε, bounds the error of each value
    assert info.converged
    assert jnp.allclose(s, values[:5], rtol=1e-3)
    assert jnp.allclose(A.as_matrix() @ Vt.T, U * s, atol=1e-3)
    assert jnp.allclose(U.T @ A.as_matrix(), jnp.diag(s) @ Vt, atol=1e-3)


def test_slow_decay_is_reported_and_restarts_help():
    A = lx.MatrixLinearOperator(jnp.diag(jnp.arange(1.0, 81.0)))
    _, s, _, info = svd_with_info(A, rank=3)
    assert not info.converged and info.depth == 23
    _, s, _, info = svd_with_info(A, rank=3, max_oversample=77)
    assert info.converged
    assert jnp.allclose(s, jnp.array([80.0, 79.0, 78.0]), rtol=1e-4)
    with pytest.raises(Exception, match="did not reach rtol"):
        svd(A, rank=3, rtol=1e-3)


def test_partial_svd_of_a_low_rank_matrix():
    # depth 23 against rank 3: the Krylov space breaks down on the way
    matrix = _with_spectrum(jnp.array([3.0, 2.0, 1.0]), 30, 40)

    def rebuilt(scale):
        U, s, Vt = svd(lx.MatrixLinearOperator(scale * matrix), rank=5)
        return (U * s) @ Vt

    assert jnp.allclose(rebuilt(1.0), matrix, atol=1e-5)
    slope = jax.grad(lambda c: jnp.sum(rebuilt(c) ** 2))(1.0)
    assert jnp.allclose(slope, 2 * jnp.sum(matrix**2), rtol=1e-4)


def test_partial_gradient_equals_the_dense_one():
    matrix = _with_spectrum(0.7 ** jnp.arange(20), 25, 30)
    direction = jr.normal(jr.key(3), matrix.shape)

    def ours(t):
        return jnp.sum(svd(lx.MatrixLinearOperator(matrix + t * direction), rank=3)[1])

    def dense(t):
        moved = matrix + t * direction
        return jnp.sum(jnp.linalg.svd(moved, compute_uv=False)[:3])

    assert jnp.allclose(jax.grad(ours)(0.01), jax.grad(dense)(0.01), rtol=1e-2)


def test_full_rank_request_and_exact_structure():
    matrix = jr.normal(jr.key(0), (6, 9))
    _, s, _, info = svd_with_info(lx.MatrixLinearOperator(matrix), rank=6)
    assert info.depth == 6 and info.converged
    assert jnp.allclose(s, jnp.linalg.svd(matrix, compute_uv=False), atol=1e-5)
    diagonal = lx.DiagonalLinearOperator(jnp.array([3.0, -1.0, 2.0]))
    _, s, _, info = svd_with_info(diagonal, rank=2)
    assert info.depth == 0 and jnp.allclose(s, jnp.array([3.0, 2.0]))


@pytest.mark.parametrize("scale", [1e-22, 1e-12, 1e12, 1e22])
def test_partial_svd_at_any_scale(scale):
    """gh-1032: Lanczos on AᵀA squares the size of A, which under- or overflows."""
    dense = _with_spectrum(0.8 ** jnp.arange(30.0), 40, 30)
    A = lx.MatrixLinearOperator(dense * scale)
    _, s, _, info = svd_with_info(A, rank=3)
    assert info.converged
    assert jnp.allclose(s / scale, jnp.array([1.0, 0.8, 0.64]), rtol=1e-4)


def test_partial_gradient_of_low_rank_plus_noise():
    """Equal singular values beyond the top K do not enter its derivative."""
    B = jr.normal(jr.key(1), (30, 2)) * jnp.array([1.0, 0.7])
    M = B @ B.T / 6 + jnp.eye(30)
    direction = jr.normal(jr.key(2), (30, 30))

    def f(M, oversample=None):
        # The Krylov space closes at depth 3 here, where the gradient of the
        # vectors is finite but short (gh-1059); at full depth it is exact.
        U, s, Vt = svd(lx.MatrixLinearOperator(M), rank=2, oversample=oversample)
        return ((U * s) @ Vt)[0, 1]

    def exact(M):
        # M_2 = M P, P the projector on the top two eigenvectors of Mᵀ M; its
        # contour integral needs no eigenvectors: P = p(Mᵀ M) by a Riesz sum
        s = jnp.sort(jnp.linalg.svd(jax.lax.stop_gradient(M), compute_uv=False))
        gram = M.T @ M
        centre, radius = (s[-1] ** 2 + s[-2] ** 2) / 2, (s[-1] ** 2 - 1) / 2
        angles = 2 * jnp.pi * (jnp.arange(64) + 0.5) / 64
        steps = radius * jnp.exp(1j * angles)
        inverses = jax.vmap(
            lambda z: jnp.linalg.inv((centre + z) * jnp.eye(30) - gram)
        )(steps)
        P = jnp.real(jnp.tensordot(steps, inverses, 1)) / 64
        return (M @ P)[0, 1]

    assert jnp.all(jnp.isfinite(jax.jit(jax.grad(f))(M)))
    gradient = jax.jit(jax.grad(lambda M: f(M, oversample=28)))(M)
    _, slope = jax.jvp(jax.jit(exact), (M,), (direction,))
    assert jnp.allclose(jnp.sum(gradient * direction), slope, rtol=1e-3)
