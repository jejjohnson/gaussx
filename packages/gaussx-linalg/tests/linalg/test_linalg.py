"""Tests for linear algebra sugar operations."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import (
    BlockDiag,
    Kronecker,
    LowRankUpdate,
    cov_transform,
    diag_conditional_variance,
    sandwich,
    solve_columns,
    solve_matrix,
    trace_product,
)
from gaussx_linalg._einx import rearrange
from gaussx_linalg._testing import random_pd_matrix, tree_allclose


def test_cov_transform_identity(getkey):
    """J=I should return Sigma unchanged."""
    N = 4
    mat = random_pd_matrix(getkey(), N)
    op = lx.MatrixLinearOperator(mat, lx.symmetric_tag)
    J = jnp.eye(N)
    result = cov_transform(J, op)
    assert tree_allclose(result.as_matrix(), mat, rtol=1e-5)


def test_cov_transform_rectangular(getkey):
    """J @ Sigma @ J^T for rectangular J."""
    N, M = 5, 3
    mat = random_pd_matrix(getkey(), N)
    op = lx.MatrixLinearOperator(mat, lx.symmetric_tag)
    J = jr.normal(getkey(), (M, N))
    result = cov_transform(J, op)
    expected = J @ mat @ J.T
    assert result.as_matrix().shape == (M, M)
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-5)


def test_cov_transform_symmetric(getkey):
    """Result should be symmetric when input is."""
    N = 4
    mat = random_pd_matrix(getkey(), N)
    op = lx.MatrixLinearOperator(mat, lx.symmetric_tag)
    J = jr.normal(getkey(), (3, N))
    result = cov_transform(J, op)
    r = result.as_matrix()
    assert tree_allclose(r, r.T, atol=1e-10)


def test_trace_product_matches_dense(getkey):
    """tr(A @ B) should match jnp.trace(A @ B)."""
    N = 5
    A_mat = jr.normal(getkey(), (N, N))
    B_mat = jr.normal(getkey(), (N, N))
    A = lx.MatrixLinearOperator(A_mat)
    B = lx.MatrixLinearOperator(B_mat)

    result = trace_product(A, B)
    expected = jnp.trace(A_mat @ B_mat)
    assert tree_allclose(result, expected, rtol=1e-5)


def test_trace_product_symmetric(getkey):
    """tr(Sigma @ Lambda) for PSD matrices."""
    N = 4
    S = random_pd_matrix(getkey(), N)
    L = random_pd_matrix(getkey(), N)
    result = trace_product(lx.MatrixLinearOperator(S), lx.MatrixLinearOperator(L))
    expected = jnp.trace(S @ L)
    assert tree_allclose(result, expected, rtol=1e-5)


def test_trace_product_identity(getkey):
    """tr(A @ I) = tr(A)."""
    N = 4
    A_mat = jr.normal(getkey(), (N, N))
    A = lx.MatrixLinearOperator(A_mat)
    I = lx.MatrixLinearOperator(jnp.eye(N))
    assert tree_allclose(trace_product(A, I), jnp.trace(A_mat), rtol=1e-6)


def test_diag_conditional_variance_basic(getkey):
    N, M = 6, 3
    K_XX_diag = jnp.abs(jr.normal(getkey(), (N,))) + 2.0
    K_XZ = jr.normal(getkey(), (N, M)) * 0.3
    A_X = jr.normal(getkey(), (N, M)) * 0.3

    result = diag_conditional_variance(K_XX_diag, K_XZ, A_X)
    expected = jnp.clip(K_XX_diag - jnp.sum(A_X * K_XZ, axis=1), 0.0)
    assert tree_allclose(result, expected)


def test_diag_conditional_variance_nonneg(getkey):
    """Result should always be non-negative."""
    N, M = 10, 5
    K_XX_diag = jnp.abs(jr.normal(getkey(), (N,))) + 0.1
    K_XZ = jr.normal(getkey(), (N, M))
    A_X = jr.normal(getkey(), (N, M))
    result = diag_conditional_variance(K_XX_diag, K_XZ, A_X)
    assert jnp.all(result >= 0.0)


def test_diag_conditional_variance_zero_projection(getkey):
    """With A_X=0, should return K_XX_diag."""
    N, M = 5, 3
    K_XX_diag = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    K_XZ = jr.normal(getkey(), (N, M))
    A_X = jnp.zeros((N, M))
    result = diag_conditional_variance(K_XX_diag, K_XZ, A_X)
    assert tree_allclose(result, K_XX_diag)


def test_trace_product_diagonal_diagonal(getkey):
    """Both diagonal: should hit the structural path and match dense."""
    N = 4
    da = jr.normal(getkey(), (N,))
    db = jr.normal(getkey(), (N,))
    A = lx.DiagonalLinearOperator(da)
    B = lx.DiagonalLinearOperator(db)
    result = trace_product(A, B)
    expected = jnp.trace(jnp.diag(da) @ jnp.diag(db))
    assert tree_allclose(result, expected, rtol=1e-6)


def test_trace_product_diagonal_full(getkey):
    """Diagonal × general: contract via diag(B)."""
    N = 5
    d = jr.normal(getkey(), (N,))
    Bmat = jr.normal(getkey(), (N, N))
    A = lx.DiagonalLinearOperator(d)
    B = lx.MatrixLinearOperator(Bmat)
    result = trace_product(A, B)
    expected = jnp.trace(jnp.diag(d) @ Bmat)
    assert tree_allclose(result, expected, rtol=1e-6)


def test_trace_product_block_diag_matched(getkey):
    """Matched BlockDiag: sum of per-block trace_product."""
    from gaussx_linalg import BlockDiag

    A = BlockDiag(
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4))),
    )
    B = BlockDiag(
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4))),
    )
    expected = jnp.trace(A.as_matrix() @ B.as_matrix())
    assert tree_allclose(trace_product(A, B), expected, rtol=1e-5)


def test_trace_product_kronecker_matched(getkey):
    """Matched Kronecker: product of per-factor trace_product."""
    from gaussx_linalg import Kronecker

    A = Kronecker(
        lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
    )
    B = Kronecker(
        lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
    )
    expected = jnp.trace(A.as_matrix() @ B.as_matrix())
    assert tree_allclose(trace_product(A, B), expected, rtol=1e-5)


def test_cov_transform_diagonal_avoids_full_materialization(getkey):
    """DiagonalLinearOperator covariance: J diag(d) J^T should match dense."""
    N, M = 6, 3
    d = jnp.abs(jr.normal(getkey(), (N,))) + 0.1
    op = lx.DiagonalLinearOperator(d)
    J = jr.normal(getkey(), (M, N))
    expected = J @ jnp.diag(d) @ J.T
    assert tree_allclose(cov_transform(J, op).as_matrix(), expected, rtol=1e-5)


def test_sandwich_kronecker_matched(getkey):
    """Matched Kronecker operators should sandwich per factor."""
    from gaussx_linalg import Kronecker

    A = Kronecker(
        lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
    )
    P = Kronecker(
        lx.MatrixLinearOperator(random_pd_matrix(getkey(), 2)),
        lx.DiagonalLinearOperator(jnp.array([0.5, 1.0, 1.5])),
    )

    result = sandwich(A, P)
    expected = A.as_matrix() @ P.as_matrix() @ A.as_matrix().T
    assert isinstance(result, Kronecker)
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-6)


def test_sandwich_block_diag_matched(getkey):
    """Matched BlockDiag operators should sandwich block-by-block."""
    from gaussx_linalg import BlockDiag

    A = BlockDiag(
        lx.MatrixLinearOperator(jr.normal(getkey(), (2, 2))),
        lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3))),
    )
    P = BlockDiag(
        lx.MatrixLinearOperator(random_pd_matrix(getkey(), 2)),
        lx.DiagonalLinearOperator(jnp.array([0.5, 1.0, 1.5])),
    )

    result = sandwich(A, P)
    expected = A.as_matrix() @ P.as_matrix() @ A.as_matrix().T
    assert isinstance(result, BlockDiag)
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-6)


def test_sandwich_diagonal_left(getkey):
    """Diagonal A should scale rows/columns without materializing A."""
    N = 5
    d = jr.normal(getkey(), (N,))
    P_mat = random_pd_matrix(getkey(), N)
    A = lx.DiagonalLinearOperator(d)
    P = lx.MatrixLinearOperator(P_mat, lx.positive_semidefinite_tag)

    result = sandwich(A, P)
    expected = jnp.diag(d) @ P_mat @ jnp.diag(d)
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-6)


def test_sandwich_fallback_matches_dense(getkey):
    """Unsupported pairs should fall back to the dense sandwich."""
    A_mat = jr.normal(getkey(), (3, 5))
    P_mat = random_pd_matrix(getkey(), 5)
    A = lx.MatrixLinearOperator(A_mat)
    P = lx.MatrixLinearOperator(P_mat, lx.positive_semidefinite_tag)

    result = sandwich(A, P)
    expected = A_mat @ P_mat @ A_mat.T
    assert isinstance(result, lx.MatrixLinearOperator)
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-6)


def test_cov_transform_accepts_operator_map(getkey):
    """Operator-valued J should route through sandwich."""
    A_mat = jr.normal(getkey(), (3, 5))
    P_mat = random_pd_matrix(getkey(), 5)
    A = lx.MatrixLinearOperator(A_mat)
    P = lx.MatrixLinearOperator(P_mat, lx.positive_semidefinite_tag)

    result = cov_transform(A, P)
    expected = A_mat @ P_mat @ A_mat.T
    assert tree_allclose(result.as_matrix(), expected, rtol=1e-6)


def test_sandwich_jit_vmap_grad(getkey):
    """sandwich should compose with JAX transforms."""
    P_mat = random_pd_matrix(getkey(), 4)
    P = lx.MatrixLinearOperator(P_mat, lx.positive_semidefinite_tag)
    ds = jnp.stack(
        [
            jnp.array([1.0, 2.0, 3.0, 4.0]),
            jnp.array([0.5, 1.5, 2.5, 3.5]),
        ]
    )

    def total(d):
        A = lx.DiagonalLinearOperator(d)
        return jnp.sum(sandwich(A, P).as_matrix())

    values = jax.jit(jax.vmap(total))(ds)
    grads = jax.vmap(jax.grad(total))(ds)

    assert values.shape == (2,)
    assert grads.shape == ds.shape
    assert jnp.all(jnp.isfinite(values))
    assert jnp.all(jnp.isfinite(grads))


# ---------------------------------------------------------------------------
# trace_product: LowRankUpdate fast path
#
# Pinned keys: the operators are incidental, the check is exact agreement with
# the dense trace.
# ---------------------------------------------------------------------------


def _low_rank(key, n, k, base):
    k1, k2, k3 = jr.split(key, 3)
    from gaussx_linalg import LowRankUpdate

    return LowRankUpdate(
        base, jr.normal(k1, (n, k)), jr.normal(k2, (k,)), jr.normal(k3, (n, k))
    )


@pytest.mark.parametrize(
    "base_kind", ["zero", "diagonal", "dense"], ids=["zero", "diagonal", "dense"]
)
@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_trace_product_low_rank_matches_dense(base_kind):
    n = 9
    keys = jr.split(jr.key(0), 4)

    def base(key):
        if base_kind == "zero":
            return lx.DiagonalLinearOperator(jnp.zeros(n))
        if base_kind == "diagonal":
            return lx.DiagonalLinearOperator(jr.normal(key, (n,)))
        return lx.MatrixLinearOperator(jr.normal(key, (n, n)))

    A = _low_rank(keys[0], n, 3, base(keys[1]))
    B = _low_rank(keys[2], n, 4, base(keys[3]))
    expected = jnp.trace(A.as_matrix() @ B.as_matrix())
    assert jnp.allclose(trace_product(A, B), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.slow
def test_trace_product_low_rank_is_jittable_and_differentiable():
    n = 7
    keys = jr.split(jr.key(1), 2)
    base = lx.DiagonalLinearOperator(jnp.zeros(n))
    A = _low_rank(keys[0], n, 2, base)
    B = _low_rank(keys[1], n, 3, base)

    def f(scale):
        from gaussx_linalg import LowRankUpdate

        A_scaled = LowRankUpdate(A.base, A.U, scale * A.d, A.V)
        return trace_product(A_scaled, B)

    def f_dense(scale):
        A_mat = A.as_matrix() * scale
        return jnp.trace(A_mat @ B.as_matrix())

    assert jnp.allclose(jax.jit(f)(2.0), f_dense(2.0), rtol=1e-10)
    assert jnp.allclose(jax.grad(f)(2.0), jax.grad(f_dense)(2.0), rtol=1e-10)


# ---------------------------------------------------------------------------
# solve_matrix keeps structure (gh-356)
# ---------------------------------------------------------------------------


def _psd(key, n):
    return lx.MatrixLinearOperator(
        random_pd_matrix(key, n), lx.positive_semidefinite_tag
    )


@pytest.mark.parametrize(
    ("cls", "build"),
    [
        pytest.param(
            LowRankUpdate,
            lambda k: LowRankUpdate(
                lx.DiagonalLinearOperator(jnp.ones(6)),
                jr.normal(k, (6, 2)),
                jnp.ones(2),
                tags=lx.positive_semidefinite_tag,
            ),
            id="low_rank_update",
        ),
        pytest.param(
            Kronecker,
            lambda k: Kronecker(_psd(jr.fold_in(k, 0), 2), _psd(jr.fold_in(k, 1), 3)),
            id="kronecker",
        ),
        pytest.param(
            BlockDiag,
            lambda k: BlockDiag(_psd(jr.fold_in(k, 0), 2), _psd(jr.fold_in(k, 1), 4)),
            id="block_diag",
        ),
    ],
)
def test_solve_matrix_structured_does_not_materialise(monkeypatch, cls, build):
    op = build(jr.key(0))
    assert lx.is_positive_semidefinite(op)
    B = jr.normal(jr.key(1), (op.in_size(), 3))
    expected = jnp.linalg.solve(op.as_matrix(), B)

    def _forbidden(self):
        raise AssertionError(f"{cls.__name__}.as_matrix called")

    monkeypatch.setattr(cls, "as_matrix", _forbidden)
    X = solve_matrix(op, B)
    X_cols = solve_columns(op, B)
    monkeypatch.undo()
    assert tree_allclose(X, X_cols)
    assert tree_allclose(X, expected)


@pytest.mark.parametrize("tagged", [False, True])
def test_solve_matrix_dense_factors_once(tagged):
    op = _psd(jr.key(0), 4)
    if tagged:
        op = lx.TaggedLinearOperator(op, lx.positive_semidefinite_tag)
    B = jr.normal(jr.key(1), (4, 5))
    jaxpr = str(jax.make_jaxpr(lambda b: solve_matrix(op, b))(B))
    assert len(re.findall(r"= cholesky\b", jaxpr)) == 1
    assert tree_allclose(solve_matrix(op, B), jnp.linalg.solve(op.as_matrix(), B))


def test_solve_matrix_scaled_dense_factors_once():
    """Scalar wrappers of a dense operator keep the single factorisation."""
    op = lx.TaggedLinearOperator(2.0 * _psd(jr.key(0), 4), lx.positive_semidefinite_tag)
    B = jr.normal(jr.key(1), (4, 5))
    jaxpr = str(jax.make_jaxpr(lambda b: solve_matrix(op, b))(B))
    assert len(re.findall(r"= cholesky\b", jaxpr)) == 1
    assert tree_allclose(solve_matrix(op, B), jnp.linalg.solve(op.as_matrix(), B))


def test_solve_matrix_gram_of_rectangular_factors():
    """A square PSD composition of rectangular factors is factored whole."""
    A = jr.normal(jr.key(0), (6, 3))
    gram = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(rearrange(A, "n i -> i n"))
        @ lx.MatrixLinearOperator(A),
        lx.positive_semidefinite_tag,
    )
    B = jr.normal(jr.key(1), (3, 2))
    expected = jnp.linalg.solve(gram.as_matrix(), B)
    assert tree_allclose(solve_matrix(gram, B), expected)
