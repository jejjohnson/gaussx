"""Tests for the Nyström-plus-diagonal FITC preconditioner (gh-824).

P = U Uᵀ + diag(r + λ), U = K_XZ L_ZZ⁻ᵀ, r = max(diag(K_XX − U Uᵀ), 0). Every
check compares against P built densely from the same kernel matrices.
"""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._einx import rearrange
from gaussx_linalg._testing import assert_sample_moments, dense_inv, dense_logdet


_N, _R = 40, 8
_PSD = lx.positive_semidefinite_tag


def _matern32(lengthscale, variance=1.0):
    """Matérn-3/2 Gram function k(X₁, X₂)."""

    def kernel(left, right):
        gaps = einx.subtract("n d, m d -> n m d", left, right)
        # r², with a floor so that √ has a finite gradient at r = 0
        squared = einx.sum("n m [d]", gaps**2) + 1e-12
        # √3 r / ℓ
        scaled = jnp.sqrt(3.0) * jnp.sqrt(squared) / lengthscale
        return variance * (1.0 + scaled) * jnp.exp(-scaled)

    return kernel


def _inputs(n=_N, r=_R):
    """Inputs X on [0, 1] and every (n / r)-th point as Z."""
    X = rearrange(jnp.linspace(0.0, 1.0, n), "n -> n 1")
    return X, X[:: n // r]


def _system(kernel, X, diagonal):
    """A = K_XX + diag(λ), split-able by `gaussx_linalg.split_diagonal`."""
    return lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(kernel(X, X)) + lx.DiagonalLinearOperator(diagonal),
        _PSD,
    )


def _dense_p(kernel, X, Z, diagonal, jitter=1e-6):
    """P = Q + diag(max(diag(K − Q), 0) + λ) from dense matrices."""
    inducing = kernel(Z, Z) + jitter * jnp.eye(Z.shape[0], dtype=X.dtype)
    cross = kernel(X, Z)
    # Q = K_XZ (K_ZZ + β I)⁻¹ K_ZX
    nystrom = cross @ jnp.linalg.solve(inducing, cross.T)
    residual = jnp.maximum(jnp.diag(kernel(X, X)) - jnp.diag(nystrom), 0.0)
    return nystrom + jnp.diag(residual + diagonal)


def _rtol(dtype):
    # Woodbury against a dense inverse of a matrix with κ ~ 1e2: ~1e-12 in
    # float64; float32 round-off on the k × k capacitance is ~1e-5.
    return 1e-5 if dtype == jnp.float64 else 1e-3


@pytest.mark.slow
def test_inverse_matches_the_dense_inverse(getkey):
    kernel = _matern32(0.3)
    X, Z = _inputs()
    diagonal = jnp.linspace(0.1, 0.5, _N, dtype=X.dtype)
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
    system = _system(kernel, X, diagonal)
    dense = _dense_p(kernel, X, Z, diagonal)
    vector = jr.normal(getkey(), (_N,), dtype=X.dtype)
    got = pre.as_operator(system).mv(vector)
    expected = dense_inv(lx.MatrixLinearOperator(dense)) @ vector
    assert jnp.allclose(got, expected, rtol=_rtol(X.dtype), atol=_rtol(X.dtype))
    assert lx.is_positive_semidefinite(pre.as_operator(system))


@pytest.mark.slow
def test_logdet_matches_both_dense_forms():
    kernel = _matern32(0.3)
    X, Z = _inputs()
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z, diagonal_shift=0.2)
    dense = _dense_p(kernel, X, Z, jnp.full(_N, 0.2, dtype=X.dtype))
    tolerance = _rtol(X.dtype)
    expected = dense_logdet(lx.MatrixLinearOperator(dense))
    assert jnp.allclose(pre.logdet(), expected, rtol=tolerance)
    # log det P = −log det M⁻¹
    inverse_logdet = dense_logdet(
        lx.MatrixLinearOperator(pre.as_operator().as_matrix())
    )
    assert jnp.allclose(pre.logdet(), -inverse_logdet, rtol=tolerance)
    assert jnp.allclose(pre.approximation().as_matrix(), dense, rtol=tolerance)


@pytest.mark.x64_only(reason="rtol=1e-6 round trip needs float64")
def test_full_rank_at_the_inputs_reproduces_the_system():
    """r = n, Z = X: Q = K_XX up to the jitter, r ≈ 0, so P = K + Λ."""
    kernel = _matern32(0.3)
    X, _ = _inputs(n=12)
    diagonal = jnp.linspace(0.1, 0.5, 12)
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(
        kernel, X, X, diagonal_shift=diagonal, jitter=1e-12
    )
    expected = kernel(X, X) + jnp.diag(diagonal)
    assert jnp.allclose(pre.approximation().as_matrix(), expected, rtol=1e-6)


@pytest.mark.slow
def test_shift_none_reads_each_system():
    """One object, two diagonals, two preconditioners, also under jit."""
    kernel = _matern32(0.3)
    X, Z = _inputs()
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
    vector = jnp.ones(_N, dtype=X.dtype)

    def apply(diagonal):
        return pre.as_operator(_system(kernel, X, diagonal)).mv(vector)

    small = jnp.full(_N, 0.1, dtype=X.dtype)
    large = jnp.full(_N, 2.0, dtype=X.dtype)
    eager_small, eager_large = apply(small), apply(large)
    assert not jnp.allclose(eager_small, eager_large)
    tolerance = _rtol(X.dtype)
    for diagonal, eager in ((small, eager_small), (large, eager_large)):
        expected = jnp.linalg.solve(_dense_p(kernel, X, Z, diagonal), vector)
        assert jnp.allclose(eager, expected, rtol=tolerance, atol=tolerance)
        # the diagonal traced through jit
        assert jnp.allclose(
            jax.jit(apply)(diagonal), eager, rtol=tolerance, atol=tolerance
        )


def test_shift_none_without_a_splittable_system_raises():
    kernel = _matern32(0.3)
    X, Z = _inputs()
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
    with pytest.raises(ValueError, match="needs the system operator"):
        pre.as_operator()
    unsplittable = lx.MatrixLinearOperator(kernel(X, X), _PSD)
    with pytest.raises(ValueError, match="split_diagonal"):
        pre.logdet(unsplittable)


def test_residual_is_clamped_at_zero():
    """A Q larger than K on the diagonal gives r = 0, not a negative D."""
    U = jnp.ones((4, 2))
    pre = gaussx_linalg.FITCPreconditioner.from_factors(
        U, jnp.ones(4), diagonal_shift=0.1
    )
    assert jnp.array_equal(pre.prior_residual, jnp.zeros(4))
    draws = pre.sample(jr.key(0), shape=(3,))
    assert draws.shape == (3, 4)
    assert jnp.all(jnp.isfinite(draws))


@pytest.mark.slow
def test_supports_slq_and_works_inside_bbmm(getkey):
    """BBMM's shared pass takes P's probes, log det P and P⁻¹."""
    kernel = _matern32(0.3)
    X, Z = _inputs()
    diagonal = jnp.full(_N, 0.2, dtype=X.dtype)
    system = _system(kernel, X, diagonal)
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
    assert pre.supports_slq()
    rhs = jr.normal(getkey(), (_N, 1), dtype=X.dtype)
    quadratic, _ = gaussx_linalg.inv_quad_logdet(
        system, rhs, strategy=gaussx_linalg.BBMMSolver(preconditioner=pre), key=getkey()
    )
    dense = kernel(X, X) + jnp.diag(diagonal)
    expected = rhs[:, 0] @ jnp.linalg.solve(dense, rhs[:, 0])
    assert jnp.allclose(quadratic, expected, rtol=1e-3)


@pytest.mark.slow
def test_grad_jit_vmap_over_the_lengthscale(getkey):
    """vᵀ P⁻¹ v + log det P, differentiated in ℓ, matches the dense P."""
    X, Z = _inputs()
    diagonal = jnp.full(_N, 0.2, dtype=X.dtype)
    vector = jr.normal(getkey(), (_N,), dtype=X.dtype)

    def loss(lengthscale):
        kernel = _matern32(lengthscale)
        pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
        system = _system(kernel, X, diagonal)
        return vector @ pre.as_operator(system).mv(vector) + pre.logdet(system)

    def dense_loss(lengthscale):
        dense = _dense_p(_matern32(lengthscale), X, Z, diagonal)
        return vector @ jnp.linalg.solve(dense, vector) + jnp.linalg.slogdet(dense)[1]

    lengthscale = jnp.asarray(0.3, dtype=X.dtype)
    tolerance = _rtol(X.dtype)
    got = jax.jit(jax.grad(loss))(lengthscale)
    expected = jax.grad(dense_loss)(lengthscale)
    assert jnp.isfinite(got)
    assert jnp.allclose(got, expected, rtol=tolerance)
    lengthscales = jnp.asarray([0.2, 0.3, 0.5], dtype=X.dtype)
    batched = jax.vmap(loss)(lengthscales)
    looped = jnp.stack([dense_loss(value) for value in lengthscales])
    assert jnp.allclose(batched, looped, rtol=tolerance)


@pytest.mark.slow
def test_sample_moments_match_p():
    kernel = _matern32(0.3)
    X, Z = _inputs(n=12, r=4)
    diagonal = jnp.linspace(0.1, 0.5, 12, dtype=X.dtype)
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(
        kernel, X, Z, diagonal_shift=diagonal
    )
    draws = pre.sample(jr.key(0), shape=(20000,))
    # 7σ of each moment estimator's own sampling distribution (gh-220)
    assert_sample_moments(
        draws, jnp.zeros(12, dtype=X.dtype), _dense_p(kernel, X, Z, diagonal)
    )


@pytest.mark.slow
@pytest.mark.parametrize("lazy", [False, True])
def test_fitc_beats_unpreconditioned_cg(lazy):
    """Matérn-3/2, n = 512, small noise: the iteration count is the signal."""
    n, rank = 512, 64
    X = jr.uniform(jr.key(0), (n, 1), dtype=jnp.zeros(()).dtype)
    Z = X[jr.choice(jr.key(1), n, (rank,), replace=False)]
    kernel = _matern32(0.2)
    diagonal = jnp.full(n, 1e-2, dtype=X.dtype)
    system = _system(kernel, X, diagonal)
    pre = gaussx_linalg.FITCPreconditioner.from_kernel(kernel, X, Z)
    if lazy:
        pre = gaussx_linalg.FITCPreconditioner.lazy(rank)
    vector = jr.normal(jr.key(2), (n,), dtype=X.dtype)
    dense = lx.MatrixLinearOperator(kernel(X, X) + jnp.diag(diagonal), _PSD)

    def steps(options):
        solution = lx.linear_solve(
            dense,
            vector,
            lx.CG(rtol=1e-6, atol=1e-6, max_steps=20 * n),
            options=options,
            throw=False,
        )
        return int(solution.stats["num_steps"])

    plain = steps({})
    preconditioned = steps({"preconditioner": pre.as_operator(system)})
    assert preconditioned * 2 <= plain, (preconditioned, plain)


class _EntriesOnly(lx.AbstractLinearOperator):
    """A kernel matrix that can be applied and read by entry, never built."""

    lengthscale: jax.Array
    X: jax.Array

    def mv(self, vector):
        return _matern32(self.lengthscale)(self.X, self.X) @ vector

    def as_matrix(self):
        raise AssertionError("the kernel part was densified")

    def transpose(self):
        return self

    def in_structure(self):
        return jax.ShapeDtypeStruct((self.X.shape[0],), self.X.dtype)

    def out_structure(self):
        return self.in_structure()


@gaussx_linalg.submatrix.register(_EntriesOnly)
def _(operator, row_idx, col_idx):
    X = operator.X
    return _matern32(operator.lengthscale)(X[row_idx], X[col_idx])


for _predicate in (lx.is_symmetric, lx.is_positive_semidefinite):
    _predicate.register(_EntriesOnly)(lambda _operator: True)
for _predicate in (lx.is_diagonal, lx.is_negative_semidefinite):
    _predicate.register(_EntriesOnly)(lambda _operator: False)


def test_lazy_equals_from_kernel_at_the_drawn_rows():
    """The same P as from the kernel function, for a dense and a matrix-free K."""
    key, n = jr.key(3), 30
    X = _inputs(n)[0]
    diagonal = jnp.linspace(0.1, 0.5, n, dtype=X.dtype)
    drawn = X[jr.choice(key, n, (_R,), replace=False)]
    expected = gaussx_linalg.FITCPreconditioner.from_kernel(
        _matern32(0.3), X, drawn, diagonal_shift=diagonal
    ).approximation()
    lazy = gaussx_linalg.FITCPreconditioner.lazy(_R, key=key)
    matrix_free = _EntriesOnly(jnp.asarray(0.3, X.dtype), X)
    noise = lx.DiagonalLinearOperator(diagonal)
    # a prior with its own jitter is one tagged summand; the jitter counts as noise
    half = lx.DiagonalLinearOperator(0.5 * diagonal)
    nested = lx.TaggedLinearOperator(matrix_free + half, _PSD) + half
    for system in (_system(_matern32(0.3), X, diagonal), matrix_free + noise, nested):
        got = lazy.approximation(lx.TaggedLinearOperator(system, _PSD))
        assert jnp.allclose(
            got.as_matrix(), expected.as_matrix(), rtol=0, atol=10 * _rtol(X.dtype)
        )


def test_lazy_does_not_depend_on_the_units():
    """s K + s diag(λ) has the preconditioner s P, also far below the jitter 1e-6."""
    X = _inputs(30)[0]
    lazy = gaussx_linalg.FITCPreconditioner.lazy(_R)
    diagonal = jnp.full(30, 0.1, X.dtype)

    def dense(scale):
        system = _system(_matern32(0.3, scale), X, scale * diagonal)
        return lazy.approximation(system).as_matrix() / scale

    assert jnp.allclose(dense(1e-8), dense(1.0), rtol=0, atol=10 * _rtol(X.dtype))


def test_lazy_reads_a_kronecker_kernel_by_entry():
    """A grid of two matrix-free factors, neither of them built."""
    X, T = _inputs(6, 1)[0], _inputs(5, 1)[0]
    grid = gaussx_linalg.Kronecker(
        _EntriesOnly(jnp.asarray(0.3, X.dtype), X),
        _EntriesOnly(jnp.asarray(0.5, X.dtype), T),
    )
    K = jnp.kron(_matern32(0.3)(X, X), _matern32(0.5)(T, T))
    system = lx.TaggedLinearOperator(
        grid + lx.DiagonalLinearOperator(jnp.ones(30, X.dtype)), _PSD
    )
    P = gaussx_linalg.FITCPreconditioner.lazy(_R).approximation(system).as_matrix()
    tolerance = 10 * _rtol(X.dtype)
    # P equals A on the diagonal, and K on the rows it drew
    assert jnp.allclose(jnp.diag(P), jnp.diag(K) + 1.0, atol=tolerance)
    drawn = jr.choice(jr.PRNGKey(0), 30, (_R,), replace=False)
    off_diagonal = ~jnp.eye(30, dtype=bool)[drawn]
    gap = jnp.where(off_diagonal, P[drawn] - K[drawn], 0.0)
    assert jnp.allclose(gap, 0.0, atol=tolerance)


def test_lazy_errors():
    lazy = gaussx_linalg.FITCPreconditioner.lazy(5)
    X = _inputs(8)[0]
    matrix = lx.MatrixLinearOperator(_matern32(0.3)(X, X), _PSD)
    noise = lx.DiagonalLinearOperator(jnp.ones(8, X.dtype))
    with pytest.raises(ValueError, match="requires the system"):
        lazy.as_operator()
    with pytest.raises(ValueError, match="no kernel part plus a diagonal"):
        lazy.as_operator(matrix)
    with pytest.raises(ValueError, match="exceeds the 8 rows"):
        gaussx_linalg.FITCPreconditioner.lazy(9).as_operator(matrix + noise)
    function = lx.FunctionLinearOperator(matrix.mv, matrix.in_structure(), _PSD)
    with pytest.raises(ValueError, match="no rule for FunctionLinearOperator"):
        lazy.as_operator(function + noise)
    with pytest.raises(ValueError, match="at least 1"):
        gaussx_linalg.FITCPreconditioner.lazy(0)
    with pytest.raises(ValueError, match="or neither"):
        gaussx_linalg.FITCPreconditioner(U=jnp.ones((8, 2)))
    with pytest.raises(ValueError, match="must be None"):
        gaussx_linalg.FITCPreconditioner(diagonal_shift=jnp.asarray(5.0))
