"""Tests for the MaskedOperator."""

from __future__ import annotations

from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._operators import MaskedOperator
from gaussx_linalg._primitives._diag import diagonal_is_exact, matrix_free_diag
from gaussx_linalg._testing import (
    default_tolerances,
    random_kronecker_pd,
    random_pd_operator,
    tree_allclose,
)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_rejects_non_square_base(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 5)))
        mask = jnp.array([True, True, False])
        with pytest.raises(ValueError, match="square"):
            MaskedOperator(A, mask, mask)

    def test_rejects_wrong_mask_shape(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)))
        mask_bad = jnp.array([True, True, False])
        mask_ok = jnp.array([True, True, False, True])
        with pytest.raises(ValueError, match="shape"):
            MaskedOperator(A, mask_bad, mask_ok)


# ---------------------------------------------------------------------------
# mv correctness
# ---------------------------------------------------------------------------


class TestMv:
    def test_mv_matches_dense(self, getkey):
        A_mat = jr.normal(getkey(), (5, 5))
        A = lx.MatrixLinearOperator(A_mat)
        row_mask = jnp.array([True, True, False, True, False])
        col_mask = jnp.array([True, False, True, False, True])
        M = MaskedOperator(A, row_mask, col_mask)
        v = jr.normal(getkey(), (3,))
        assert tree_allclose(M.mv(v), M.as_matrix() @ v)

    @pytest.mark.slow
    def test_mv_symmetric_mask(self, getkey):
        A_mat = jr.normal(getkey(), (6, 6))
        A = lx.MatrixLinearOperator(A_mat)
        mask = jnp.array([True, False, True, True, False, True])
        M = MaskedOperator(A, mask, mask)
        v = jr.normal(getkey(), (4,))
        # Manual: A[mask][:, mask] @ v
        idx = jnp.where(mask)[0]
        expected = A_mat[jnp.ix_(idx, idx)] @ v
        assert tree_allclose(M.mv(v), expected)

    def test_mv_all_true(self, getkey):
        """All-true mask: mv matches base operator."""
        A_mat = jr.normal(getkey(), (4, 4))
        A = lx.MatrixLinearOperator(A_mat)
        mask = jnp.ones(4, dtype=bool)
        M = MaskedOperator(A, mask, mask)
        v = jr.normal(getkey(), (4,))
        assert tree_allclose(M.mv(v), A_mat @ v)

    def test_mv_with_diagonal_base(self, getkey):
        diag_vals = jr.normal(getkey(), (5,))
        A = lx.DiagonalLinearOperator(diag_vals)
        mask = jnp.array([True, False, True, True, False])
        M = MaskedOperator(A, mask, mask)
        v = jr.normal(getkey(), (3,))
        assert tree_allclose(M.mv(v), M.as_matrix() @ v)


# ---------------------------------------------------------------------------
# as_matrix
# ---------------------------------------------------------------------------


class TestAsMatrix:
    def test_as_matrix_subselects(self, getkey):
        A_mat = jr.normal(getkey(), (5, 5))
        A = lx.MatrixLinearOperator(A_mat)
        row_mask = jnp.array([True, True, False, False, True])
        col_mask = jnp.array([False, True, True, False, True])
        M = MaskedOperator(A, row_mask, col_mask)
        row_idx = jnp.where(row_mask)[0]
        col_idx = jnp.where(col_mask)[0]
        expected = A_mat[jnp.ix_(row_idx, col_idx)]
        assert tree_allclose(M.as_matrix(), expected)

    def test_symmetric_mask_of_symmetric_base(self, getkey):
        """Symmetric mask of symmetric base gives symmetric sub-matrix."""
        m = jr.normal(getkey(), (5, 5))
        A_mat = m + m.T
        A = lx.MatrixLinearOperator(A_mat, lx.symmetric_tag)
        mask = jnp.array([True, False, True, True, False])
        M = MaskedOperator(A, mask, mask)
        sub = M.as_matrix()
        assert tree_allclose(sub, sub.T)


# ---------------------------------------------------------------------------
# Transpose
# ---------------------------------------------------------------------------


class TestTranspose:
    def test_transpose(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (5, 5)))
        row_mask = jnp.array([True, True, False, True, False])
        col_mask = jnp.array([True, False, True, False, True])
        M = MaskedOperator(A, row_mask, col_mask)
        assert tree_allclose(M.T.as_matrix(), M.as_matrix().T)

    def test_transpose_mv(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (5, 5)))
        row_mask = jnp.array([True, True, False, True, False])
        col_mask = jnp.array([True, False, True, False, True])
        M = MaskedOperator(A, row_mask, col_mask)
        v = jr.normal(getkey(), (3,))
        assert tree_allclose(M.T.mv(v), M.as_matrix().T @ v)


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------


class TestTags:
    def test_not_symmetric_by_default(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)))
        mask = jnp.array([True, True, False, True])
        M = MaskedOperator(A, mask, mask)
        assert lx.is_symmetric(M) is False

    def test_symmetric_when_tagged(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)))
        mask = jnp.array([True, True, False, True])
        M = MaskedOperator(A, mask, mask, tags=lx.symmetric_tag)
        assert lx.is_symmetric(M) is True

    def test_not_diagonal(self, getkey):
        A = lx.DiagonalLinearOperator(jr.normal(getkey(), (4,)))
        mask = jnp.array([True, True, False, True])
        M = MaskedOperator(A, mask, mask)
        assert lx.is_diagonal(M) is False

    def test_psd_when_tagged(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)))
        mask = jnp.array([True, True, False, True])
        M = MaskedOperator(A, mask, mask, tags=lx.positive_semidefinite_tag)
        assert lx.is_positive_semidefinite(M) is True


# ---------------------------------------------------------------------------
# JAX transforms
# ---------------------------------------------------------------------------


class TestJAX:
    def test_jit(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (5, 5)))
        mask = jnp.array([True, True, False, True, False])
        M = MaskedOperator(A, mask, mask)
        v = jr.normal(getkey(), (3,))

        @eqx.filter_jit
        def f(op, v):
            return op.mv(v)

        assert tree_allclose(f(M, v), M.as_matrix() @ v)

    def test_vmap(self, getkey):
        A = lx.MatrixLinearOperator(jr.normal(getkey(), (5, 5)))
        mask = jnp.array([True, True, False, True, False])
        M = MaskedOperator(A, mask, mask)
        vs = jr.normal(getkey(), (8, 3))
        results = jax.vmap(M.mv)(vs)
        assert results.shape == (8, 3)
        assert tree_allclose(results[0], M.as_matrix() @ vs[0])

    def test_grad(self, getkey):
        v = jr.normal(getkey(), (3,))
        mask = jnp.array([True, True, False, True, False])

        def loss(a_mat):
            A = lx.MatrixLinearOperator(a_mat)
            M = MaskedOperator(A, mask, mask)
            return jnp.sum(M.mv(v) ** 2)

        def dense_loss(a_mat):
            idx = jnp.where(mask)[0]
            return jnp.sum((a_mat[jnp.ix_(idx, idx)] @ v) ** 2)

        A_mat = jr.normal(getkey(), (5, 5))
        g = jax.grad(loss)(A_mat)
        assert tree_allclose(g, jax.grad(dense_loss)(A_mat))


# ---------------------------------------------------------------------------
# masked_obs_covariance: R̃ = M R M + (I − M)
# ---------------------------------------------------------------------------


_OBS_MASK = jnp.array([True, False, True, True, False, True])


def _dense_covariance_cases():
    psd = lx.positive_semidefinite_tag
    block = random_pd_operator(jr.key(1), 4)
    other = random_pd_operator(jr.key(2), 2)
    return [
        pytest.param(lambda: random_pd_operator(jr.key(0), 6), id="dense"),
        pytest.param(
            lambda: lx.DiagonalLinearOperator(
                jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=jnp.result_type(float))
            ),
            id="diagonal",
        ),
        pytest.param(lambda: random_kronecker_pd(jr.key(3), (2, 3)), id="kronecker"),
        pytest.param(
            lambda: gaussx_linalg.BlockDiag(block, other, tags=psd), id="block_diag"
        ),
    ]


def _row_column_deleted(matrix, mask):
    """Dense reference: R_oo on o, the identity on u, no cross terms."""
    observed = jnp.flatnonzero(mask)
    reference = jnp.eye(matrix.shape[0], dtype=matrix.dtype)
    return reference.at[jnp.ix_(observed, observed)].set(
        matrix[jnp.ix_(observed, observed)]
    )


class TestMaskedObsCovariance:
    @pytest.mark.parametrize("build", _dense_covariance_cases())
    def test_matches_the_row_and_column_deleted_reference(self, build):
        R = build()
        masked = gaussx_linalg.masked_obs_covariance(R, _OBS_MASK)
        reference = _row_column_deleted(R.as_matrix(), _OBS_MASK)
        rtol, atol = default_tolerances(reference)
        assert jnp.allclose(masked.as_matrix(), reference, rtol=rtol, atol=atol)
        # r_u = 0, as the masked residual has
        residual = jnp.where(_OBS_MASK, jr.normal(jr.key(4), (6,), reference.dtype), 0)
        solved = gaussx_linalg.solve(masked, residual)
        expected = jnp.linalg.solve(reference, residual)
        assert jnp.allclose(solved, expected, rtol=100 * rtol, atol=100 * atol)
        assert jnp.allclose(solved[~_OBS_MASK], 0.0, atol=100 * atol)
        logdet = jnp.linalg.slogdet(reference)[1]
        assert jnp.allclose(
            gaussx_linalg.logdet(masked), logdet, rtol=100 * rtol, atol=atol
        )

    def test_a_float_mask_is_the_same_mask(self):
        R = random_pd_operator(jr.key(0), 6)
        by_bool = gaussx_linalg.masked_obs_covariance(R, _OBS_MASK).as_matrix()
        by_float = gaussx_linalg.masked_obs_covariance(
            R, _OBS_MASK.astype(jnp.result_type(float))
        ).as_matrix()
        assert jnp.array_equal(by_bool, by_float)

    def test_correlated_r_weights_by_the_observed_block(self):
        """vardax#189: ρ = 0.9 weights y₀ by R₀₀ = 1, not 1 / (1 − ρ²)."""
        R = lx.MatrixLinearOperator(
            jnp.array([[1.0, 0.9], [0.9, 1.0]]), lx.positive_semidefinite_tag
        )
        masked = gaussx_linalg.masked_obs_covariance(R, jnp.array([True, False]))
        solved = gaussx_linalg.solve(masked, jnp.array([1.0, 0.0]))
        assert jnp.allclose(solved, jnp.array([1.0, 0.0]))

    def test_structure_is_kept(self):
        tagged = lx.TaggedLinearOperator(
            lx.DiagonalLinearOperator(jnp.ones(6)), lx.positive_semidefinite_tag
        )
        assert isinstance(
            gaussx_linalg.masked_obs_covariance(tagged, _OBS_MASK),
            lx.DiagonalLinearOperator,
        )
        shaped = lx.DiagonalLinearOperator(2.0 * jnp.ones((2, 3)))
        masked = gaussx_linalg.masked_obs_covariance(
            shaped, jnp.ones((2, 3), dtype=bool)
        )
        assert masked.in_structure().shape == (2, 3)
        identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((6,), jnp.float32))
        assert gaussx_linalg.masked_obs_covariance(identity, _OBS_MASK) is identity
        blocks = gaussx_linalg.BlockDiag(
            random_pd_operator(jr.key(1), 4), random_pd_operator(jr.key(2), 2)
        )
        assert isinstance(
            gaussx_linalg.masked_obs_covariance(blocks, _OBS_MASK),
            gaussx_linalg.BlockDiag,
        )

    def test_block_diag_of_diagonals_stays_psd_for_cg(self):
        dtype = jnp.result_type(float)
        psd = lx.positive_semidefinite_tag
        diagonal = jnp.array([1.0, 2.0, 3.0, 4.0], dtype)
        blocks = gaussx_linalg.BlockDiag(
            lx.TaggedLinearOperator(lx.DiagonalLinearOperator(diagonal), psd),
            random_pd_operator(jr.key(2), 2),
        )
        masked = gaussx_linalg.masked_obs_covariance(blocks, _OBS_MASK)
        assert lx.is_positive_semidefinite(masked)
        residual = jnp.where(_OBS_MASK, jnp.ones(6, dtype), 0)
        solved = gaussx_linalg.CGSolver(rtol=1e-5, atol=1e-5).solve(masked, residual)
        expected = gaussx_linalg.solve(masked, residual)
        assert jnp.allclose(solved, expected, rtol=1e-3, atol=1e-3)

    def test_lazy_path_never_materialises_r(self):
        R = random_kronecker_pd(jr.key(3), (2, 3))
        masked = gaussx_linalg.masked_obs_covariance(R, _OBS_MASK)
        assert lx.is_positive_semidefinite(masked)
        reference = _row_column_deleted(R.as_matrix(), _OBS_MASK)
        vector = jr.normal(jr.key(4), (6,), reference.dtype)
        with forbid_as_matrix(gaussx_linalg.Kronecker):
            applied = masked.mv(vector)
        rtol, atol = default_tolerances(reference)
        assert jnp.allclose(applied, reference @ vector, rtol=rtol, atol=atol)

    def test_all_zero_and_all_one_masks(self):
        R = random_pd_operator(jr.key(0), 6)
        rtol, atol = default_tolerances(R.as_matrix())
        none = gaussx_linalg.masked_obs_covariance(
            R, jnp.zeros(6, dtype=bool)
        ).as_matrix()
        assert jnp.allclose(none, jnp.eye(6), rtol=rtol, atol=atol)
        every = gaussx_linalg.masked_obs_covariance(
            R, jnp.ones(6, dtype=bool)
        ).as_matrix()
        assert jnp.allclose(every, R.as_matrix(), rtol=rtol, atol=atol)

    def test_non_finite_masked_entries_do_not_leak(self):
        matrix = jnp.array([[1.0, jnp.nan], [jnp.nan, jnp.nan]])
        masked = gaussx_linalg.masked_obs_covariance(
            lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag),
            jnp.array([True, False]),
        )
        assert jnp.array_equal(masked.as_matrix(), jnp.eye(2))
        diagonal = gaussx_linalg.masked_obs_covariance(
            lx.DiagonalLinearOperator(jnp.array([1.0, jnp.nan])),
            jnp.array([True, False]),
        )
        assert jnp.array_equal(diagonal.as_matrix(), jnp.eye(2))

    def test_wrong_mask_shape_raises(self):
        R = random_pd_operator(jr.key(0), 6)
        with pytest.raises(ValueError, match="mask has shape"):
            gaussx_linalg.masked_obs_covariance(R, jnp.ones(5, dtype=bool))

    @pytest.mark.parametrize("build", _dense_covariance_cases())
    def test_traced_mask_under_jit_and_vmap(self, build):
        R = build()
        vector = jnp.ones(6, dtype=R.in_structure().dtype)

        def apply(mask):
            return gaussx_linalg.masked_obs_covariance(R, mask).mv(vector)

        expected = apply(_OBS_MASK)
        rtol, atol = default_tolerances(expected)
        assert jnp.allclose(jax.jit(apply)(_OBS_MASK), expected, rtol=rtol, atol=atol)
        batched = jax.vmap(apply)(jnp.stack([_OBS_MASK, ~_OBS_MASK]))
        assert jnp.allclose(batched[0], expected, rtol=rtol, atol=atol)
        assert jnp.allclose(batched[1], apply(~_OBS_MASK), rtol=rtol, atol=atol)

    def test_gradient_matches_the_dense_reference(self):
        """∂/∂R of ½ rᵀ R̃⁻¹ r, by way of the operator and of the reference."""
        matrix = random_pd_operator(jr.key(0), 6).as_matrix()
        residual = jnp.where(_OBS_MASK, jnp.ones(6, dtype=matrix.dtype), 0)

        def through_operator(entries):
            operator = lx.MatrixLinearOperator(entries, lx.positive_semidefinite_tag)
            masked = gaussx_linalg.masked_obs_covariance(operator, _OBS_MASK)
            return 0.5 * residual @ gaussx_linalg.solve(masked, residual)

        def through_reference(entries):
            reference = _row_column_deleted(entries, _OBS_MASK)
            return 0.5 * residual @ jnp.linalg.solve(reference, residual)

        actual = jax.grad(through_operator)(matrix)
        expected = jax.grad(through_reference)(matrix)
        assert jnp.all(jnp.isfinite(actual))
        rtol, atol = default_tolerances(expected)
        assert jnp.allclose(actual, expected, rtol=100 * rtol, atol=100 * atol)


def forbid_as_matrix(cls):
    """Fail if an instance of ``cls`` is materialised inside the block."""
    return mock.patch.object(
        cls, "as_matrix", side_effect=AssertionError(f"{cls.__name__}.as_matrix")
    )


def test_as_matrix_of_a_kronecker_base_reads_only_the_kept_entries(getkey, monkeypatch):
    # rectangular factors: 2 × 3 and 3 × 2 make a square base
    left, right = jr.normal(getkey(), (2, 3)), jr.normal(getkey(), (3, 2))
    base = gaussx_linalg.Kronecker(
        lx.MatrixLinearOperator(left), lx.MatrixLinearOperator(right)
    )
    rows = jnp.array([True, False, True, True, False, True])
    cols = jnp.array([False, True, True, False, True, False])
    expected = jnp.kron(left, right)[rows][:, cols]

    def _forbidden(self):
        raise AssertionError("Kronecker.as_matrix called")

    monkeypatch.setattr(gaussx_linalg.Kronecker, "as_matrix", _forbidden)
    assert tree_allclose(MaskedOperator(base, rows, cols).as_matrix(), expected)


# ---------------------------------------------------------------------------
# Diagonal of a masked structured operator
# ---------------------------------------------------------------------------


def _forbid_dense(monkeypatch):
    def _forbidden(self):
        raise AssertionError("as_matrix called on a structured operator")

    monkeypatch.setattr(MaskedOperator, "as_matrix", _forbidden)
    monkeypatch.setattr(gaussx_linalg.Kronecker, "as_matrix", _forbidden)


class TestDiagonal:
    """``diag(A₀[m, m]) = diag(A₀)[m]``, read from the factors of ``A₀``."""

    mask = jnp.array([True, False, True, True, False, True])

    @pytest.mark.parametrize("under_jit", [False, True])
    def test_kronecker_base_is_exact_and_never_dense(
        self, getkey, monkeypatch, under_jit
    ):
        base = random_kronecker_pd(getkey(), (2, 3))
        masked = MaskedOperator(base, self.mask, self.mask)
        expected = jnp.diag(masked.as_matrix())
        _forbid_dense(monkeypatch)
        # under jit the masks are traced
        diagonal = (
            eqx.filter_jit(gaussx_linalg.diag) if under_jit else gaussx_linalg.diag
        )
        assert tree_allclose(diagonal(masked), expected)

    def test_stochastic_reads_a_closed_form_base_exactly(self):
        base = gaussx_linalg.Kronecker(
            gaussx_linalg.Toeplitz(jnp.array([2.0, 1.0])),
            gaussx_linalg.Toeplitz(jnp.array([3.0, 1.0, 0.5])),
        )
        masked = MaskedOperator(base, self.mask, self.mask)
        value, info = gaussx_linalg.diag_with_info(masked, stochastic=True)
        assert tree_allclose(value, jnp.full(4, 6.0))
        assert tree_allclose(info.stderr, jnp.zeros_like(value))

    def test_different_rows_and_columns_fall_back(self, getkey):
        """Equal counts but another set of columns: A_ii is off A₀'s diagonal."""
        base = random_kronecker_pd(getkey(), (2, 3))
        columns = jnp.array([True, True, False, True, True, False])
        masked = MaskedOperator(base, self.mask, columns)
        expected = jnp.diag(masked.as_matrix())
        assert tree_allclose(gaussx_linalg.diag(masked), expected)
        assert tree_allclose(matrix_free_diag(masked, estimate=False), expected)

    def test_matrix_free_base_takes_one_product_per_kept_row(self, getkey):
        matrix = random_pd_operator(getkey(), 6).as_matrix()
        base = lx.FunctionLinearOperator(
            lambda v: matrix @ v, jax.ShapeDtypeStruct((6,), matrix.dtype)
        )
        masked = MaskedOperator(base, self.mask, self.mask)
        assert not diagonal_is_exact(masked)
        expected = jnp.diag(matrix)[jnp.flatnonzero(self.mask)]
        assert tree_allclose(matrix_free_diag(masked, estimate=False), expected)

    def test_rank_zero_update_in_the_base(self):
        diagonal = jnp.arange(1.0, 7.0)
        base = gaussx_linalg.LowRankUpdate(
            lx.DiagonalLinearOperator(diagonal), jnp.zeros((6, 0)), jnp.zeros(0)
        )
        masked = MaskedOperator(base, self.mask, self.mask)
        expected = diagonal[jnp.flatnonzero(self.mask)]
        assert tree_allclose(matrix_free_diag(masked, estimate=False), expected)

    def test_partial_cholesky_pivots_on_the_exact_diagonal(self, getkey, monkeypatch):
        """At full rank the preconditioner of ``A₀[m, m] + σ² I`` is its inverse."""
        base = random_kronecker_pd(getkey(), (2, 3))
        masked = lx.TaggedLinearOperator(
            MaskedOperator(base, self.mask, self.mask), lx.positive_semidefinite_tag
        )
        noise = 0.1
        system = masked.as_matrix() + noise * jnp.eye(4)
        _forbid_dense(monkeypatch)
        assert diagonal_is_exact(masked)
        preconditioner = gaussx_linalg.PartialCholeskyPreconditioner.from_operator(
            masked, rank=4, shift=noise
        )
        rhs = jr.normal(getkey(), (4,))
        rtol, atol = default_tolerances(rhs.dtype)
        result = preconditioner.as_operator(masked).mv(rhs)
        assert jnp.allclose(system @ result, rhs, rtol=100 * rtol, atol=100 * atol)
