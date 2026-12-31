"""Tests for the Takahashi selected inverse (G4)."""

from __future__ import annotations

import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg import SparseOperator
from gaussx_linalg._sparse._takahashi import takahashi


@pytest.mark.parametrize(
    ("ordering", "banded", "fixed_effect", "border"),
    [
        ("natural", True, False, 0),
        ("natural", False, False, 0),
        ("rcm", True, False, 0),
        ("rcm", False, False, 0),
        ("rcm", False, True, 0),
        ("natural", True, True, 1),
        ("natural", True, True, 3),
        ("natural", True, True, 20),  # a band of one block, a single node
    ],
)
def test_equals_dense_inverse_on_pattern_of_l(
    grid, symbolic_for, ordering, banded, fixed_effect, border
):
    op = grid(4, 5, fixed_effect=fixed_effect)
    sym = symbolic_for(op, ordering, banded=banded, border=border)
    factor = gaussx_linalg.sparse_cholesky(op, sym)
    Z = takahashi(sym, factor.values)
    inverse = np.linalg.inv(np.asarray(op.as_matrix())[np.ix_(sym.perm, sym.perm)])
    np.testing.assert_allclose(Z, inverse[sym.rowidx, sym.colidx], atol=1e-12)


@pytest.mark.parametrize("symmetric", [True, False])
def test_selected_inverse_in_original_order(grid, symmetric):
    op = grid(4, 4, symmetric=symmetric, fixed_effect=True)
    selected = gaussx_linalg.sparse_cholesky(op).selected_inverse()
    assert isinstance(selected, SparseOperator)
    assert selected.pattern.symmetric
    inverse = np.linalg.inv(np.asarray(op.as_matrix()))
    rows, cols = selected.pattern.rows, selected.pattern.cols
    np.testing.assert_allclose(selected.values, inverse[rows, cols], atol=1e-12)
    # pattern(Q) ⊆ pattern(L + Lᵀ): every entry the logdet gradient needs.
    stored = set(zip(rows.tolist(), cols.tolist(), strict=True))
    lower = (
        np.maximum(op.pattern.rows, op.pattern.cols),
        np.minimum(op.pattern.rows, op.pattern.cols),
    )
    assert set(zip(lower[0].tolist(), lower[1].tolist(), strict=True)) <= stored


def test_diag_inv(grid):
    op = grid(5, 4)
    np.testing.assert_allclose(
        gaussx_linalg.sparse_cholesky(op).diag_inv(),
        np.diag(np.linalg.inv(np.asarray(op.as_matrix()))),
        atol=1e-12,
    )


def test_isolated_node(symbolic_for):
    # An IID block joined to two fixed effects, except node 0, which nothing
    # couples (an unobserved IID effect): it is a tree of its own, a bucket of
    # diagonal-only columns.
    n = 6
    linked = np.arange(1, n)
    rows = np.r_[np.arange(n + 2), linked, linked, n + 1]
    cols = np.r_[np.arange(n + 2), np.full(n - 1, n), np.full(n - 1, n + 1), n]
    values = np.r_[np.full(n + 2, 3.0), np.full(2 * n - 2, 0.3), 0.2]
    op = SparseOperator.from_coo(rows, cols, values, (n + 2, n + 2), symmetric=True)
    sym = symbolic_for(op, "natural", banded=False)
    factor = gaussx_linalg.sparse_cholesky(op, sym)
    Z = takahashi(sym, factor.values)
    inverse = np.linalg.inv(np.asarray(op.as_matrix())[np.ix_(sym.perm, sym.perm)])
    np.testing.assert_allclose(Z, inverse[sym.rowidx, sym.colidx], atol=1e-12)
