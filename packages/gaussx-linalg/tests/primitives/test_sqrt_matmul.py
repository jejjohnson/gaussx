"""Tests for the contour-integral square-root matrix-vector products."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
from scipy.special import ellipj as scipy_ellipj, ellipk as scipy_ellipk

import gaussx_linalg
from gaussx_linalg import (
    BlockDiag,
    LowRankUpdate,
    low_rank_plus_diag,
    low_rank_plus_identity,
)

# Private helpers whose own behaviour these tests check.
from gaussx_linalg._primitives._sqrt_matmul import _ellipj, _ellipk, _shift_operator
from gaussx_linalg._testing import random_pd_operator, random_spd_block_tridiag


def _dense_power(operator: lx.AbstractLinearOperator, power: float):
    """Reference ``A^power`` from a dense symmetric eigendecomposition."""
    values, vectors = jnp.linalg.eigh(operator.as_matrix())
    return (vectors * (values**power)[None, :]) @ vectors.T


# ---------------------------------------------------------------------------
# Elliptic special functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modulus", [0.0, 0.3, 0.9, 0.999, 1.0 - 1e-6])
@pytest.mark.x64_only(reason="float64 scipy reference near modulus 1")
def test_ellipk_matches_scipy(modulus: float) -> None:
    assert jnp.allclose(_ellipk(jnp.asarray(modulus)), scipy_ellipk(modulus))


def test_ellipk_uses_the_complement_in_float32() -> None:
    # 1 - 1e-8 rounds to exactly 1 in float32; the complement keeps K finite.
    complement = 1e-8
    value = _ellipk(jnp.float32(1.0 - complement), complement=jnp.float32(complement))

    assert value.dtype == jnp.float32
    assert jnp.allclose(value, scipy_ellipk(1.0 - complement), rtol=1e-5)


def test_float32_roots_survive_a_large_condition_number() -> None:
    diagonal = jnp.geomspace(1e-8, 1.0, 20, dtype=jnp.float32)
    rhs = jnp.ones((20, 1), dtype=jnp.float32)

    result = gaussx_linalg.sqrt_inv_matmul(
        lx.DiagonalLinearOperator(diagonal), rhs, spectral_bounds=(1e-8, 1.0)
    )

    relative = jnp.abs(result[:, 0] - diagonal**-0.5) * diagonal**0.5
    assert jnp.max(relative) < 1e-3


@pytest.mark.parametrize("modulus", [0.0, 0.3, 0.9, 0.999, 1.0 - 1e-6])
@pytest.mark.x64_only(reason="float64 scipy reference")
def test_ellipj_matches_scipy(modulus: float) -> None:
    argument = np.linspace(0.0, 0.999 * scipy_ellipk(modulus), 11)
    sn, cn, dn = _ellipj(jnp.asarray(argument), jnp.asarray(modulus))
    sn_ref, cn_ref, dn_ref, _ = scipy_ellipj(argument, modulus)

    assert jnp.allclose(sn, sn_ref, atol=1e-10)
    assert jnp.allclose(cn, cn_ref, atol=1e-10)
    assert jnp.allclose(dn, dn_ref, atol=1e-10)


# ---------------------------------------------------------------------------
# Spectral bounds
# ---------------------------------------------------------------------------


def test_spectral_bounds_are_exact_for_diagonal() -> None:
    diagonal = jnp.array([0.5, 4.0, 2.0, 3.0])
    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(
        lx.DiagonalLinearOperator(diagonal)
    )

    assert jnp.allclose(lam_min, 0.5)
    assert jnp.allclose(lam_max, 4.0)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_spectral_bounds_are_exact_for_a_scaled_identity(scale: float) -> None:
    # Lanczos on cI exhausts its Krylov space after one step; the bounds must
    # come back exact rather than from a padded partial run.
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((8,), jnp.float64))
    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(scale * identity)

    assert jnp.allclose(lam_min, scale)
    assert jnp.allclose(lam_max, scale)


@pytest.mark.parametrize(
    "wrap",
    [
        lambda op: lx.TaggedLinearOperator(op, lx.positive_semidefinite_tag),
        lambda op: 2.0 * op,
        lambda op: op / 2.0,
    ],
    ids=["tagged", "scaled", "divided"],
)
@pytest.mark.x64_only(reason="asserts an error below 1e-8")
def test_wrapped_diagonals_take_the_structural_path(wrap) -> None:
    # 40 entries spanning kappa = 1e8: a 20-step Lanczos run would only bracket
    # this from the inside, and the safety factor would not cover the gap.
    diagonal = jnp.geomspace(1e-8, 1.0, 40)
    operator = wrap(lx.DiagonalLinearOperator(diagonal))
    exact = jnp.diag(operator.as_matrix())

    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(operator)
    assert jnp.allclose(lam_min, jnp.min(exact))
    assert jnp.allclose(lam_max, jnp.max(exact))

    assert isinstance(
        _shift_operator(operator, jnp.asarray(0.5)), lx.DiagonalLinearOperator
    )

    rhs = jnp.ones((40, 1))
    result = gaussx_linalg.sqrt_inv_matmul(operator, rhs, num_quadrature=30)
    relative = jnp.abs(result[:, 0] - exact**-0.5) * exact**0.5
    assert jnp.max(relative) < 1e-8


@pytest.mark.parametrize(
    "wrap",
    [
        lambda op: lx.TaggedLinearOperator(op, lx.positive_semidefinite_tag),
        lambda op: 2.0 * op,
    ],
    ids=["tagged", "scaled"],
)
def test_wrapped_block_diagonals_use_their_exact_spectrum(wrap) -> None:
    # 60 dimensions, kappa = 1e6: a 20-step Lanczos bracket misses the bottom
    # of the spectrum even after widening, so this must reach eigvals exactly.
    blocks = BlockDiag(
        lx.DiagonalLinearOperator(jnp.geomspace(1e-6, 1.0, 30)),
        lx.DiagonalLinearOperator(jnp.linspace(1.0, 2.0, 30)),
    )
    operator = wrap(blocks)
    exact = jnp.linalg.eigvalsh(operator.as_matrix())

    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(operator)

    assert jnp.allclose(lam_min, exact[0])
    assert jnp.allclose(lam_max, exact[-1])


@pytest.mark.slow
def test_lanczos_stops_at_breakdown_for_low_rank_plus_identity() -> None:
    # I + UU^T with rank(U) = 3 exhausts its Krylov space after four steps;
    # running on normalises rounding noise into Ritz values outside the
    # spectrum, which used to push lam_min to zero and ruin the contour.
    n = 50
    operator = low_rank_plus_identity(jr.normal(jr.key(18), (n, 3)))
    exact = jnp.linalg.eigvalsh(operator.as_matrix())

    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(operator, safety=1.0)
    assert jnp.allclose(lam_min, exact[0], rtol=1e-8)
    assert jnp.allclose(lam_max, exact[-1], rtol=1e-8)

    rhs = jr.normal(jr.key(19), (n, 2))
    result = gaussx_linalg.sqrt_inv_matmul(operator, rhs)
    assert jnp.allclose(result, _dense_power(operator, -0.5) @ rhs, atol=1e-8)


def test_partial_lanczos_bounds_are_an_inner_bracket_before_widening() -> None:
    operator = random_pd_operator(jr.key(0), 30)
    eigenvalues = jnp.linalg.eigvalsh(operator.as_matrix())

    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(
        operator, max_lanczos_iter=20, safety=1.0
    )

    # Ritz values interlace the spectrum, so the raw estimate is an inner
    # bracket; the largest eigenvalue is the one Lanczos nails first.
    # Interlacing is exact only in exact arithmetic: a converged Ritz value
    # and eigvalsh's eigenvalue come from different eigensolvers, each
    # backward-stable to O(n eps ||A||) (Weyl), so allow that much slack
    # rather than comparing the last bit.
    slack = 30 * jnp.finfo(eigenvalues.dtype).eps * eigenvalues[-1]
    assert lam_min >= eigenvalues[0] - slack
    assert lam_max <= eigenvalues[-1] + slack
    assert jnp.allclose(lam_max, eigenvalues[-1], rtol=1e-6)


def test_safety_widens_partial_lanczos_bounds_to_an_outer_bracket() -> None:
    operator = random_pd_operator(jr.key(0), 30)
    eigenvalues = jnp.linalg.eigvalsh(operator.as_matrix())

    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(
        operator, max_lanczos_iter=20
    )

    assert lam_min < eigenvalues[0]
    assert lam_max > eigenvalues[-1]


def test_safety_is_not_applied_to_an_exact_spectrum() -> None:
    diagonal = jnp.array([0.5, 4.0, 2.0, 3.0])
    lam_min, lam_max = gaussx_linalg.estimate_spectral_bounds(
        lx.DiagonalLinearOperator(diagonal), safety=100.0
    )

    assert jnp.allclose(lam_min, 0.5)
    assert jnp.allclose(lam_max, 4.0)


def test_spectral_bounds_rejects_safety_below_one() -> None:
    with pytest.raises(ValueError, match="safety"):
        gaussx_linalg.estimate_spectral_bounds(
            lx.DiagonalLinearOperator(jnp.ones(3)), safety=0.5
        )


def test_spectral_bounds_rejects_rectangular_operator() -> None:
    operator = lx.MatrixLinearOperator(jnp.ones((3, 4)))
    with pytest.raises(ValueError, match="square operator"):
        gaussx_linalg.estimate_spectral_bounds(operator)


# ---------------------------------------------------------------------------
# Square-root products
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_sqrt_inv_matmul_matches_dense_symmetric_root() -> None:
    operator = random_pd_operator(jr.key(1), 25)
    rhs = jr.normal(jr.key(2), (25, 3))

    result = gaussx_linalg.sqrt_inv_matmul(operator, rhs)

    assert jnp.allclose(result, _dense_power(operator, -0.5) @ rhs, atol=1e-8)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_sqrt_matmul_matches_dense_symmetric_root() -> None:
    operator = random_pd_operator(jr.key(3), 25)
    rhs = jr.normal(jr.key(4), (25, 3))

    result = gaussx_linalg.sqrt_matmul(operator, rhs)

    assert jnp.allclose(result, _dense_power(operator, 0.5) @ rhs, atol=1e-8)


@pytest.mark.slow
def test_sqrt_round_trip_recovers_the_right_hand_side() -> None:
    operator = random_pd_operator(jr.key(5), 20)
    rhs = jr.normal(jr.key(6), (20, 2))

    whitened = gaussx_linalg.sqrt_inv_matmul(operator, rhs)

    assert jnp.allclose(gaussx_linalg.sqrt_matmul(operator, whitened), rhs, atol=1e-6)


def test_two_inverse_roots_equal_one_inverse() -> None:
    operator = random_pd_operator(jr.key(7), 20)
    rhs = jr.normal(jr.key(8), (20, 2))

    twice = gaussx_linalg.sqrt_inv_matmul(
        operator, gaussx_linalg.sqrt_inv_matmul(operator, rhs)
    )
    solved = jax.vmap(
        lambda column: gaussx_linalg.solve(operator, column), in_axes=1, out_axes=1
    )(rhs)

    assert jnp.allclose(twice, solved, atol=1e-6)


def test_two_forward_roots_equal_one_matvec() -> None:
    operator = random_pd_operator(jr.key(9), 20)
    rhs = jr.normal(jr.key(10), (20, 2))

    twice = gaussx_linalg.sqrt_matmul(
        operator, gaussx_linalg.sqrt_matmul(operator, rhs)
    )
    applied = jax.vmap(operator.mv, in_axes=1, out_axes=1)(rhs)

    assert jnp.allclose(twice, applied, atol=1e-6)


@pytest.mark.slow
def test_batched_columns_are_independent() -> None:
    operator = random_pd_operator(jr.key(11), 15)
    rhs = jr.normal(jr.key(12), (15, 4))

    batched = gaussx_linalg.sqrt_inv_matmul(operator, rhs)
    columns = [
        gaussx_linalg.sqrt_inv_matmul(operator, rhs[:, i : i + 1]) for i in range(4)
    ]

    assert jnp.allclose(batched, jnp.concatenate(columns, axis=1), atol=1e-10)


def test_diagonal_operator_takes_the_structural_solve_path() -> None:
    diagonal = jnp.linspace(0.5, 4.0, 6)
    rhs = jnp.ones((6, 1))

    result = gaussx_linalg.sqrt_inv_matmul(lx.DiagonalLinearOperator(diagonal), rhs)

    assert jnp.allclose(result[:, 0], diagonal**-0.5, atol=1e-10)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_scaled_identity_roots_are_exact(scale: float) -> None:
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((8,), jnp.float64))
    rhs = jr.normal(jr.key(14), (8, 2))

    inverse_root = gaussx_linalg.sqrt_inv_matmul(scale * identity, rhs)
    root = gaussx_linalg.sqrt_matmul(scale * identity, rhs)

    assert jnp.allclose(inverse_root, rhs / jnp.sqrt(scale), atol=1e-12)
    assert jnp.allclose(root, rhs * jnp.sqrt(scale), atol=1e-12)


@pytest.mark.slow
def test_low_rank_update_keeps_its_structure_under_a_shift() -> None:
    # A shifted diagonal-plus-low-rank operator must stay a LowRankUpdate so
    # each quadrature node takes the Woodbury path instead of a dense solve.
    n, rank = 30, 4
    factor = jr.normal(jr.key(15), (n, rank))
    operator = LowRankUpdate(
        lx.DiagonalLinearOperator(jnp.linspace(0.5, 2.0, n)), factor
    )

    shifted = _shift_operator(operator, jnp.asarray(0.7))

    assert isinstance(shifted, LowRankUpdate)
    assert isinstance(shifted.base, lx.DiagonalLinearOperator)
    assert jnp.allclose(
        shifted.as_matrix(), operator.as_matrix() + 0.7 * jnp.eye(n), atol=1e-12
    )

    rhs = jr.normal(jr.key(16), (n, 2))
    result = gaussx_linalg.sqrt_inv_matmul(operator, rhs)
    assert jnp.allclose(result, _dense_power(operator, -0.5) @ rhs, atol=1e-6)


def test_block_diag_and_scaled_low_rank_keep_their_structure_under_a_shift() -> None:
    n = 20
    blocks = BlockDiag(
        lx.DiagonalLinearOperator(jnp.linspace(0.5, 2.0, n)),
        lx.TaggedLinearOperator(
            lx.DiagonalLinearOperator(jnp.linspace(1.0, 3.0, n)),
            lx.positive_semidefinite_tag,
        ),
    )
    shifted_blocks = _shift_operator(blocks, jnp.asarray(0.7))
    assert isinstance(shifted_blocks, BlockDiag)
    assert all(
        isinstance(block, lx.DiagonalLinearOperator)
        for block in shifted_blocks.operators
    )
    assert jnp.allclose(
        shifted_blocks.as_matrix(), blocks.as_matrix() + 0.7 * jnp.eye(2 * n)
    )

    # cA + sI = c (A + (s/c) I): the low-rank structure survives the scalar.
    low_rank = low_rank_plus_diag(
        jnp.linspace(0.5, 2.0, n), jr.normal(jr.key(20), (n, 3))
    )
    scaled = lx.TaggedLinearOperator(2.0 * low_rank, lx.positive_semidefinite_tag)
    shifted = _shift_operator(scaled, jnp.asarray(0.7))
    assert isinstance(shifted, lx.MulLinearOperator)
    assert isinstance(shifted.operator, LowRankUpdate)
    assert jnp.allclose(
        shifted.as_matrix(), scaled.as_matrix() + 0.7 * jnp.eye(n), atol=1e-12
    )


def test_tagged_diagonal_base_stays_diagonal_under_a_shift() -> None:
    # low_rank_plus_diag wraps its base in a PSD tag; the shift must see
    # through it or every Woodbury solve factorises a dense base.
    n = 30
    operator = low_rank_plus_diag(
        jnp.linspace(0.5, 2.0, n), jr.normal(jr.key(17), (n, 3))
    )

    shifted = _shift_operator(operator, jnp.asarray(0.7))

    assert isinstance(shifted, LowRankUpdate)
    assert isinstance(shifted.base, lx.DiagonalLinearOperator)
    assert jnp.allclose(
        shifted.as_matrix(), operator.as_matrix() + 0.7 * jnp.eye(n), atol=1e-12
    )


@pytest.mark.parametrize(
    ("num_quadrature", "tolerance"),
    # Hale-Higham-Trefethen convergence is geometric in the node count with a
    # rate set by log(kappa); at kappa = 1e4 these are the observed accuracies
    # with an order of magnitude of headroom.
    [
        (5, 1e-1),
        (10, 1e-3),
        (15, 1e-6),
        pytest.param(
            25, 1e-10, marks=pytest.mark.x64_only(reason="1e-10 is below float32 eps")
        ),
    ],
)
def test_accuracy_improves_with_more_quadrature_nodes(
    num_quadrature: int, tolerance: float
) -> None:
    diagonal = jnp.geomspace(1e-4, 1.0, 50)
    rhs = jnp.ones((50, 1))

    result = gaussx_linalg.sqrt_inv_matmul(
        lx.DiagonalLinearOperator(diagonal), rhs, num_quadrature=num_quadrature
    )

    relative = jnp.abs(result[:, 0] - diagonal**-0.5) * diagonal**0.5
    assert jnp.max(relative) < tolerance


def test_explicit_spectral_bounds_skip_the_lanczos_estimate() -> None:
    diagonal = jnp.linspace(0.25, 9.0, 12)
    operator = lx.DiagonalLinearOperator(diagonal)
    rhs = jr.normal(jr.key(13), (12, 1))

    result = gaussx_linalg.sqrt_inv_matmul(operator, rhs, spectral_bounds=(0.25, 9.0))

    assert jnp.allclose(result[:, 0], rhs[:, 0] * diagonal**-0.5, atol=1e-10)


@pytest.mark.slow
def test_jit_matches_eager() -> None:
    operator = random_pd_operator(jr.key(14), 15)
    rhs = jr.normal(jr.key(15), (15, 2))

    jitted = jax.jit(gaussx_linalg.sqrt_inv_matmul)(operator, rhs)

    assert jnp.allclose(
        jitted, gaussx_linalg.sqrt_inv_matmul(operator, rhs), atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "primitive", [gaussx_linalg.sqrt_inv_matmul, gaussx_linalg.sqrt_matmul]
)
def test_grad_matches_finite_differences(primitive) -> None:
    matrix = random_pd_operator(jr.key(16), 12).as_matrix()
    rhs = jr.normal(jr.key(17), (12, 1))

    def objective(mat):
        operator = lx.MatrixLinearOperator(mat, lx.positive_semidefinite_tag)
        return jnp.sum(primitive(operator, rhs) ** 2)

    direction = jr.normal(jr.key(18), (12, 12))
    direction = (direction + direction.T) / 2
    direction = direction / jnp.linalg.norm(direction)

    gradient = jax.grad(objective)(matrix)
    step = 1e-6
    finite = (
        objective(matrix + step * direction) - objective(matrix - step * direction)
    ) / (2 * step)

    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.allclose(jnp.sum(gradient * direction), finite, rtol=1e-5)


def test_rejects_non_matrix_right_hand_side() -> None:
    operator = random_pd_operator(jr.key(19), 5)
    with pytest.raises(ValueError, match=r"shape \(N, C\)"):
        gaussx_linalg.sqrt_inv_matmul(operator, jnp.ones(5))


def test_rejects_mismatched_right_hand_side() -> None:
    operator = random_pd_operator(jr.key(20), 5)
    with pytest.raises(ValueError, match="rows but operator has size"):
        gaussx_linalg.sqrt_inv_matmul(operator, jnp.ones((4, 1)))


def test_rejects_non_positive_quadrature_count() -> None:
    operator = random_pd_operator(jr.key(21), 5)
    with pytest.raises(ValueError, match="num_quadrature"):
        gaussx_linalg.sqrt_inv_matmul(operator, jnp.ones((5, 1)), num_quadrature=0)


# ---------------------------------------------------------------------------
# KroneckerSum / BlockTriDiag keep structure through the shift (gh-337)
# ---------------------------------------------------------------------------


def _kronecker_sum():
    return gaussx_linalg.KroneckerSum(
        random_pd_operator(jr.key(0), 3, jitter=3.0),
        random_pd_operator(jr.key(1), 4, jitter=4.0),
    )


def _block_tridiag():
    return random_spd_block_tridiag(jr.key(2), 4, 2)


def test_shift_operator_keeps_structure():
    assert (
        type(_shift_operator(_kronecker_sum(), jnp.asarray(1.0)))
        is gaussx_linalg.KroneckerSum
    )
    shifted = _shift_operator(_block_tridiag(), jnp.asarray(1.0))
    assert type(shifted) is gaussx_linalg.BlockTriDiag
    assert jnp.allclose(
        shifted.as_matrix(),
        _block_tridiag().as_matrix() + jnp.eye(8),
    )


_STRUCTURED = [
    pytest.param(gaussx_linalg.KroneckerSum, _kronecker_sum, id="kronecker_sum"),
    pytest.param(gaussx_linalg.BlockTriDiag, _block_tridiag, id="block_tridiag"),
]


def _forbid_as_matrix(monkeypatch, cls):
    def _forbidden(self):
        raise AssertionError(f"{cls.__name__}.as_matrix called")

    monkeypatch.setattr(cls, "as_matrix", _forbidden)


@pytest.mark.parametrize(("cls", "build"), _STRUCTURED)
def test_sqrt_inv_matmul_structured_no_materialisation(monkeypatch, cls, build):
    """Few nodes: this checks the dispatch, the slow test below the accuracy."""
    op = build()
    rhs = jr.normal(jr.key(3), (op.in_size(), 2))
    expected = _dense_power(op, -0.5) @ rhs
    _forbid_as_matrix(monkeypatch, cls)
    result = gaussx_linalg.sqrt_inv_matmul(
        op, rhs, spectral_bounds=(0.05, 200.0), num_quadrature=8
    )
    monkeypatch.undo()
    # 8 quadrature nodes over this spectral range: ~1e-3 relative error.
    assert jnp.allclose(result, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.slow
@pytest.mark.x64_only(reason="1e-10 agreement with a dense eigh reference")
@pytest.mark.parametrize(
    ("cls", "build"),
    [
        pytest.param(gaussx_linalg.KroneckerSum, _kronecker_sum, id="kronecker_sum"),
        pytest.param(gaussx_linalg.BlockTriDiag, _block_tridiag, id="block_tridiag"),
    ],
)
@pytest.mark.parametrize(
    ("fn", "power"),
    [
        pytest.param(gaussx_linalg.sqrt_inv_matmul, -0.5, id="inv_sqrt"),
        pytest.param(gaussx_linalg.sqrt_matmul, 0.5, id="sqrt"),
    ],
)
def test_sqrt_matmul_structured_no_materialisation(monkeypatch, cls, build, fn, power):
    op = build()
    eigenvalues = jnp.linalg.eigvalsh(op.as_matrix())
    bounds = (float(eigenvalues[0]) * 0.9, float(eigenvalues[-1]) * 1.1)
    rhs = jr.normal(jr.key(3), (op.in_size(), 2))
    expected = _dense_power(op, power) @ rhs
    _forbid_as_matrix(monkeypatch, cls)
    result = fn(op, rhs, spectral_bounds=bounds, num_quadrature=40)
    monkeypatch.undo()
    assert jnp.allclose(result, expected, rtol=1e-10, atol=1e-10)


def test_block_tridiag_plus_foreign_operator_is_a_lineax_sum():
    op = _block_tridiag()
    total = op + 0.1 * lx.IdentityLinearOperator(op.in_structure())
    assert isinstance(total, lx.AddLinearOperator)
    assert jnp.allclose(total.as_matrix(), op.as_matrix() + 0.1 * jnp.eye(8))
