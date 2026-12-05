"""eig's which="smallest", deflate, residual check and restarts (gh-955)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import EigInfo, Kronecker, eig, eig_with_info, eigvals
from gaussx_linalg._einx import einsum, reduce
from gaussx_linalg._primitives._lanczos import oversampled_depths
from gaussx_linalg._testing import random_pd_matrix


def _eps(array: jax.Array) -> float:
    return float(jnp.finfo(array.dtype).eps)


def _path_laplacian(size: int) -> jax.Array:
    """Path-graph Laplacian, eigenvalues 2 − 2 cos(π k / size), k = 0, …."""
    degrees = jnp.full((size,), 2.0).at[0].set(1.0).at[-1].set(1.0)
    return jnp.diag(degrees) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)


def _column_norms(matrix: jax.Array) -> jax.Array:
    return jnp.sqrt(reduce(matrix**2, "n k -> k", "sum"))


@pytest.mark.parametrize(("size", "count"), [(50, 1), (50, 5), (120, 20)])
def test_smallest_matches_dense_eigh(size, count):
    matrix = random_pd_matrix(jr.key(size + count), size)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    values, vectors, info = eig_with_info(
        operator, rank=count, which="smallest", max_oversample=size, key=jr.key(0)
    )
    reference_values, reference_vectors = jnp.linalg.eigh(matrix)
    norm = float(reference_values[-1])
    assert bool(info.converged)
    assert jnp.allclose(
        values, reference_values[:count], atol=1e3 * _eps(matrix) * norm
    )
    # |u_jᵀ q_j| = 1 up to sign
    overlaps = jnp.abs(einsum(vectors, reference_vectors[:, :count], "n k, n k -> k"))
    assert jnp.allclose(overlaps, 1.0, atol=1e-2)


def test_smallest_is_ascending_and_largest_descending():
    matrix = random_pd_matrix(jr.key(3), 30)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    smallest = eigvals(operator, rank=4, which="smallest", key=jr.key(1))
    largest = eigvals(operator, rank=4, which="largest", key=jr.key(1))
    assert bool(jnp.all(jnp.diff(smallest) >= 0))
    assert bool(jnp.all(jnp.diff(largest) <= 0))


def test_deflated_path_laplacian_matches_closed_form():
    size, count = 60, 4
    matrix = _path_laplacian(size)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    ones = jnp.ones((size, 1), dtype=matrix.dtype)  # not normalised: eig does it
    values, vectors = eig(
        operator,
        rank=count,
        which="smallest",
        deflate=ones,
        max_oversample=size,
        rtol=1e3 * _eps(matrix),
        key=jr.key(0),
    )
    k = jnp.arange(1, count + 1, dtype=matrix.dtype)
    expected = 2.0 - 2.0 * jnp.cos(jnp.pi * k / size)
    assert jnp.allclose(values, expected, atol=1e4 * _eps(matrix))
    # every returned vector is orthogonal to the constant
    assert jnp.allclose(
        reduce(vectors, "n k -> k", "sum"), 0.0, atol=1e3 * _eps(matrix)
    )


def test_residual_norms_match_dense_residuals():
    matrix = random_pd_matrix(jr.key(5), 40)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    values, vectors, info = eig_with_info(operator, rank=3, key=jr.key(2))
    dense = _column_norms(matrix @ vectors - vectors * values)
    norm = float(jnp.linalg.norm(matrix, 2))
    assert jnp.allclose(info.residual_norms, dense, atol=10 * _eps(matrix) * norm)


def test_one_run_when_max_oversample_is_at_most_oversample():
    matrix = jnp.diag(jnp.arange(1.0, 101.0))
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    _, _, info = eig_with_info(
        operator, rank=3, which="smallest", oversample=10, max_oversample=5
    )
    assert int(info.depth) == 13


def test_restarts_reach_the_tolerance():
    matrix = jnp.diag(jnp.arange(1.0, 101.0))
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    _, _, first = eig_with_info(operator, rank=3, which="smallest")
    _, _, restarted = eig_with_info(
        operator, rank=3, which="smallest", max_oversample=97
    )
    assert not bool(first.converged)
    assert bool(restarted.converged)
    assert int(restarted.depth) > int(first.depth)


def test_rtol_raises_when_unconverged():
    matrix = jnp.diag(jnp.arange(1.0, 101.0))
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    with pytest.raises(eqx.EquinoxRuntimeError, match="did not reach rtol"):
        eig(operator, rank=3, which="smallest", rtol=1e-6)


def test_restarts_run_under_jit():
    matrix = jnp.diag(jnp.arange(1.0, 61.0))
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)

    @jax.jit
    def smallest(key):
        return eig_with_info(
            operator, rank=2, which="smallest", max_oversample=58, key=key
        )

    values, _, info = smallest(jr.key(0))
    assert bool(info.converged)
    assert jnp.allclose(values, jnp.array([1.0, 2.0], dtype=matrix.dtype), atol=1e-3)


def test_structured_smallest_is_exact():
    first = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0]))
    second = lx.DiagonalLinearOperator(jnp.array([3.0, 5.0]))
    operator = Kronecker(first, second)  # diag(3, 5, 6, 10)
    values, vectors, info = eig_with_info(operator, rank=2, which="smallest")
    assert jnp.allclose(values, jnp.array([3.0, 5.0]))
    assert vectors.shape == (4, 2)
    assert int(info.depth) == 0
    assert bool(info.converged)
    assert jnp.allclose(info.residual_norms, 0.0)


def test_deflate_routes_a_structured_operator_through_lanczos():
    operator = lx.DiagonalLinearOperator(jnp.arange(1.0, 9.0))
    first_axis = jnp.zeros((8, 1)).at[0, 0].set(1.0)
    values = eigvals(operator, rank=2, which="smallest", deflate=first_axis)
    assert jnp.allclose(values, jnp.array([2.0, 3.0]), atol=1e-4)


def test_eig_info_fields():
    assert EigInfo._fields == ("depth", "residual_norms", "converged")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rank": 2, "which": "middle"}, "which must be"),
        (
            {"rank": 2, "which": "smallest", "method": "randomized"},
            "top of the spectrum",
        ),
        ({"deflate": jnp.ones((6, 1))}, "deflate needs a rank"),
        ({"rank": 2, "deflate": jnp.ones((6, 1)), "method": "randomized"}, "deflate"),
    ],
)
def test_invalid_options_raise(kwargs, message):
    operator = lx.MatrixLinearOperator(jnp.eye(6), lx.symmetric_tag)
    with pytest.raises(ValueError, match=message):
        eig(operator, **kwargs)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((3, 100, None, None), (23,)),
        ((30, 100, None, None), (61,)),
        ((5, 100, 10, 80), (15, 25, 45, 85)),
        ((5, 40, 10, 80), (15, 25, 40)),
        ((5, 100, 0, 10), (5, 15)),
    ],
)
def test_oversampled_depths(args, expected):
    assert oversampled_depths(*args) == expected


def test_negative_oversample_raises():
    with pytest.raises(ValueError, match="oversample must be"):
        oversampled_depths(3, 10, -1, None)
