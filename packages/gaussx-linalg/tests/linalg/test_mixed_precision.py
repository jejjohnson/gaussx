"""Tests for mixed-precision stable squared distances."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from gaussx_linalg._einx import rearrange
from gaussx_linalg._linalg._mixed_precision import stable_squared_distances
from gaussx_linalg._testing import tree_allclose


# float64 does not exist in the no-x64 lane (GAUSSX_TEST_X64=0).
FLOAT64 = pytest.param(jnp.float64, marks=pytest.mark.x64_only(reason="float64 case"))


# ---------------------------------------------------------------------------
# stable_squared_distances
# ---------------------------------------------------------------------------


class TestStableSquaredDistances:
    @pytest.mark.slow
    def test_matches_naive_float64(self, getkey):
        """Should match direct ||x - z||^2 in float64."""
        X = jr.normal(getkey(), (10, 5)).astype(jnp.float64)
        Z = jr.normal(getkey(), (8, 5)).astype(jnp.float64)
        expected = jnp.sum((X[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
        result = stable_squared_distances(
            X,
            Z,
            compute_dtype=jnp.float64,
            accumulate_dtype=jnp.float64,
        )
        assert tree_allclose(result, expected, rtol=1e-10)

    def test_non_negative_high_dim(self, getkey):
        """All distances should be >= 0 even in float32 with D=1000."""
        D = 1000
        X = jr.normal(getkey(), (50, D)).astype(jnp.float32)
        Z = jr.normal(getkey(), (50, D)).astype(jnp.float32)
        dist_sq = stable_squared_distances(X, Z)
        assert jnp.all(dist_sq >= 0.0)

    def test_self_distance_zero(self, getkey):
        """Distance of a point to itself should be ~0."""
        X = jr.normal(getkey(), (5, 10)).astype(jnp.float32)
        dist_sq = stable_squared_distances(X, X)
        diag = jnp.diag(dist_sq)
        assert jnp.allclose(diag, 0.0, atol=1e-5)

    @pytest.mark.slow
    def test_symmetric(self, getkey):
        """D(X, Z) should equal D(Z, X)^T."""
        X = jr.normal(getkey(), (6, 4))
        Z = jr.normal(getkey(), (8, 4))
        d1 = stable_squared_distances(X, Z)
        d2 = stable_squared_distances(Z, X)
        assert tree_allclose(d1, d2.T, rtol=1e-5)


def _near_duplicates():
    """Points far from the origin with near-duplicate partners (gh-414).

    Norms are ~6.4e7 and the paired distances ~6.4e-3, so the raw
    expansion cancels ~10 orders of magnitude.
    """
    rng = np.random.default_rng(0)
    X = (1000.0 + rng.standard_normal((4, 64))).astype(np.float32)
    Z = X + 1e-2 * rng.standard_normal((4, 64)).astype(np.float32)
    exact = ((X.astype(np.float64)[:, None] - Z.astype(np.float64)[None]) ** 2).sum(-1)
    return X, Z, exact


@pytest.mark.parametrize(
    "accumulate_dtype",
    [
        None,
        jnp.float32,
        FLOAT64,
    ],
)
def test_near_duplicates_far_from_origin(accumulate_dtype):
    """gh-414: centring removes the cancellation, in any accumulate dtype.

    Before, the error on the near-duplicate pairs was 1.2e3 relative. With
    float32 accumulation the centred expansion leaves ~1e-3 (a 1e4 ratio
    between the centred norms and the distances, times float32 eps).
    """
    X, Z, exact = _near_duplicates()
    d = stable_squared_distances(
        jnp.asarray(X), jnp.asarray(Z), accumulate_dtype=accumulate_dtype
    )
    rel = np.abs(np.diag(np.asarray(d, np.float64)) - np.diag(exact)) / np.diag(exact)
    assert d.dtype == jnp.float32
    assert rel.max() <= 1e-2


def _exact_float64(X, Z):
    """The float32 points' squared distances, subtracted in float64."""
    X64, Z64 = X.astype(np.float64), Z.astype(np.float64)
    gaps = (np.subtract.outer(X64[:, d], Z64[:, d]) for d in range(X.shape[1]))
    return sum(gap**2 for gap in gaps)


@pytest.mark.parametrize("dim", [1, 2, 4])
@pytest.mark.parametrize("offset", [2000.0, 5e6])
def test_few_dimensions_keep_every_digit(dim, offset):
    """kernellib gh-398: a month between dates in years, a few metres between
    projected coordinates.

    Each difference, square and sum rounds once, so the relative error is at
    most (D + 2) eps; 8 eps covers D = 4 with room for the reference.
    """
    steps = np.multiply.outer(np.arange(24.0), np.arange(1.0, dim + 1))
    X = (offset + steps / (12 if offset < 1e4 else 0.5)).astype(np.float32)
    exact = _exact_float64(X, X)
    d = stable_squared_distances(jnp.asarray(X), jnp.asarray(X))
    assert d.dtype == jnp.float32
    np.testing.assert_allclose(d, exact, rtol=8 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("dim", [2, 8])
def test_swapping_the_sets_transposes(dim):
    """The centre must not depend on which set comes first."""
    rng = np.random.default_rng(1)
    X = jnp.asarray(1e3 + rng.standard_normal((9, dim)), jnp.float32)
    Z = jnp.asarray(1e3 + rng.standard_normal((6, dim)), jnp.float32)
    # The BLAS product of the cross term may round a transpose differently, by
    # a few float32 eps of the norms (about 2 D here).
    np.testing.assert_allclose(
        stable_squared_distances(X, Z),
        stable_squared_distances(Z, X).T,
        rtol=0,
        atol=0 if dim == 2 else 1e-5,
    )


def test_outlier_does_not_erase_a_cluster():
    """Many dimensions: a far point must not move the centre off the others.

    With the mean as the centre, the cluster would sit 1e5 away from it and
    its unit separations would drown in eps * 1e10 = 1e3.
    """
    rng = np.random.default_rng(2)
    X = rng.standard_normal((10, 8)).astype(np.float32)
    X[-1] = 1e6
    exact = _exact_float64(X, X)
    d = stable_squared_distances(
        jnp.asarray(X), jnp.asarray(X), accumulate_dtype=jnp.float32
    )
    # eps times the squared norms of the cluster, at most about 30.
    np.testing.assert_allclose(d[:-1, :-1], exact[:-1, :-1], rtol=0, atol=2e-5)


def test_one_row_against_many_keeps_every_digit():
    """Eight dimensions, one point: subtracted directly as well, and the same
    row by row under vmap. 12 eps covers the D + 2 roundings."""
    rng = np.random.default_rng(4)
    X = (2000 + rng.standard_normal((6, 8))).astype(np.float32)
    points = jnp.asarray(X)
    rows = jax.vmap(
        lambda x: stable_squared_distances(rearrange(x, "d -> 1 d"), points)[0]
    )(points)
    rtol = 12 * np.finfo(np.float32).eps
    np.testing.assert_allclose(rows, _exact_float64(X, X), rtol=rtol)
    column = stable_squared_distances(points, points[2:3])
    np.testing.assert_allclose(column, _exact_float64(X, X[2:3]), rtol=rtol)


@pytest.mark.parametrize("dim", [2, 8])
def test_a_missing_point_stays_in_its_row(dim):
    X = np.random.default_rng(3).standard_normal((5, dim)).astype(np.float32)
    X[0] = np.nan
    d = stable_squared_distances(jnp.asarray(X), jnp.asarray(X))
    assert jnp.isnan(d[0]).all() and jnp.isnan(d[:, 0]).all()
    assert jnp.isfinite(d[1:, 1:]).all()


@pytest.mark.parametrize("dim", [2, 8])
def test_derivatives_at_coincident_points(dim):
    """gradient 2 (x − x′) = 0 and Hessian 2 I, not halved by the clamp."""
    # Two rows, so that eight dimensions reach the expansion.
    z = jnp.full((2, dim), 3.0)

    def squared_distance(x):
        return stable_squared_distances(jnp.stack([x, x]), z)[0, 1]

    assert tree_allclose(jax.grad(squared_distance)(z[0]), jnp.zeros(dim))
    assert tree_allclose(jax.hessian(squared_distance)(z[0]), 2.0 * jnp.eye(dim))
    offset = z[0] + 0.5
    assert tree_allclose(jax.grad(squared_distance)(offset), jnp.ones(dim))


@pytest.mark.parametrize("dim", [2, 8])
@pytest.mark.parametrize("dtype", [jnp.float32, FLOAT64])
def test_keeps_the_input_dtype(dim, dtype):
    X = jnp.ones((3, dim), dtype)
    assert stable_squared_distances(X, X).dtype == dtype
    assert stable_squared_distances(X, X, compute_dtype=jnp.float32).dtype == (
        jnp.float32
    )


def test_different_numbers_of_columns_raise():
    with pytest.raises(ValueError, match="same number of columns"):
        stable_squared_distances(jnp.ones((3, 2)), jnp.ones((4, 1)))


# A fresh interpreter re-imports gaussx and recompiles without the persistent
# cache: ~3-4 s in CI.
@pytest.mark.slow
def test_default_arguments_are_stable_without_x64():
    """gh-414: with x64 off the default call is stable and does not warn, and
    an explicit float64 accumulate dtype raises instead of truncating.

    Runs in a fresh interpreter because conftest.py enables x64 globally.
    """
    script = textwrap.dedent(
        """
        import warnings
        import jax
        import jax.numpy as jnp
        import numpy as np
        import gaussx_linalg

        assert not jax.config.jax_enable_x64
        rng = np.random.default_rng(0)
        X = (1000.0 + rng.standard_normal((4, 64))).astype(np.float32)
        Z = X + 1e-2 * rng.standard_normal((4, 64)).astype(np.float32)
        X64, Z64 = X.astype(np.float64), Z.astype(np.float64)
        exact = ((X64[:, None] - Z64[None]) ** 2).sum(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            d = gaussx_linalg.stable_squared_distances(jnp.asarray(X), jnp.asarray(Z))
        diag = np.diag(np.asarray(d, np.float64))
        rel = np.abs(diag - np.diag(exact)) / np.diag(exact)
        assert rel.max() <= 1e-2, rel.max()
        try:
            gaussx_linalg.stable_squared_distances(
                jnp.asarray(X), jnp.asarray(Z), accumulate_dtype=jnp.float64
            )
        except ValueError as e:
            assert "not available" in str(e)
        else:
            raise AssertionError("float64 accumulate_dtype without x64 must raise")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
