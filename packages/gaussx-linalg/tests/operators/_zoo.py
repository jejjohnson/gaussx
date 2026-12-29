"""One small instance of every exported gaussx operator class.

Shared by the lineax-interop and conformance tests. Inputs come from the
`gaussx_linalg._testing` builders in the active default float, with pinned keys
derived from the caller's key: the properties checked are structural, so
any draw would do.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np

import gaussx_linalg
from gaussx_linalg._testing import (
    random_block_diag_pd,
    random_kronecker_pd,
    random_low_rank_update,
    random_pd_matrix,
    random_pd_operator,
    random_spd_block_tridiag,
    random_sum_of_kroneckers_pd,
)


def _float():
    return jnp.result_type(float)


def _toeplitz_column(n: int) -> jax.Array:
    # A decaying (exponential-kernel) column: symmetric positive definite.
    return jnp.exp(-0.7 * jnp.arange(n, dtype=_float()))


def _lower_upper_blocks(key: jax.Array) -> tuple[jax.Array, jax.Array]:
    k1, k2 = jr.split(key)
    diagonal = jnp.stack(
        [jnp.linalg.cholesky(random_pd_matrix(k, 2)) for k in jr.split(k1, 3)]
    )
    sub_diagonal = 0.3 * jr.normal(k2, (2, 2, 2), dtype=_float())
    return diagonal, sub_diagonal


def _sparse(key: jax.Array) -> gaussx_linalg.SparseOperator:
    # Symmetric tridiagonal pattern, diagonally dominant values.
    n = 4
    rows = np.array([0, 1, 2, 3, 1, 2, 3])
    cols = np.array([0, 1, 2, 3, 0, 1, 2])
    pattern = gaussx_linalg.SparsityPattern(rows, cols, (n, n), symmetric=True)
    values = jr.uniform(key, (pattern.nnz,), dtype=_float(), minval=-0.5, maxval=0.5)
    values = jnp.where(pattern.rows == pattern.cols, values + 3.0, values)
    return gaussx_linalg.SparseOperator(
        values, pattern, tags=lx.positive_semidefinite_tag
    )


def _masked(key: jax.Array) -> gaussx_linalg.MaskedOperator:
    mask = jnp.array([True, False, True, True])
    return gaussx_linalg.MaskedOperator(random_pd_operator(key, 4), mask, mask)


def _interpolated(key: jax.Array) -> gaussx_linalg.InterpolatedOperator:
    k1, k2 = jr.split(key)
    indices = jnp.array([[0, 1], [1, 2], [2, 3]])
    values = jr.uniform(k2, (3, 2), dtype=_float())
    return gaussx_linalg.InterpolatedOperator(
        random_pd_operator(k1, 4), indices, values
    )


def _spectral_function(key: jax.Array) -> gaussx_linalg.SpectralFunction:
    return gaussx_linalg.SpectralFunction(random_kronecker_pd(key, (2, 3)), jnp.sqrt)


def _krylov_function(key: jax.Array) -> gaussx_linalg.KrylovFunction:
    # f = log1p is positive on a PD spectrum; order N makes Lanczos exact
    base = random_pd_operator(key, 5)
    return gaussx_linalg.KrylovFunction(
        base, jnp.log1p, lanczos_order=5, tags=lx.positive_semidefinite_tag
    )


def _sum_kronecker_sqrt(key: jax.Array) -> gaussx_linalg.SumOfKroneckersSqrt:
    return gaussx_linalg.SumOfKroneckersSqrt(random_sum_of_kroneckers_pd(key, (2, 3)))


def _interpolation_part(key: jax.Array) -> lx.AbstractLinearOperator:
    return lx.MatrixLinearOperator(jr.normal(key, (3, 4), dtype=_float()))


def _plus_noise(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    """A structured operator plus a variance, which the primitives fold (gh-1029)."""
    return gaussx_linalg.add_jitter(operator, 0.5)


ZOO: dict[str, Callable[[jax.Array], lx.AbstractLinearOperator]] = {
    "block_diag": lambda k: random_block_diag_pd(k, (2, 3)),
    "block_tridiag": lambda k: random_spd_block_tridiag(k, 3, 2),
    "lower_block_tridiag": lambda k: gaussx_linalg.LowerBlockTriDiag(
        *_lower_upper_blocks(k)
    ),
    # Upper-triangular diagonal blocks, as UpperBlockTriDiag requires.
    "upper_block_tridiag": lambda k: (
        gaussx_linalg.LowerBlockTriDiag(*_lower_upper_blocks(k)).T
    ),
    "circulant": lambda k: gaussx_linalg.circulant(_toeplitz_column(5)),
    "circulant_complex": lambda k: gaussx_linalg.circulant(
        jr.normal(k, (4,), dtype=_float()) * (1.0 + 0.5j)
    ),
    "hadamard_product": lambda k: gaussx_linalg.HadamardProduct(
        random_kronecker_pd(k, (2, 3)), jr.normal(k, (6, 8), dtype=_float())
    ),
    "interpolated": _interpolated,
    "kronecker": lambda k: random_kronecker_pd(k, (2, 3)),
    "kronecker_plus_noise": lambda k: _plus_noise(random_kronecker_pd(k, (2, 3, 2))),
    "block_diag_plus_noise": lambda k: _plus_noise(random_block_diag_pd(k, (2, 3))),
    "low_rank_plus_noise": lambda k: _plus_noise(
        gaussx_linalg.low_rank_plus_diag(
            jnp.ones(5, _float()), jr.normal(k, (5, 2), dtype=_float())
        )
    ),
    "block_tridiag_plus_noise": lambda k: _plus_noise(
        random_spd_block_tridiag(k, 3, 2)
    ),
    "kronecker_sum": lambda k: gaussx_linalg.KroneckerSum(
        random_pd_operator(jr.fold_in(k, 0), 2), random_pd_operator(jr.fold_in(k, 1), 3)
    ),
    "kronecker_sum_sqrt": lambda k: gaussx_linalg.KroneckerSumSqrt(
        random_pd_operator(jr.fold_in(k, 0), 2), random_pd_operator(jr.fold_in(k, 1), 3)
    ),
    "krylov_function": _krylov_function,
    "low_rank_update": lambda k: random_low_rank_update(k, 4, 2),
    "masked": _masked,
    "permutation": lambda k: gaussx_linalg.Permutation(jr.permutation(k, 5)),
    "sparse": _sparse,
    "spectral_function": _spectral_function,
    "sum_of_kroneckers": lambda k: random_sum_of_kroneckers_pd(k, (2, 3)),
    "sum_kronecker_sqrt": _sum_kronecker_sqrt,
    "toeplitz": lambda k: gaussx_linalg.Toeplitz(_toeplitz_column(5)),
    # lineax's own, which the primitives eliminate in O(N) (gh-1034)
    "tridiagonal": lambda k: lx.TaggedLinearOperator(
        lx.TridiagonalLinearOperator(
            3.0 + jr.uniform(k, (5,), dtype=_float()), *(-jnp.ones((2, 4), _float()))
        ),
        lx.positive_semidefinite_tag,
    ),
    # Rectangular, as an observation operator is.
    "vstack": lambda k: gaussx_linalg.VStack(
        _interpolation_part(k),
        random_kronecker_pd(k, (2, 2)),
    ),
    "toeplitz_cholesky": lambda k: gaussx_linalg.ToeplitzCholesky(_toeplitz_column(4)),
}


def exported_operator_classes() -> set[type]:
    """Every class exported from `gaussx` that is a lineax operator."""
    return {
        obj
        for name in dir(gaussx_linalg)
        if inspect.isclass(obj := getattr(gaussx_linalg, name))
        and issubclass(obj, lx.AbstractLinearOperator)
    }
