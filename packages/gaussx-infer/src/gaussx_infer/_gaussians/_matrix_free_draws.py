"""Zero-mean Gaussian draws for covariances that are never formed.

`gaussx_infer.sample_mvn` calls these for a sum of covariances, an
interpolated covariance and a large matrix-free one. z ~ 𝒩(0, I) throughout,
one row per draw.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_linalg._operators._interpolated import InterpolatedOperator
from gaussx_linalg._operators._low_rank_update import _safe_query
from gaussx_linalg._primitives._matrix_free import (
    is_large_matrix_free,
    krylov_root_apply,
)


type BaseDraws = Callable[
    [lx.AbstractLinearOperator, jax.Array, int], Float[Array, "S N"]
]

# Estimated relative error of Σ^½ z over which a draw raises. It is far below
# the Monte Carlo error of any number of draws one would take by Lanczos.
_TOLERANCE = 1e-2
# Draws done at a time, each with its own N × m Krylov basis.
_BATCH = 8
# The dense root costs about 25 N³ and D draws D m products of up to N², so
# above this many products per row it is the cheaper one ...
_PRODUCTS_PER_ROW = 25
# ... for as long as N × N numbers fit in memory without a thought.
_LARGEST_DENSE = 10_000


def is_covariance(operator: lx.AbstractLinearOperator) -> bool | Array:
    """Whether a part of a sum is a covariance in its own right.

    Args:
        operator: The part.

    Returns:
        ``True`` for a positive semi-definite tag; for a diagonal, whether
        all entries are positive, and for a multiple of a covariance, whether
        the scalar is, which may be traced. ``False`` when not known.
    """
    if _safe_query(lx.is_positive_semidefinite, operator):
        return True
    if isinstance(operator, lx.TaggedLinearOperator):
        return is_covariance(operator.operator)
    if isinstance(operator, lx.DiagonalLinearOperator):
        # √0 has no derivative
        return jnp.all(lx.diagonal(operator) > 0)
    if isinstance(operator, lx.MulLinearOperator | lx.DivLinearOperator):
        return is_covariance(operator.operator) & (operator.scalar > 0)
    if isinstance(operator, lx.AddLinearOperator):
        return is_covariance(operator.operator1) & is_covariance(operator.operator2)
    return False


def sum_draws(
    covariance: lx.AddLinearOperator,
    key: jax.Array,
    num_draws: int,
    base_draws: BaseDraws,
) -> Float[Array, "S N"]:
    """Draws from 𝒩(0, Σ₁ + Σ₂) as the sum of two independent draws.

    Args:
        covariance: The sum, both parts covariances.
        key: PRNG key.
        num_draws: Number of draws.
        base_draws: ``(Σ, key, num_draws) -> draws``, the sampler of a part.

    Returns:
        The draws, one row per draw.
    """
    first, second = jr.split(key)
    return base_draws(covariance.operator1, first, num_draws) + base_draws(
        covariance.operator2, second, num_draws
    )


def interpolated_draws(
    covariance: InterpolatedOperator,
    key: jax.Array,
    num_draws: int,
    base_draws: BaseDraws,
) -> Float[Array, "S N"]:
    """Draws W u with u ~ 𝒩(0, K) on the grid, for Σ = W K Wᵀ.

    Args:
        covariance: The interpolated covariance.
        key: PRNG key.
        num_draws: Number of draws.
        base_draws: ``(Σ, key, num_draws) -> draws``, the sampler of K.

    Returns:
        The draws, one row per draw.
    """
    on_grid = base_draws(covariance.base_operator, key, num_draws)
    return jax.vmap(covariance.interpolate)(on_grid)


def takes_krylov_draws(
    covariance: lx.AbstractLinearOperator, num_draws: int, lanczos_order: int
) -> bool:
    """Whether draws of an unstructured Σ go through its products only.

    Args:
        covariance: Covariance Σ.
        num_draws: Number of draws D.
        lanczos_order: Number of Lanczos steps m.

    Returns:
        ``True`` for a large matrix-free Σ, unless so many draws are asked
        for that one dense root is cheaper and still fits.
    """
    size = covariance.in_size()
    few = num_draws * lanczos_order <= _PRODUCTS_PER_ROW * size
    return is_large_matrix_free(covariance) and (few or size > _LARGEST_DENSE)


def krylov_draws(
    covariance: lx.AbstractLinearOperator,
    key: jax.Array,
    num_draws: int,
    lanczos_order: int,
    used: Bool[Array, ""] | bool = True,
) -> Float[Array, "S N"]:
    """Draws Σ^½ z by Lanczos, which raise when m steps are not enough.

        Σ^½ z ≈ ‖z‖₂ Q T^½ e₁,   Σ Q ≈ Q T

    Args:
        covariance: Covariance Σ, applied to vectors only.
        key: PRNG key.
        num_draws: Number of draws.
        lanczos_order: Number of Lanczos steps m.
        used: Whether the draws are used, so whether a failure may raise.

    Returns:
        The draws, one row per draw.
    """
    dtype = covariance.in_structure().dtype
    # z ~ 𝒩(0, I), one column per draw
    noise = jr.normal(key, (covariance.in_size(), num_draws), dtype=dtype)
    return krylov_root_apply(
        covariance,
        noise,
        inverse=False,
        lanczos_order=lanczos_order,
        rtol=_TOLERANCE,
        batch_size=_BATCH,
        used=used,
    ).T
