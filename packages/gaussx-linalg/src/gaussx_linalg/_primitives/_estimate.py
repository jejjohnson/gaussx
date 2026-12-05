"""Stochastic estimates with a standard error, and the probe loop they share.

B is an N × N operator whose diagonal or trace is estimated (A, or A⁻¹ for
`diag_inv_with_info`), and z⁽¹⁾, …, z⁽ᴾ⁾ are independent probes with
𝔼[z zᵀ] = I. Each probe gives a term t⁽ᵖ⁾ (z ⊙ B z for a diagonal, zᵀ B z
for a trace) whose mean d̂ is unbiased, and whose spread gives the standard
error

    ŝe = √( Σ_p (t⁽ᵖ⁾ − d̂)² / (P (P − 1)) ),

entry by entry. With a tolerance, probes are drawn in blocks until
max_i ŝe_i ≤ rtol · max_i |d̂_i| or the probe budget is spent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import lineax as lx
import matfree.stochtrace
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from gaussx_linalg._einx import reduce
from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._kronecker_sum import KroneckerSum
from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._operators._sum_kronecker import SumOfKroneckers


class EstimateInfo(NamedTuple):
    """How a stochastic estimate ended, from the ``*_with_info`` estimators.

    Attributes:
        stderr: Standard error of the estimate, shaped like it; exactly 0
            when the value was computed exactly. It does not see the bias of
            an inexact solve.
        num_probes: Probes used; 0 when exact.
        converged: The tolerance was met; ``True`` when exact or when no
            tolerance was asked for.

    Examples:
        >>> import gaussx_linalg
        >>> gaussx_linalg.EstimateInfo._fields
        ('stderr', 'num_probes', 'converged')
    """

    stderr: Float[Array, " *shape"]
    num_probes: Int[Array, ""]
    converged: Bool[Array, ""]


def exact_info(value: Array) -> EstimateInfo:
    """The `EstimateInfo` of a value computed exactly.

    Args:
        value: The exact value.

    Returns:
        Zero standard error, zero probes, converged.
    """
    return EstimateInfo(
        stderr=jnp.zeros_like(jnp.real(value)),
        num_probes=jnp.asarray(0, dtype=jnp.int32),
        converged=jnp.asarray(True),
    )


def check_probe_options(
    num_probes: int, rtol: float | None, max_probes: int | None, block_size: int
) -> None:
    """Validate the probe keywords the ``*_with_info`` estimators share.

    Args:
        num_probes: Probes P of the fixed-count mode.
        rtol: Relative tolerance of the stopping mode, or ``None``.
        max_probes: Probe budget of the stopping mode, or ``None``.
        block_size: Probes per block of the stopping mode.

    Raises:
        ValueError: If a count is below 2 (a standard error needs two
            probes), ``rtol`` is not positive, or ``max_probes`` is below
            ``block_size``.
    """
    if num_probes < 2:
        raise ValueError(f"num_probes must be at least 2, got {num_probes}.")
    if block_size < 2:
        raise ValueError(f"block_size must be at least 2, got {block_size}.")
    if rtol is not None and not rtol > 0:
        raise ValueError(f"rtol must be positive, got {rtol}.")
    if max_probes is not None and max_probes < block_size:
        raise ValueError(
            f"max_probes must be at least block_size = {block_size}, got {max_probes}."
        )


def mean_and_stderr(terms: Float[Array, "P ..."]) -> tuple[Array, Array]:
    """Sample mean of P probe terms and its standard error.

        d̂ = (1 / P) Σ_p t⁽ᵖ⁾,   ŝe = √( Σ_p (t⁽ᵖ⁾ − d̂)² / (P (P − 1)) )

    Args:
        terms: The probe terms t⁽ᵖ⁾, stacked on the first axis, P ≥ 2.

    Returns:
        Tuple ``(mean, stderr)``, each shaped like one term.
    """
    count = terms.shape[0]
    mean = reduce(terms, "p ... -> ...", "mean")
    # Σ_p (t⁽ᵖ⁾ − d̂)²
    spread = reduce(jnp.abs(terms - mean) ** 2, "p ... -> ...", "sum")
    return mean, jnp.sqrt(spread / (count * (count - 1)))


def monte_carlo(
    term: Callable[[Array], Array],
    draw: Callable[[PRNGKeyArray, int], Array],
    key: PRNGKeyArray,
    count: int,
) -> tuple[Array, Array]:
    """matfree's Monte Carlo mean of ``count`` probe terms, with ŝe.

        d̂ = (1 / P) Σ_p t⁽ᵖ⁾,   ŝe = √( Σ_p (t⁽ᵖ⁾ − d̂)² / (P (P − 1)) )

    matfree's ``estimator_monte_carlo_mean_and_sem`` divides the spread by
    P² (the biased variance); the factor √(P / (P − 1)) turns it into ŝe.

    Args:
        term: One probe's term, z ↦ t(z).
        draw: ``(key, count)`` ↦ ``count`` probes stacked on the first axis.
        key: PRNG key.
        count: Probes P, at least 2.

    Returns:
        Tuple ``(mean, stderr)``, each shaped like one term.
    """
    estimate = matfree.stochtrace.estimator_monte_carlo_mean_and_sem(
        lambda _matvec, probe: term(probe), lambda k: draw(k, count)
    )
    mean, sem = estimate(None, key)
    # √(Σ (t − d̂)² / P²) · √(P / (P − 1))
    return mean, sem * (count / (count - 1)) ** 0.5


def probe_estimate(
    term: Callable[[Array], Array],
    draw: Callable[[PRNGKeyArray, int], Array],
    key: PRNGKeyArray,
    *,
    num_probes: int,
    rtol: float | None,
    max_probes: int | None,
    block_size: int,
) -> tuple[Array, EstimateInfo]:
    """Monte Carlo mean of ``term`` over probes, with its standard error.

    With ``rtol=None`` it draws ``num_probes`` probes at once through
    matfree's Monte Carlo estimator (`monte_carlo`, differentiable).
    Otherwise it draws blocks of ``block_size`` the same way in a
    ``while_loop``, carrying the running mean and sum of squared deviations
    (Chan et al.'s pairwise Welford update, accurate in float32), until
    max_i ŝe_i ≤ rtol · max_i |d̂_i| or the next block would exceed
    ``max_probes`` (default 100 · ``block_size``), so at most the whole
    blocks that fit in the budget are drawn. Reverse-mode gradients do not
    pass through a ``while_loop``, so the fixed-count mode is the
    differentiable one.

    Args:
        term: One probe's term, z ↦ t(z).
        draw: ``(key, count)`` ↦ ``count`` probes stacked on the first axis.
        key: PRNG key.
        num_probes: Probes P of the fixed-count mode.
        rtol: Relative tolerance, or ``None`` for the fixed-count mode.
        max_probes: Probe budget of the stopping mode, or ``None``.
        block_size: Probes per block of the stopping mode.

    Returns:
        Tuple ``(estimate, info)``.
    """
    if rtol is None:
        mean, stderr = monte_carlo(term, draw, key, num_probes)
        count = jnp.asarray(num_probes, dtype=jnp.int32)
        return mean, EstimateInfo(stderr, count, jnp.asarray(True))

    budget = 100 * block_size if max_probes is None else max_probes
    # whole blocks within the budget, never more probes than max_probes
    max_blocks = budget // block_size

    def block(index: Array) -> tuple[Array, Array, Array]:
        block_key = jax.random.fold_in(key, index)
        mean, stderr = monte_carlo(term, draw, block_key, block_size)
        # Σ_p (t⁽ᵖ⁾ − d̂)² = ŝe² P (P − 1), real even for a complex mean
        squares = stderr**2 * (block_size * (block_size - 1))
        return jnp.asarray(block_size, dtype=squares.dtype), mean, squares

    def stderr_of(count: Array, squares: Array) -> Array:
        return jnp.sqrt(squares / (count * (count - 1)))

    def met(state: tuple) -> Array:
        _, count, mean, squares = state
        # max_i ŝe_i ≤ rtol · max_i |d̂_i|
        worst = jnp.max(stderr_of(count, squares))
        return worst <= rtol * jnp.max(jnp.abs(mean))

    def unfinished(state: tuple) -> Array:
        return jnp.logical_and(~met(state), state[0] < max_blocks)

    def add_block(state: tuple) -> tuple:
        blocks, count, mean, squares = state
        new_count, new_mean, new_squares = block(blocks)
        total = count + new_count
        # Chan et al.: δ = m_b − m_a, M₂ = M₂ₐ + M₂_b + δ² n_a n_b / n
        delta = new_mean - mean
        mean = mean + delta * new_count / total
        squares = (
            squares + new_squares + jnp.abs(delta) ** 2 * count * new_count / total
        )
        return blocks + 1, total, mean, squares

    first = block(jnp.asarray(0))
    state = jax.lax.while_loop(unfinished, add_block, (1, *first))
    blocks, count, mean, squares = state
    info = EstimateInfo(
        stderr=stderr_of(count, squares),
        num_probes=jnp.asarray(blocks * block_size, dtype=jnp.int32),
        converged=met(state),
    )
    return mean, info


def structurally_exact(
    operator: lx.AbstractLinearOperator,
    exact_leaf: Callable[[lx.AbstractLinearOperator], bool],
) -> bool:
    """Whether a structural dispatch would finish without estimating any part.

    Walks the composites that `diag` and `trace` recurse into (sums, block
    diagonals, Kronecker products and sums, low-rank updates, scalings and
    tags) and asks ``exact_leaf`` about every other operator.

    Args:
        operator: The operator A.
        exact_leaf: Whether the primitive computes a non-composite operator
            exactly.

    Returns:
        ``True`` when every leaf is exact.
    """
    children: tuple[lx.AbstractLinearOperator, ...] | None = None
    if isinstance(operator, BlockDiag | Kronecker | SumOfKroneckers):
        children = tuple(operator.operators)
    elif isinstance(operator, KroneckerSum):
        children = (operator.A, operator.B)
    elif isinstance(operator, LowRankUpdate):
        children = (operator.base,)
    elif isinstance(operator, lx.AddLinearOperator):
        children = (operator.operator1, operator.operator2)
    elif isinstance(
        operator,
        lx.TaggedLinearOperator
        | lx.MulLinearOperator
        | lx.DivLinearOperator
        | lx.NegLinearOperator,
    ):
        children = (operator.operator,)
    if children is None:
        return exact_leaf(operator)
    return all(structurally_exact(child, exact_leaf) for child in children)
