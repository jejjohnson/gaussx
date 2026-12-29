"""Randomly pivoted partial Cholesky (RPCholesky) of a PSD matrix A.

A is N × N and PSD, known only through its diagonal and its columns. L_k is the N × k
factor with A ≈ L_k L_kᵀ, d the residual diagonal of A − L_k L_kᵀ, s the chosen pivot
and g the residual column at it. The guard τ is the ``?pstrf`` numerical-rank tolerance.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg
from jaxtyping import Array, Float, Int

from gaussx_sketch._einx import einsum, rearrange, reduce


def rp_cholesky(
    diagonal: Float[Array, " N"],
    column: Callable[[Int[Array, ""]], Float[Array, " N"]],
    rank: int,
    *,
    pivoting: Literal["random", "greedy"] = "random",
    block_size: int = 1,
    key: jax.Array | None = None,
) -> tuple[Float[Array, "N k"], Int[Array, " k"]]:
    """Randomly pivoted partial Cholesky of a PSD matrix A.

        A ≈ L_k L_kᵀ,   s ~ max(d, 0),   g = A_:,s − L_k (L_k)_s,:ᵀ,
        (L_k)_:,i = g / √g_s

    Touches A only through its diagonal and k of its columns (Chen, Epperly, Tropp &
    Webber, 2023). With ⟦A⟧_r the best rank-r approximation of A and
    k ≥ r/ε + r log(1/(ε η)) pivots,

        𝔼 tr(A − L_k L_kᵀ) ≤ (1 + ε) tr(A − ⟦A⟧_r),   η = tr(A − ⟦A⟧_r) / tr(A)

    Greedy pivoting (the argmax of d) has no such guarantee and chases outliers. The
    cost is k column evaluations and O(N k²) flops.

    The returned pivots S make L_k L_kᵀ = A_:,S (A_S,S)⁺ A_S,:, the column Nyström
    approximation on those columns, so they double as landmark (inducing-point)
    indices. The diagonal and ``column`` can come from a kernel evaluated on the fly,
    so A is never formed: for 10⁶ points and ``rank=1000`` this is 1000 kernel columns.

    The residual is guarded like LAPACK ``?pstrf``: once the chosen pivot falls below
    τ = N ε max_i |A_ii| the numerical rank is exhausted, and that and every later
    column of L_k is exactly zero, with pivot ``-1`` (gh-236, gh-237). Filter with
    ``pivots[pivots >= 0]``.

    The gradient holds the pivots fixed and differentiates L_k = A_:,S L_SS⁻ᵀ, with
    L_SS L_SSᵀ = A_SS, through ``column`` only: the diagonal is taken to be the one
    of the same matrix, so its own tangent is not read. It needs O(N k) memory and
    evaluates the k columns again.

    Algorithm:
        1. Compute the residual diagonal d of A − L_k L_kᵀ.
        2. Draw the pivot s with probability proportional to d (or take its argmax).
        3. Read column s of A and subtract what L_k explains, giving g.
        4. Store g / √g_s, or zeros and pivot ``-1`` once the pivot falls below τ.

    Args:
        diagonal: Diagonal of the PSD matrix A, of length N.
        column: Callable returning column s of A, of length N, for a scalar integer
            index s (a traced value inside the loop).
        rank: Number of pivots k.
        pivoting: ``"random"`` samples s ∝ max(d, 0); ``"greedy"`` takes the argmax
            of d, the classic pivoted Cholesky.
        block_size: Pivots per step. Only ``1`` is implemented; the blocked variant
            (Epperly, Tropp & Webber, 2024) is a follow-up.
        key: PRNG key for ``"random"`` pivoting. ``None`` means
            ``jax.random.PRNGKey(0)``. Ignored by ``"greedy"``.

    Returns:
        Tuple ``(factor, pivots)`` holding L_k (N × k) and the pivot indices, of
        length k, in the order chosen (``-1`` past the numerical rank).

    Raises:
        ValueError: If ``pivoting`` is not ``"random"`` or ``"greedy"``.
        NotImplementedError: If ``block_size != 1``.

    Examples:
        Pick 20 landmarks from 1000 points without forming the kernel matrix:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import gaussx_sketch
        >>> inputs = jr.normal(jr.key(0), (1000,))
        >>> def column(s):
        ...     return jnp.exp(-0.5 * (inputs - inputs[s]) ** 2)
        >>> factor, pivots = gaussx_sketch.rp_cholesky(
        ...     jnp.ones(1000), column, 20, key=jr.key(1)
        ... )
        >>> factor.shape, pivots.shape
        ((1000, 20), (20,))
        >>> inputs[pivots].shape
        (20,)

        A rank-one matrix leaves the surplus column zero, with pivot ``-1``:

        >>> u = jnp.array([1.0, 2.0, 3.0])
        >>> matrix = jnp.outer(u, u)
        >>> factor, pivots = gaussx_sketch.rp_cholesky(
        ...     jnp.diag(matrix), lambda s: matrix[:, s], 2, pivoting="greedy"
        ... )
        >>> bool(pivots[1] == -1), bool(jnp.all(factor[:, 1] == 0.0))
        (True, True)

        An unknown ``pivoting`` is rejected:

        >>> gaussx_sketch.rp_cholesky(jnp.ones(3), lambda s: u, 2, pivoting="smallest")
        Traceback (most recent call last):
        ...
        ValueError: pivoting must be 'random' or 'greedy', got 'smallest'

    References:
        Chen, Y., Epperly, E. N., Tropp, J. A. & Webber, R. J. (2023).
    """
    if pivoting not in ("random", "greedy"):
        raise ValueError(f"pivoting must be 'random' or 'greedy', got {pivoting!r}")
    if block_size != 1:
        raise NotImplementedError("rp_cholesky supports only block_size=1 for now")
    return pivoted_cholesky(diagonal, column, rank, pivoting, key)


def pivoted_cholesky(
    diagonal: Float[Array, " N"],
    column: Callable[[Int[Array, ""]], Float[Array, " N"]],
    rank: int,
    pivoting: Literal["random", "greedy"],
    key: jax.Array | None,
    *,
    approximate_diagonal: bool = False,
    trace_tolerance: float | Float[Array, ""] = 0.0,
) -> tuple[Float[Array, "N k"], Int[Array, " k"]]:
    """The `rp_cholesky` loop.

        g = A_:,s − L_k (L_k)_s,:ᵀ,   (L_k)_:,i = g / √g_s

    With ``approximate_diagonal`` the diagonal only *selects* pivots: each pivot's
    value is read from its exact column instead, and the diagonal entry is corrected
    to it, so the factor columns stay exact however rough the diagonal (gh-361; e.g.
    a Hutchinson estimate). With an exact diagonal both are the same number up to
    rounding.

    Reverse mode through the loop would keep the N × k factor once per pivot, N k²
    numbers, so the derivative is a rule of its own on the k pivot columns
    (`_pivoted_cholesky_jvp`, gh-1007).

    Args:
        diagonal: Diagonal of A, or an estimate of it, of length N.
        column: Callable returning column s of A.
        rank: Number of pivots k.
        pivoting: ``"greedy"`` takes the argmax of d; anything else samples.
        key: PRNG key for sampling. ``None`` means ``jax.random.PRNGKey(0)``.
        approximate_diagonal: Read each pivot from its column, not the diagonal.
        trace_tolerance: Stop once ∑_n d_n ≤ this, with zero columns and pivots
            −1 for the rest. No column is read after that.

    Returns:
        Tuple ``(factor, pivots)`` holding L_k and the pivot indices.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    # What ``column`` closes over becomes an explicit argument, so that the rule sees
    # its tangents.
    column = eqx.filter_closure_convert(column, jnp.zeros((), dtype=int))
    return _pivoted_cholesky(
        column,
        diagonal,
        rank=rank,
        pivoting=pivoting,
        key=key,
        approximate_diagonal=approximate_diagonal,
        trace_tolerance=trace_tolerance,
    )


@eqx.filter_custom_jvp
def _pivoted_cholesky(
    column: Callable[[Int[Array, ""]], Float[Array, " N"]],
    diagonal: Float[Array, " N"],
    *,
    rank: int,
    pivoting: Literal["random", "greedy"],
    key: jax.Array,
    approximate_diagonal: bool,
    trace_tolerance: float | Float[Array, ""],
) -> tuple[Float[Array, "N k"], Int[Array, " k"]]:
    """The loop of `pivoted_cholesky`, with its derivative in closed form.

        g = A_:,s − L_k (L_k)_s,:ᵀ,   (L_k)_:,i = g / √g_s

    Args:
        column: Callable returning column s of A, a pytree of what it closes over.
        diagonal: Diagonal of A, or an estimate of it, of length N.
        rank: Number of pivots k.
        pivoting: ``"greedy"`` or ``"random"``.
        key: PRNG key for sampling.
        approximate_diagonal: Read each pivot from its column, not the diagonal.
        trace_tolerance: Stop once ∑_n d_n ≤ this.

    Returns:
        Tuple ``(factor, pivots)`` holding L_k and the pivot indices.
    """
    # N ε
    relative_tolerance = diagonal.shape[0] * jnp.finfo(diagonal.dtype).eps
    # |A_ii|
    magnitudes = jnp.abs(diagonal)
    # τ = N ε max_i |A_ii|, the LAPACK ?pstrf stopping criterion
    tolerance = relative_tolerance * jnp.max(magnitudes)

    def body(step, carry):
        factor, pivots, diagonal = carry
        # L_k ⊙ L_k
        squared = factor * factor
        # ∑_i (L_k)_n,i²
        explained = reduce(squared, "n k -> n", "sum")
        # d = diag(A) − ∑_i (L_k)_n,i²
        residual = diagonal - explained
        if pivoting == "greedy":
            # s = argmax d
            pivot_index = jnp.argmax(residual)
        else:
            # Entries at or below the guard (including chosen pivots, whose residual
            # is rounding noise) get probability zero.
            usable = residual > tolerance
            # Double-where keeps the log's gradient finite when masked.
            safe_residual = jnp.where(usable, residual, 1.0)
            # log d
            safe_log_residual = jnp.log(safe_residual)
            # log d on the usable entries, −∞ elsewhere
            log_weights = jnp.where(usable, safe_log_residual, -jnp.inf)
            # a key per step
            step_key = jax.random.fold_in(key, step)
            # s ~ d, up to normalisation
            pivot_index = jax.random.categorical(step_key, log_weights)
        # A_:,s
        raw_column = column(pivot_index)
        # (L_k)_s,:
        pivot_row = factor[pivot_index, :]
        # L_k (L_k)_s,:ᵀ
        explained_column = factor @ pivot_row
        # g = A_:,s − L_k (L_k)_s,:ᵀ
        residual_column = raw_column - explained_column
        if approximate_diagonal:
            # g_s, read from the exact column
            pivot = residual_column[pivot_index]
            # d_s = A_ss, corrected once its column is known
            diagonal = diagonal.at[pivot_index].set(raw_column[pivot_index])
        else:
            # d_s
            pivot = residual[pivot_index]
        accepted = pivot > tolerance
        # Double-where keeps the sqrt's gradient finite when guarded.
        safe_pivot = jnp.where(accepted, pivot, 1.0)
        # √g_s
        denominator = jnp.sqrt(safe_pivot)
        # g / √g_s
        new_column = residual_column / denominator
        # zeros past the numerical rank
        guarded_column = jnp.where(accepted, new_column, 0.0)
        # (L_k)_:,i = g / √g_s
        factor = factor.at[:, step].set(guarded_column)
        # s, or −1 past the numerical rank
        guarded_index = jnp.where(accepted, pivot_index, -1)
        guarded_index = guarded_index.astype(pivots.dtype)
        pivots = pivots.at[step].set(guarded_index)
        return factor, pivots, diagonal

    initial_factor = jnp.zeros((diagonal.shape[0], rank), dtype=diagonal.dtype)
    initial_pivots = jnp.full((rank,), -1, dtype=jnp.int32)
    initial_carry = (initial_factor, initial_pivots, diagonal)
    if isinstance(trace_tolerance, float) and trace_tolerance <= 0:
        factor, pivots, _ = jax.lax.fori_loop(0, rank, body, initial_carry)
        return factor, pivots

    def unfinished(state):
        step, (factor, _, diagonal) = state
        # ∑_n d_n
        remaining = jnp.sum(diagonal) - jnp.sum(factor * factor)
        return (step < rank) & (remaining > trace_tolerance)

    _, (factor, pivots, _) = jax.lax.while_loop(
        unfinished, lambda state: (state[0] + 1, body(*state)), (0, initial_carry)
    )
    return factor, pivots


@_pivoted_cholesky.def_jvp
def _pivoted_cholesky_jvp(
    primals,
    tangents,
    *,
    rank: int,
    pivoting: Literal["random", "greedy"],
    key: jax.Array,
    approximate_diagonal: bool,
    trace_tolerance: float | Float[Array, ""],
):
    """Derivative of L_k at fixed pivots S, from the pivot columns C = A_:,S alone.

        L_k = C L_SS⁻ᵀ,   L_SS L_SSᵀ = A_SS,
        dL_k = (dC − L_k dL_SSᵀ) L_SS⁻ᵀ,   dL_SS = L_SS Φ(L_SS⁻¹ dA_SS L_SS⁻ᵀ)

    with Φ the lower triangle with a halved diagonal. This is the derivative of the
    loop, in O(N k) memory instead of O(N k²) (gh-1007). The diagonal's tangent is not
    used: diag(A) enters L_k only at the pivots, where the columns hold it too.

    Algorithm:
        1. Run the loop for L_k and S.
        2. Push the tangent through the k pivot columns, one at a time, giving dC.
        3. Solve for dL_SS and dL_k, with zeros past the numerical rank.

    Args:
        primals: Tuple ``(column, diagonal)``.
        tangents: Their tangents, ``None`` where there is none.
        rank: Number of pivots k.
        pivoting: ``"greedy"`` or ``"random"``.
        key: PRNG key for sampling.
        approximate_diagonal: Read each pivot from its column, not the diagonal.
        trace_tolerance: Stop once ∑_n d_n ≤ this.

    Returns:
        ``((L_k, S), (dL_k, None))``.
    """
    column, diagonal = primals
    column_tangent, _ = tangents
    factor, pivots = _pivoted_cholesky(
        column,
        diagonal,
        rank=rank,
        pivoting=pivoting,
        key=key,
        approximate_diagonal=approximate_diagonal,
        trace_tolerance=trace_tolerance,
    )
    accepted = pivots >= 0
    # S, with a valid index past the numerical rank
    indices = jnp.where(accepted, pivots, 0).astype(int)

    def pivot_columns(column) -> Float[Array, "k N"]:
        # A_:,S as rows. The checkpoint keeps what one column needs in memory, not k.
        return jax.lax.map(jax.checkpoint(lambda index: column(index)), indices)

    # dCᵀ, zero past the numerical rank
    _, columns_tangent = eqx.filter_jvp(pivot_columns, (column,), (column_tangent,))
    if columns_tangent is None:
        # only the diagonal is differentiated, and its tangent is not used
        return (factor, pivots), (jnp.zeros_like(factor), None)
    # the loop stores a wider column in the diagonal's dtype too
    columns_tangent = columns_tangent.astype(factor.dtype)
    mask = accepted.astype(factor.dtype)
    columns_tangent = einsum(mask, columns_tangent, "pivot, pivot row -> pivot row")
    # dA_SS, entry (i, j) from column j
    block_tangent = einsum(mask, columns_tangent[:, indices], "row, col row -> row col")
    # the lower triangle, mirrored: the factorisation reads no other entry
    strict = jnp.tril(block_tangent, -1)
    block_tangent = (
        strict
        + rearrange(strict, "row col -> col row")
        + jnp.diag(jnp.diag(block_tangent))
    )
    # L_SS, with an identity block past the numerical rank
    pivot_factor = einsum(mask, jnp.tril(factor[indices]), "row, row col -> row col")
    pivot_factor = pivot_factor + jnp.diag(1.0 - mask)
    solve = ft.partial(jax.scipy.linalg.solve_triangular, pivot_factor, lower=True)
    # L_SS⁻¹ dA_SS L_SS⁻ᵀ
    whitened = solve(rearrange(solve(block_tangent), "row col -> col row"))
    # Φ(·)
    half = jnp.tril(whitened, -1) + 0.5 * jnp.diag(jnp.diag(whitened))
    # dL_SS = L_SS Φ(·)
    pivot_factor_tangent = einsum(pivot_factor, half, "row rank, rank col -> row col")
    # (dC − L_k dL_SSᵀ)ᵀ
    residual = columns_tangent - einsum(
        pivot_factor_tangent, factor, "pivot rank, row rank -> pivot row"
    )
    # dL_kᵀ = L_SS⁻¹ (dC − L_k dL_SSᵀ)ᵀ
    return (factor, pivots), (rearrange(solve(residual), "rank row -> row rank"), None)
