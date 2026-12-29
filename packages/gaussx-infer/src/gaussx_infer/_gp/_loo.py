"""Leave-one-out and leave-block-out cross-validation of a GP without refits.

Σ_y is the N × N covariance of the training targets y (K_XX + σ_ε² I for a
GP) and α = Σ_y⁻¹ y the training solve, as in `gaussx_infer.build_prediction_cache`.
Leaving out target n gives the predictive 𝒩(μ_LOO,n, σ²_LOO,n) from the rest;
leaving out a block b of targets gives 𝒩(m_b, S_b).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int

from gaussx_infer._einx import einsum, reduce
from gaussx_infer._gaussians._gaussian import _LOG_2PI
from gaussx_infer._gp._prediction_cache import build_prediction_cache
from gaussx_linalg._linalg._diag_inv import diag_inv
from gaussx_linalg._linalg._linalg import _has_structured_solve, solve_columns
from gaussx_linalg._primitives._cholesky import cholesky
from gaussx_linalg._strategies._base import AbstractSolveStrategy
from gaussx_linalg._strategies._dense import DenseSolver
from gaussx_linalg._strategies._dispatch import dispatch_solve


class LOOResult(eqx.Module):
    """Result of `leave_one_out_cv`: the LOO log-likelihood and predictives.

    Attributes:
        loo_log_likelihood: LOO-CV log-likelihood
            ∑_n log 𝒩(y_n; μ_LOO,n, σ²_LOO,n).
        loo_means: LOO predictive means μ_LOO,n, one per training target.
        loo_variances: LOO predictive variances σ²_LOO,n, one per training
            target.
    """

    loo_log_likelihood: Float[Array, ""]
    loo_means: Float[Array, " N"]
    loo_variances: Float[Array, " N"]


def leave_one_out_cv(
    operator: lx.AbstractLinearOperator,
    y: Float[Array, " N"],
    *,
    solver: AbstractSolveStrategy | None = None,
    diag_inv_method: str = "solve",
    diag_inv_num_probes: int = 30,
    diag_inv_key: jax.Array | None = None,
) -> LOOResult:
    """LOO-CV via the bordered-system identity, without refitting N times.

        μ_LOO,n = y_n − α_n / [Σ_y⁻¹]_nn,   α = Σ_y⁻¹ y
        σ²_LOO,n = 1 / [Σ_y⁻¹]_nn
        LOO-CV = −½ ∑_n (log σ²_LOO,n + (y_n − μ_LOO,n)² / σ²_LOO,n + log 2π)

    The squared standardised residual simplifies to
    (y_n − μ_LOO,n)² / σ²_LOO,n = α_n² / [Σ_y⁻¹]_nn.

    Algorithm:
        1. Solve α = Σ_y⁻¹ y with ``solver`` or structural dispatch.
        2. Take diag(Σ_y⁻¹) with `diag_inv`.
        3. Form the LOO means and variances from α and diag(Σ_y⁻¹).
        4. Sum the per-target Gaussian log-densities.

    Args:
        operator: Training covariance Σ_y, noise included.
        y: Training targets y.
        solver: Optional solve strategy for α = Σ_y⁻¹ y and for the
            ``diag_inv`` computation. When ``None``, falls back to
            structural dispatch.
        diag_inv_method: Method passed to `diag_inv`. Defaults to
            ``"solve"`` (exact, deterministic, and honours ``solver``)
            rather than `diag_inv`'s own ``"auto"``, which switches to the
            stochastic Hutchinson estimator for unstructured ``N > 2048``.
            ``"cholesky"`` is equally exact and deterministic and is
            usually faster for a dense Σ_y (one factorisation instead
            of N solves); ``"auto"`` is preferable for structured
            operators with an exact fast path (`Kronecker`,
            `BlockTriDiag`, ...).
        diag_inv_num_probes: Number of Hutchinson probes when
            ``diag_inv_method="hutchinson"``.
        diag_inv_key: PRNG key for probe generation when
            ``diag_inv_method="hutchinson"``.

    Returns:
        A `LOOResult` holding the LOO log-likelihood and the LOO
        predictive means and variances.

    Examples:
        For a diagonal Σ_y the targets are independent, so leaving one out
        predicts 𝒩(0, [Σ_y]_nn):

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.MatrixLinearOperator(
        ...     jnp.diag(jnp.array([1.0, 2.0, 4.0])), lx.positive_semidefinite_tag
        ... )
        >>> y = jnp.array([0.5, -1.0, 2.0])
        >>> result = gaussx_infer.leave_one_out_cv(covariance, y)
        >>> bool(jnp.allclose(result.loo_means, 0.0, atol=1e-6))
        True
        >>> bool(jnp.allclose(result.loo_variances, jnp.array([1.0, 2.0, 4.0])))
        True

        The Cholesky method agrees with the default:

        >>> covariance = lx.MatrixLinearOperator(
        ...     jnp.array([[2.0, 0.5, 0.1], [0.5, 2.0, 0.5], [0.1, 0.5, 2.0]]),
        ...     lx.positive_semidefinite_tag,
        ... )
        >>> exact = gaussx_infer.leave_one_out_cv(covariance, y)
        >>> factored = gaussx_infer.leave_one_out_cv(
        ...     covariance, y, diag_inv_method="cholesky"
        ... )
        >>> bool(jnp.allclose(exact.loo_log_likelihood, factored.loo_log_likelihood))
        True
    """
    # α = Σ_y⁻¹ y
    alpha = dispatch_solve(operator, y, solver)
    # [Σ_y⁻¹]_nn
    inverse_diagonal = diag_inv(
        operator,
        method=diag_inv_method,
        num_probes=diag_inv_num_probes,
        key=diag_inv_key,
        solver=solver,
    )

    # α_n / [Σ_y⁻¹]_nn
    standardised_alpha = alpha / inverse_diagonal
    # μ_LOO,n = y_n − α_n / [Σ_y⁻¹]_nn
    loo_means = y - standardised_alpha
    # σ²_LOO,n = 1 / [Σ_y⁻¹]_nn
    loo_variances = 1.0 / inverse_diagonal

    # log σ²_LOO,n
    log_variances = jnp.log(loo_variances)
    # α_n²
    alpha_squared = alpha**2
    # (y_n − μ_LOO,n)² / σ²_LOO,n = α_n² / [Σ_y⁻¹]_nn
    squared_standardised_residual = alpha_squared / inverse_diagonal
    # log σ²_LOO,n + (y_n − μ_LOO,n)² / σ²_LOO,n
    data_terms = log_variances + squared_standardised_residual
    # log 2π
    log_two_pi = jnp.log(2.0 * jnp.pi)
    # log σ²_LOO,n + (y_n − μ_LOO,n)² / σ²_LOO,n + log 2π
    terms = data_terms + log_two_pi
    # ∑_n (…)
    total = jnp.sum(terms)
    # LOO-CV = −½ ∑_n (…)
    loo_log_likelihood = -0.5 * total

    return LOOResult(
        loo_log_likelihood=loo_log_likelihood,
        loo_means=loo_means,
        loo_variances=loo_variances,
    )


class BlockLOOResult(eqx.Module):
    """Result of `leave_block_out_cv`, for the blocks b = 0, …, B − 1.

    Attributes:
        log_likelihoods: Joint log-density log 𝒩(y_b; m_b, S_b) of each
            block given all the others; 0 for an empty block.
        means: Predictive mean of each target from the other blocks, in the
            order of y.
        variances: Predictive variance of each target from the other blocks,
            noise included, in the order of y.
    """

    log_likelihoods: Float[Array, " B"]
    means: Float[Array, " N"]
    variances: Float[Array, " N"]


def _block_sizes(
    blocks: Int[Array, " N"], num_blocks: int | None, max_block_size: int | None
) -> tuple[int, int]:
    """The static sizes, read off ``blocks`` where the caller gave none."""
    if num_blocks is not None and max_block_size is not None:
        return num_blocks, max_block_size
    try:
        counts = np.bincount(np.asarray(blocks), minlength=1)
    except jax.errors.TracerArrayConversionError:
        msg = "Under jit, leave_block_out_cv needs num_blocks and max_block_size."
        raise ValueError(msg) from None
    return (
        len(counts) if num_blocks is None else num_blocks,
        int(counts.max()) if max_block_size is None else max_block_size,
    )


def leave_block_out_cv(
    operator: lx.AbstractLinearOperator,
    y: Float[Array, " N"],
    blocks: Int[Array, " N"],
    *,
    num_blocks: int | None = None,
    max_block_size: int | None = None,
    solver: AbstractSolveStrategy | None = None,
) -> BlockLOOResult:
    """Leave out one block of targets at a time, without refitting.

        S_b = ([Σ_y⁻¹]_bb)⁻¹,   m_b = y_b − S_b α_b,   α = Σ_y⁻¹ y
        log p(y_b | rest) = −½ (α_bᵀ S_b α_b − log det [Σ_y⁻¹]_bb + P_b log 2π)

    Neighbouring readings vouch for each other, so leaving out one altimeter
    reading says little about the gap between two tracks. Leaving out the
    whole track does. The hyperparameters stay those of all the data: this
    tests the prediction, not the fit. Blocks of one target give
    `leave_one_out_cv`.

    Algorithm:
        1. Solve α = Σ_y⁻¹ y. With a dense, PSD Σ_y and no iterative
           ``solver``, keep the factor and form L_y⁻¹ once.
        2. For each block take [Σ_y⁻¹]_bb = Wᵀ W with W the columns b of
           L_y⁻¹; without a factor, solve for the columns b of Σ_y⁻¹.
        3. Factor [Σ_y⁻¹]_bb and read off m_b, S_b and the log-density.

    Args:
        operator: Training covariance Σ_y, noise included.
        y: Training targets y, less the prior mean.
        blocks: The block of each target, an integer from 0 to B − 1. The
            targets of a block need not be next to each other.
        num_blocks: Number of blocks B. Read from ``blocks`` when ``None``,
            which needs concrete values: give it under ``jit``.
        max_block_size: Size of the largest block, likewise. Smaller blocks
            are padded to it, so the memory is N times this size, or N² with
            a factor.
        solver: Optional solve strategy. An iterative one runs one solve per
            target.

    Returns:
        A `BlockLOOResult`. A block larger than ``max_block_size``, or a
        label outside 0, …, B − 1, raises.

    References:
        Ginsbourger & Schärer (2021), *Fast calculation of Gaussian process
        multiple-fold cross-validation residuals and their covariances*,
        arXiv:2101.03108. Rasmussen & Williams (2006), §5.4.2, for single
        targets.

    Examples:
        Independent targets say nothing about each other, so each block is
        predicted by the prior:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.MatrixLinearOperator(
        ...     jnp.diag(jnp.array([1.0, 2.0, 4.0])), lx.positive_semidefinite_tag
        ... )
        >>> track = jnp.array([0, 1, 0])
        >>> result = gaussx_infer.leave_block_out_cv(
        ...     covariance, jnp.array([0.5, -1.0, 2.0]), track
        ... )
        >>> bool(jnp.allclose(result.means, 0.0, atol=1e-6))
        True
        >>> bool(jnp.allclose(result.variances, jnp.array([1.0, 2.0, 4.0])))
        True
        >>> result.log_likelihoods.shape
        (2,)
    """
    size = y.shape[0]
    num_blocks, max_block_size = _block_sizes(blocks, num_blocks, max_block_size)
    labels = jnp.arange(num_blocks)
    counts = jnp.zeros(num_blocks, dtype=int).at[blocks].add(1, mode="drop")
    y = eqx.error_if(
        y,
        jnp.any(counts > max_block_size)
        | jnp.any((blocks < 0) | (blocks >= num_blocks)),
        "leave_block_out_cv: a block has more than max_block_size targets, or a "
        "label is outside 0, ..., num_blocks - 1.",
    )

    cache = build_prediction_cache(operator, y, solver=solver)
    dtype = cache.alpha.dtype
    factor = cache.factor
    if (
        factor is None
        and (solver is None or isinstance(solver, DenseSolver))
        and lx.is_positive_semidefinite(operator)
        and not _has_structured_solve(operator)
    ):
        # a sum or a tagged wrapper: factor once here, not once per block
        factor = cholesky(operator)
    # L_y⁻¹, whose columns b give [Σ_y⁻¹]_bb = Wᵀ W
    inverse_factor = (
        None if factor is None else solve_columns(factor, jnp.eye(size, dtype=dtype))
    )

    def _one_block(label):
        # The targets of the block, padded with the index N
        index = jnp.nonzero(blocks == label, size=max_block_size, fill_value=size)[0]
        used = index < size
        both = jnp.outer(used, used)
        safe = jnp.where(used, index, 0)
        if inverse_factor is not None:
            # W = L_y⁻¹ E_b
            columns = inverse_factor[:, safe]
            # [Σ_y⁻¹]_bb = Wᵀ W
            inverse_block = einsum(columns, columns, "n i, n j -> i j")
        else:
            # Σ_y⁻¹ E_b, then its rows b
            selected = jnp.zeros((size, max_block_size), dtype=dtype)
            selected = selected.at[safe, jnp.arange(max_block_size)].set(1.0)
            columns = solve_columns(operator, selected, solver=solver)
            inverse_block = columns[safe]
        # The unused rows and columns are those of the identity
        inverse_block = jnp.where(
            both, inverse_block, jnp.eye(max_block_size, dtype=dtype)
        )
        alpha = jnp.where(used, cache.alpha[safe], 0.0)
        targets = jnp.where(used, y[safe], 0.0)
        # [Σ_y⁻¹]_bb = C Cᵀ
        factor = jnp.linalg.cholesky(inverse_block)
        inverse_root = jax.scipy.linalg.solve_triangular(
            factor, jnp.eye(max_block_size, dtype=dtype), lower=True
        )
        # C⁻¹ α_b, so that α_bᵀ S_b α_b = ‖C⁻¹ α_b‖²
        whitened = inverse_root @ alpha
        # m_b = y_b − S_b α_b
        means = targets - whitened @ inverse_root
        # [S_b]_ii = ∑_k [C⁻¹]_ki²
        variances = reduce(inverse_root**2, "k i -> i", "sum")
        half_logdet = jnp.sum(jnp.log(jnp.diag(factor)))
        log_likelihood = (
            half_logdet - 0.5 * jnp.sum(whitened**2) - 0.5 * jnp.sum(used) * _LOG_2PI
        )
        return index, means, variances, log_likelihood

    index, means, variances, log_likelihoods = jax.lax.map(_one_block, labels)
    empty = jnp.zeros(size, dtype=dtype)
    return BlockLOOResult(
        log_likelihoods=log_likelihoods,
        # the padding index N falls outside and is dropped
        means=empty.at[index].set(means, mode="drop"),
        variances=empty.at[index].set(variances, mode="drop"),
    )
