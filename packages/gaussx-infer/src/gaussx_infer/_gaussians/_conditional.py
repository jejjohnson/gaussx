"""Conditional Gaussian p(x_A ∣ x_B = b) of a joint Gaussian from observed entries.

The joint x ~ 𝒩(μ, Σ) splits into the free entries x_A, indexed by A, and the
observed entries x_B, indexed by B, with observed values b. The blocks of μ
and Σ follow the index sets: μ_A, μ_B, Σ_AA, Σ_AB, Σ_BB and Σ_BA = Σ_ABᵀ.

`linear_gaussian_update` conditions instead on a linear observation
y = H x + ε, with prior 𝒩(x_b, B) and noise ε ~ 𝒩(0, R), keeping H, B and R as
operators. `condition_linear` does the same for few observations, exact ones
(R = 0) included, and returns the posterior covariance as a rank-M
`LowRankUpdate` of the prior.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float, Int

from gaussx_infer._einx import rearrange
from gaussx_infer._gaussians._state import GaussianState
from gaussx_linalg._linalg._linalg import solve_matrix
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._primitives._submatrix import submatrix
from gaussx_linalg._solve_frontend import as_linear_operator
from gaussx_linalg._strategies._base import (
    AbstractSolverStrategy,
    AbstractSolveStrategy,
)
from gaussx_linalg._strategies._dispatch import dispatch_solve


class LinearGaussianPosterior(eqx.Module):
    """Posterior 𝒩(x_a, P_a) of `linear_gaussian_update`.

    Attributes:
        mean: The posterior mean x_a.
        cov: The lazy posterior covariance P_a, a PSD-tagged N × N operator.
    """

    mean: Float[Array, "*state"]
    cov: lx.AbstractLinearOperator


def linear_gaussian_update(
    prior_mean: Float[Array, "*state"],
    prior_cov: lx.AbstractLinearOperator,
    obs_operator: lx.AbstractLinearOperator,
    obs_cov: lx.AbstractLinearOperator,
    obs: Float[Array, "*obs"],
    *,
    solver: lx.AbstractLinearSolver | AbstractSolveStrategy | None = None,
) -> LinearGaussianPosterior:
    """Matrix-free posterior of a linear-Gaussian observation.

        S = H B Hᵀ + R,   G = B Hᵀ S⁻¹
        x_a = x_b + G (y − H x_b)
        P_a = (I − G H) B (I − G H)ᵀ + G R Gᵀ

    This is the best linear unbiased estimate of Lorenc (1986), "Analysis
    methods for numerical weather prediction", *Q. J. R. Meteorol. Soc.* 112,
    1177-1194, doi:10.1002/qj.49711247414. P_a equals B − B Hᵀ S⁻¹ H B, but
    the Joseph form (`gaussx_infer.joseph_update`) keeps its accuracy when R is small
    against H B Hᵀ, where the subtraction cancels. Each P_a matvec costs three
    B matvecs and two S solves, and B⁻¹ is never applied, so a smooth B that
    CG cannot invert is fine. For masked observations, pass a masked H and
    `gaussx_linalg.masked_obs_covariance` as R.

    `gaussx_infer.kalman_gain` and `gaussx_linalg.schur_complement` are the dense paths.

    Algorithm:
        1. Compose S = H B Hᵀ + R lazily, tagged positive semidefinite.
        2. Solve S v = y − H x_b, and set x_a = x_b + B Hᵀ v.
        3. Wrap P_a as a lazy operator in Joseph form, combining its two
           gain products into the two S solves per matvec.

    Args:
        prior_mean: The prior mean x_b, in the shape B acts on.
        prior_cov: The prior covariance B, N × N.
        obs_operator: The linear observation operator H, M × N.
        obs_cov: The noise covariance R, M × M.
        obs: The observation y, in the shape R acts on.
        solver: How to solve against S. Default ``None`` is `gaussx_linalg.solve`,
            which materialises S; pass `gaussx_linalg.CGSolver` to stay matrix-free.

    Returns:
        The posterior mean and lazy covariance. P_a is symmetric only up to
        the tolerance of the S solve, and is tagged PSD regardless.

    Examples:
        One observed entry with unit prior and noise halves its variance:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> import gaussx_infer
        >>> B = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> H = lx.MatrixLinearOperator(jnp.array([[1.0, 0.0]]))
        >>> R = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> posterior = gaussx_infer.linear_gaussian_update(
        ...     jnp.zeros(2), B, H, R, jnp.array([1.0])
        ... )
        >>> [round(float(v), 4) for v in posterior.mean]
        [0.5, 0.0]
        >>> [round(float(v), 4) for v in gaussx_linalg.diag(posterior.cov)]
        [0.5, 1.0]
    """
    adjoint = obs_operator.T
    # S = H B Hᵀ + R
    innovation_cov = lx.TaggedLinearOperator(
        obs_operator @ prior_cov @ adjoint + obs_cov, lx.positive_semidefinite_tag
    )
    # d = y − H x_b
    innovation = obs - obs_operator.mv(prior_mean)
    # v = S⁻¹ d
    weights = dispatch_solve(innovation_cov, innovation, solver)
    # x_a = x_b + B Hᵀ v
    mean = prior_mean + prior_cov.mv(adjoint.mv(weights))

    def posterior_mv(direction: Float[Array, "*state"]) -> Float[Array, "*state"]:
        # Gᵀ v = S⁻¹ H B v
        gain_adjoint = dispatch_solve(
            innovation_cov, obs_operator.mv(prior_cov.mv(direction)), solver
        )
        # B (I − G H)ᵀ v = B (v − Hᵀ Gᵀ v)
        joseph_direction = prior_cov.mv(direction - adjoint.mv(gain_adjoint))
        # S⁻¹ (R Gᵀ v − H B (I − G H)ᵀ v)
        correction = dispatch_solve(
            innovation_cov,
            obs_cov.mv(gain_adjoint) - obs_operator.mv(joseph_direction),
            solver,
        )
        # (I − G H) B (I − G H)ᵀ v + G R Gᵀ v
        return joseph_direction + prior_cov.mv(adjoint.mv(correction))

    cov = as_linear_operator(
        posterior_mv,
        in_structure=prior_cov.in_structure(),
        positive_semidefinite=True,
    )
    return LinearGaussianPosterior(mean=mean, cov=cov)


def conditional(
    loc: Float[Array, " N"],
    cov: lx.AbstractLinearOperator,
    obs_idx: Int[Array, " M"],
    obs_values: Float[Array, " M"],
    *,
    solver: AbstractSolverStrategy | None = None,
) -> tuple[Float[Array, " R"], lx.AbstractLinearOperator]:
    """Conditional p(x_A ∣ x_B = b) of a joint Gaussian 𝒩(μ, Σ) from observed entries.

        μ_A|B = μ_A + Σ_AB Σ_BB⁻¹ (b − μ_B)
        Σ_A|B = Σ_AA − Σ_AB Σ_BB⁻¹ Σ_BA

    B holds the observed indices and A the remaining, free ones, in
    increasing order.

    Algorithm:
        1. Validate the observed indices B (on the host when concrete, with
           `equinox.error_if` when traced).
        2. Extract Σ_AA, Σ_AB and Σ_BB by structural dispatch, so structured
           operators (diagonal, block-diagonal) are not materialised whole.
        3. Solve Σ_BB⁻¹ (b − μ_B) and update the mean.
        4. Solve Σ_BB⁻¹ Σ_BA with one factorisation, update the covariance
           and symmetrise it.

    Args:
        loc: Mean μ of the joint Gaussian.
        cov: Covariance Σ of the joint Gaussian.
        obs_idx: Observed indices B.
        obs_values: Observed values b of x_B.
        solver: Solver strategy for Σ_BB; ``None`` uses structural dispatch.

    Returns:
        Tuple ``(cond_mean, cond_cov)`` holding μ_A|B and Σ_A|B, the latter
        as a PSD-tagged `lineax.MatrixLinearOperator`.

    Raises:
        ValueError: If ``obs_idx`` is not 1D, does not match ``obs_values``
            in shape, or, when it is concrete, is out of bounds or contains
            duplicates.
        EquinoxRuntimeError: At run time, if a traced ``obs_idx`` is out of
            bounds or contains duplicates.

    Note:
        Usable under ``jax.jit``. Concrete indices (NumPy or JAX constants,
        including ones closed over by the jitted function) are validated
        on the host; traced indices are validated at run time with
        `equinox.error_if`, since an out-of-bounds gather would otherwise
        be silently clamped.

    Examples:
        Observe the second of two correlated entries:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> joint = jnp.array([[2.0, 1.0], [1.0, 2.0]])
        >>> covariance = lx.MatrixLinearOperator(joint, lx.positive_semidefinite_tag)
        >>> mean, cov = gaussx_infer.conditional(
        ...     jnp.zeros(2), covariance, jnp.array([1]), jnp.array([1.0])
        ... )
        >>> bool(jnp.allclose(mean, jnp.array([0.5])))
        True
        >>> bool(jnp.allclose(cov.as_matrix(), jnp.array([[1.5]])))
        True

        Independent entries keep their prior block:

        >>> diagonal = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0, 3.0]))
        >>> mean, cov = gaussx_infer.conditional(
        ...     jnp.ones(3), diagonal, jnp.array([0]), jnp.array([5.0])
        ... )
        >>> bool(jnp.allclose(cov.as_matrix(), jnp.diag(jnp.array([2.0, 3.0]))))
        True

        Duplicate indices are rejected:

        >>> gaussx_infer.conditional(
        ...     jnp.zeros(2), covariance, jnp.array([1, 1]), jnp.ones(2)
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValueError: obs_idx must not contain duplicates.
    """
    size = loc.shape[0]
    obs_values = jnp.asarray(obs_values, dtype=loc.dtype)

    if isinstance(obs_idx, Tracer):
        obs_idx = obs_idx.astype(jnp.int32)
        _check_shapes(obs_idx, obs_values)
        bad = jnp.any((obs_idx < 0) | (obs_idx >= size)) | jnp.any(
            jnp.diff(jnp.sort(obs_idx)) == 0
        )
        # Attached to obs_idx, which feeds both outputs, so the check cannot
        # be dead-code-eliminated when a caller uses only one of them.
        obs_idx = eqx.error_if(
            obs_idx,
            bad,
            f"obs_idx must be within bounds [0, {size}) and must not contain "
            "duplicates.",
        )
    else:
        # Cast before validating, so e.g. [1.1, 1.2] is caught as the
        # duplicate [1, 1] it becomes.
        idx_np = np.asarray(obs_idx).astype(np.int32)
        _check_shapes(idx_np, obs_values)
        if np.any((idx_np < 0) | (idx_np >= size)):
            raise ValueError(f"obs_idx must be within bounds [0, {size}).")
        if np.any(np.diff(np.sort(idx_np)) == 0):
            raise ValueError("obs_idx must not contain duplicates.")
        obs_idx = jnp.asarray(idx_np)

    # --- index sets ---
    # A, the complement of B, in increasing order
    free_mask = jnp.ones(size, dtype=bool).at[obs_idx].set(False)
    free_idx = jnp.where(free_mask, size=size - obs_idx.shape[0])[0]

    # --- blocks ---
    # Structural dispatch avoids materialising the whole joint Σ for
    # structured operators (Diagonal, BlockDiag); unstructured ones fall
    # back to full materialisation, where there is no cheaper alternative.
    # Σ_AA
    free_covariance = submatrix(cov, free_idx, free_idx)
    # Σ_AB
    cross_covariance = submatrix(cov, free_idx, obs_idx)
    # Σ_BB
    observed_covariance = submatrix(cov, obs_idx, obs_idx)
    # μ_A
    free_mean = loc[free_idx]
    # μ_B
    observed_mean = loc[obs_idx]

    # --- mean ---
    # b − μ_B
    residual = obs_values - observed_mean
    observed_covariance_op = lx.MatrixLinearOperator(
        observed_covariance, lx.positive_semidefinite_tag
    )
    # Σ_BB⁻¹ (b − μ_B)
    solved_residual = dispatch_solve(observed_covariance_op, residual, solver)
    # μ_A|B = μ_A + Σ_AB Σ_BB⁻¹ (b − μ_B)
    cond_mean = free_mean + cross_covariance @ solved_residual

    # --- covariance ---
    # jnp, not einx: A or B may be empty here, and einx rejects a zero axis.
    # Σ_BA = Σ_ABᵀ
    cross_covariance_transpose = cross_covariance.T
    # Σ_BB⁻¹ Σ_BA, one factorisation for every column in the PSD path
    solved_cross = solve_matrix(
        observed_covariance_op, cross_covariance_transpose, solver=solver
    )
    # jnp, not einx: A or B may be empty here, and einx rejects a zero axis.
    # Σ_AB Σ_BB⁻¹ Σ_BA
    correction = cross_covariance @ solved_cross
    # Σ_A|B = Σ_AA − Σ_AB Σ_BB⁻¹ Σ_BA
    cond_cov_matrix = free_covariance - correction
    # Round-off leaves Σ_A|B slightly asymmetric.
    cond_cov_matrix = symmetrize(cond_cov_matrix)
    cond_cov = lx.MatrixLinearOperator(cond_cov_matrix, lx.positive_semidefinite_tag)

    return cond_mean, cond_cov


def _check_shapes(obs_idx, obs_values: Float[Array, " M"]) -> None:
    """Check that the observed indices B and values b are matching 1D arrays.

    Args:
        obs_idx: Observed indices B, as a NumPy or JAX array.
        obs_values: Observed values b.

    Raises:
        ValueError: If ``obs_idx`` is not 1D or its shape differs from
            ``obs_values``.
    """
    if obs_idx.ndim != 1:
        raise ValueError("obs_idx must be a 1D array.")
    if obs_values.shape != obs_idx.shape:
        raise ValueError("obs_values must have the same shape as obs_idx.")


def condition_linear(
    state: GaussianState,
    H: lx.AbstractLinearOperator,
    y: Float[Array, " M"],
    *,
    noise: lx.AbstractLinearOperator | None = None,
) -> GaussianState:
    """Condition a Gaussian on linear observations H x = y, matrix-free.

        S = H Σ Hᵀ + R = L Lᵀ,   U = Σ Hᵀ L⁻ᵀ
        μ' = μ + U L⁻¹ (y − H μ)
        Σ' = Σ − Σ Hᵀ S⁻¹ H Σ = Σ − U Uᵀ

    The prior is x ~ 𝒩(μ, Σ) with x ∈ ℝ^D_x, and the observation is
    y = H x + ε with ε ~ 𝒩(0, R) for M observations; ``noise=None`` is
    exact conditioning, R = 0. Σ is applied M times and never formed, so a
    structured or lazy prior stays matrix-free; the only factorisation is the
    Cholesky factor L of the M × M matrix S. The posterior covariance is the
    rank-M `LowRankUpdate` Σ − U Uᵀ with shared factors, tagged PSD.

    `linear_gaussian_update` is the lazy alternative for many observations,
    when the M × M matrix S is itself too large to form; it needs R > 0.

    Algorithm:
        1. Apply Hᵀ and then Σ to the M unit vectors of observation space,
           giving the rows of H Σ, shape (M, D_x).
        2. Form S = H Σ Hᵀ + R, shape (M, M), and its Cholesky factor L,
           raising if S is not numerically positive definite: a pivot with
           Lᵢᵢ² ≤ 10 M ε Sᵢᵢ marks a dependent observation.
        3. U = Σ Hᵀ L⁻ᵀ by one triangular solve; μ' = μ + U L⁻¹ (y − H μ).
        4. Return Σ' = Σ − U Uᵀ as a `LowRankUpdate` of the prior covariance.

    Args:
        state: The prior 𝒩(μ, Σ): mean μ of shape (D_x,) and covariance Σ, a
            D_x × D_x operator.
        H: The observation operator H, M × D_x.
        y: The observations y, shape (M,).
        noise: The noise covariance R, M × M; ``None`` conditions exactly.

    Returns:
        The posterior 𝒩(μ', Σ'), its covariance a PSD-tagged `LowRankUpdate`
        of rank M on the prior covariance.

    Raises:
        EquinoxRuntimeError: If S is not positive definite, as when exact
            observations are redundant (H has dependent rows and R = 0).

    Examples:
        Observing the sum of two independent unit-variance entries:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> prior = gaussx_infer.GaussianState(
        ...     mean=jnp.zeros(2), cov=lx.DiagonalLinearOperator(jnp.ones(2))
        ... )
        >>> H = lx.MatrixLinearOperator(jnp.array([[1.0, 1.0]]))
        >>> posterior = gaussx_infer.condition_linear(prior, H, jnp.array([2.0]))
        >>> [round(float(v), 4) for v in posterior.mean]
        [1.0, 1.0]
        >>> [round(float(v), 4) for v in jnp.diag(posterior.cov.as_matrix())]
        [0.5, 0.5]

        With noise R = 1 the observation counts for less:

        >>> R = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> noisy = gaussx_infer.condition_linear(prior, H, jnp.array([2.0]), noise=R)
        >>> [round(float(v), 4) for v in noisy.mean]
        [0.6667, 0.6667]

        The covariance is a rank-1 update of the prior:

        >>> type(posterior.cov).__name__, posterior.cov.rank
        ('LowRankUpdate', 1)
    """
    mean = state.mean
    prior_cov = state.cov
    dtype = mean.dtype
    num_obs = H.out_size()

    # --- H Σ, row by row ---
    unit_vectors = jnp.eye(num_obs, dtype=dtype)
    # rows Hᵀ eⱼ, shape (M, D_x)
    obs_rows = jax.vmap(H.transpose().mv)(unit_vectors)
    # rows Σ Hᵀ eⱼ, shape (M, D_x)
    cov_obs_rows = jax.vmap(prior_cov.mv)(obs_rows)

    # --- S = H Σ Hᵀ + R and its Cholesky factor ---
    # rows H Σ Hᵀ eⱼ, shape (M, M); S is symmetric
    innovation_cov = jax.vmap(H.mv)(cov_obs_rows)
    if noise is not None:
        # a direct dense R: S is M × M and dense already
        innovation_cov = innovation_cov + noise.as_matrix()
    innovation_cov = symmetrize(innovation_cov)
    # S = L Lᵀ, a small dense M × M factorisation
    factor = jnp.linalg.cholesky(innovation_cov)
    # Lᵢᵢ² is the part of Sᵢᵢ that the earlier observations do not explain; a
    # redundant exact observation leaves a round-off pivot, not a NaN, so the
    # pivot is compared with Sᵢᵢ (NaN fails the comparison too)
    pivot_sq = jnp.diag(factor) ** 2
    tolerance = 10 * num_obs * jnp.finfo(dtype).eps
    factor = eqx.error_if(
        factor,
        ~jnp.all(pivot_sq > tolerance * jnp.diag(innovation_cov)),
        "condition_linear: S = H Σ Hᵀ + R is not positive definite; exact "
        "observations must be linearly independent (or pass noise=R).",
    )

    # --- U = Σ Hᵀ L⁻ᵀ ---
    # L⁻¹ H Σ, shape (M, D_x)
    whitened_rows = jax.scipy.linalg.solve_triangular(factor, cov_obs_rows, lower=True)
    # U, shape (D_x, M)
    low_rank_factor = rearrange(whitened_rows, "m d -> d m")

    # --- mean ---
    # L⁻¹ (y − H μ)
    whitened_innovation = jax.scipy.linalg.solve_triangular(
        factor, jnp.asarray(y, dtype) - H.mv(mean), lower=True
    )
    # μ' = μ + U L⁻¹ (y − H μ)
    posterior_mean = mean + low_rank_factor @ whitened_innovation

    # --- covariance ---
    # Σ' = Σ − U Uᵀ
    posterior_cov = LowRankUpdate(
        prior_cov,
        low_rank_factor,
        -jnp.ones(num_obs, dtype=dtype),
        tags=lx.positive_semidefinite_tag,
    )
    return GaussianState(mean=posterior_mean, cov=posterior_cov)
