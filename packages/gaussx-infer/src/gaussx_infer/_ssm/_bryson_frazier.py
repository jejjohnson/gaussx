"""Bryson-Frazier smoother: a backward pass that inverts no Σ_x,t|t−1.

The RTS smoother solves with the predicted covariance Σ_x,t+1|t. That matrix
is singular when two components of the state coincide, as the running
integrals of two averaging windows do when both open at the same moment.
The Bryson-Frazier form (Bierman 1973) reaches the same moments through an
adjoint recursion whose only inverse is that of the observation covariance
Σ_y,t, which contains the observation noise.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_infer._einx import einsum, repeat
from gaussx_infer._ssm._affine import affine_recursion
from gaussx_infer._ssm._kalman import FilterState
from gaussx_infer._ssm._utils import (
    _innovation_covariance,
    _masked_obs_inputs,
    _normalise_tv_inputs,
)
from gaussx_linalg._linalg._symmetrize import symmetrize


def _adjoint_step(
    transition_next: Float[Array, "N N"],
    obs_operator: Float[Array, "M N"],
    obs_noise_covariance: Float[Array, "M M"],
    obs: Float[Array, " M"],
    mask: Bool[Array, " M"],
    predicted_mean: Float[Array, " N"],
    predicted_covariance: Float[Array, "N N"],
) -> tuple[Float[Array, "N N"], Float[Array, " N"], Float[Array, "N N"]]:
    """The affine map of one backward step of the adjoint recursion.

        W_t = H_tᵀ Σ_y,t⁻¹ H_t,    b_t = H_tᵀ Σ_y,t⁻¹ r_t
        A_t = (I − G_t H_t)ᵀ F_t+1ᵀ = (I − W_t Σ_x,t|t−1) F_t+1ᵀ

    Σ_y,t = L_y L_yᵀ is factored once and H_t and r_t are whitened with it,
    so W_t is a Gram matrix. A masked channel has a zero row in H_t, so it
    adds nothing to W_t or b_t; a fully masked step leaves A_t = F_t+1ᵀ.

    Args:
        transition_next: Dynamics F_t+1.
        obs_operator: Observation operator H_t.
        obs_noise_covariance: Observation-error covariance Σ_ε,t.
        obs: Observation y_t.
        mask: Per-channel mask of y_t; ``True`` keeps a channel.
        predicted_mean: Predicted mean μ_x,t|t−1.
        predicted_covariance: Predicted covariance Σ_x,t|t−1.

    Returns:
        Tuple ``(A_t, b_t, W_t)``.
    """
    obs_operator, obs_noise_covariance, obs, _ = _masked_obs_inputs(
        obs_operator, obs_noise_covariance, obs, mask
    )
    # Σ_y,t = H_t Σ_x,t|t−1 H_tᵀ + Σ_ε,t
    obs_covariance = _innovation_covariance(
        obs_operator, predicted_covariance, obs_noise_covariance, woodbury=False
    )
    # L_y L_yᵀ = Σ_y,t
    obs_factor = jnp.linalg.cholesky(obs_covariance.as_matrix())
    # r_t = y_t − H_t μ_x,t|t−1
    residual = obs - obs_operator @ predicted_mean
    # L_y⁻¹ H_t
    whitened_operator = jsl.solve_triangular(obs_factor, obs_operator, lower=True)
    # L_y⁻¹ r_t
    whitened_residual = jsl.solve_triangular(obs_factor, residual, lower=True)
    # b_t = H_tᵀ Σ_y,t⁻¹ r_t
    information = einsum(
        whitened_operator, whitened_residual, "obs state, obs -> state"
    )
    # W_t = H_tᵀ Σ_y,t⁻¹ H_t
    precision = einsum(
        whitened_operator, whitened_operator, "obs row, obs col -> row col"
    )
    # W_t Σ_x,t|t−1
    precision_covariance = einsum(
        precision, predicted_covariance, "row state, state col -> row col"
    )
    # I − W_t Σ_x,t|t−1
    identity = jnp.eye(predicted_mean.shape[0], dtype=predicted_covariance.dtype)
    # A_t = (I − W_t Σ_x,t|t−1) F_t+1ᵀ
    adjoint_transition = einsum(
        identity - precision_covariance,
        transition_next,
        "row state, next state -> row next",
    )
    return adjoint_transition, information, precision


def _smoothed_moments(
    filtered_mean: Float[Array, " N"],
    filtered_covariance: Float[Array, "N N"],
    transition_next: Float[Array, "N N"],
    adjoint_next: Float[Array, " N"],
    adjoint_precision_next: Float[Array, "N N"],
) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
    """Smoothed moments of x_t from its filtered ones and the next adjoint.

        μ_x,t|T = μ_x,t|t + Σ_x,t|t F_t+1ᵀ λ_t+1
        Σ_x,t|T = Σ_x,t|t − Σ_x,t|t F_t+1ᵀ Λ_t+1 F_t+1 Σ_x,t|t

    Args:
        filtered_mean: Filtered mean μ_x,t|t.
        filtered_covariance: Filtered covariance Σ_x,t|t.
        transition_next: Dynamics F_t+1.
        adjoint_next: Adjoint vector λ_t+1.
        adjoint_precision_next: Adjoint matrix Λ_t+1.

    Returns:
        Tuple of μ_x,t|T and Σ_x,t|T.
    """
    # F_t+1 Σ_x,t|t = Cov(x_t+1, x_t ∣ y_1:t)
    cross_covariance = einsum(
        transition_next, filtered_covariance, "next state, state col -> next col"
    )
    # μ_x,t|T = μ_x,t|t + Σ_x,t|t F_t+1ᵀ λ_t+1
    smoothed_mean = filtered_mean + einsum(
        cross_covariance, adjoint_next, "next state, next -> state"
    )
    # Λ_t+1 F_t+1 Σ_x,t|t
    precision_cross = einsum(
        adjoint_precision_next, cross_covariance, "row next, next col -> row col"
    )
    # Σ_x,t|t F_t+1ᵀ Λ_t+1 F_t+1 Σ_x,t|t
    correction = einsum(
        cross_covariance, precision_cross, "next row, next col -> row col"
    )
    # Σ_x,t|T = Σ_x,t|t − Σ_x,t|t F_t+1ᵀ Λ_t+1 F_t+1 Σ_x,t|t
    return smoothed_mean, symmetrize(filtered_covariance - correction)


def bryson_frazier_smoother(
    filter_state: FilterState,
    transition: Float[Array, "*T N N"] | lx.AbstractLinearOperator,
    obs_model: Float[Array, "*T M N"] | lx.AbstractLinearOperator,
    obs_noise: Float[Array, "*T M M"] | lx.AbstractLinearOperator,
    observations: Float[Array, "T M"],
    *,
    mask: Bool[Array, " T"] | Bool[Array, "T M"] | None = None,
    parallel: bool = False,
) -> tuple[Float[Array, "T N"], Float[Array, "T N N"]]:
    """Smoother that inverts no predicted covariance, only Σ_y,t.

        μ_x,t|T = μ_x,t|t + Σ_x,t|t F_t+1ᵀ λ_t+1
        Σ_x,t|T = Σ_x,t|t − Σ_x,t|t F_t+1ᵀ Λ_t+1 F_t+1 Σ_x,t|t

    with an adjoint vector and matrix that run backwards from zero,

        λ_t = A_t λ_t+1 + H_tᵀ Σ_y,t⁻¹ r_t
        Λ_t = A_t Λ_t+1 A_tᵀ + H_tᵀ Σ_y,t⁻¹ H_t
        A_t = (I − G_t H_t)ᵀ F_t+1ᵀ

    where r_t = y_t − H_t μ_x,t|t−1 is the residual, Σ_y,t its covariance
    and G_t the Kalman gain (Bierman 1973, the modified Bryson-Frazier
    form). The moments are those of `gaussx_infer.rts_smoother`, which
    solves with Σ_x,t+1|t and so fails when that matrix is singular. It is
    singular whenever two components of the state coincide, for example the
    running integrals of `gaussx_infer.augment_with_integrals` for two
    averaging windows that open at the same moment.

    Algorithm:
        1. For every step, recompute r_t and Σ_y,t from the predicted
           moments and form A_t, H_tᵀ Σ_y,t⁻¹ r_t and H_tᵀ Σ_y,t⁻¹ H_t.
        2. Run λ_t and Λ_t backwards with `gaussx_infer.affine_recursion`.
        3. Correct the filtered moments with λ_t+1 and Λ_t+1. Bierman
           corrects the predicted moments with λ_t and Λ_t, which is equal
           but subtracts two larger matrices.

    Note:
        Σ_x,t|T is a difference of two PSD matrices. Where the filtered
        variance is many orders of magnitude above the smoothed one it loses
        all accuracy and can come out negative. That happens in the first
        steps after a diffuse prior, such as the default one of
        `gaussx_infer.IntegratedWienerSDE`, before the data pin every
        component of the state. Use a prior on the scale of the data, or
        `gaussx_infer.rts_smoother` if Σ_x,t+1|t is nonsingular.

    Args:
        filter_state: Output of `gaussx_infer.kalman_filter` or
            `gaussx_infer.parallel_kalman_filter`.
        transition: Linear dynamics F_t, one for all steps or a stack over
            time; the same one passed to the filter, as are the next four.
        obs_model: Observation operator H_t, one or a stack.
        obs_noise: Observation-error covariance Σ_ε,t, one or a stack.
        observations: Observations y_1:T, one row per step.
        mask: Observation mask, per step or per channel, as in
            `gaussx_infer.kalman_filter`. Masked entries of
            ``observations`` are never read and may be ``NaN``.
        parallel: Run the backward pass as an associative scan, with
            O(log T) depth; see `gaussx_infer.affine_recursion`.

    Returns:
        Tuple ``(smoothed_means, smoothed_covs)`` holding μ_x,t|T and
        Σ_x,t|T.

    Raises:
        TypeError: If operator-typed inputs are mixed with time-stacked
            arrays.

    Examples:
        Two copies of one random walk. The predicted covariance is singular,
        and both copies get the same smoothed mean:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> transition, process_noise = jnp.eye(2), 0.1 * jnp.ones((2, 2))
        >>> obs_model, obs_noise = jnp.array([[1.0, 0.0]]), jnp.array([[0.5]])
        >>> observations = jnp.array([[0.1], [0.3], [0.2]])
        >>> state = gaussx_infer.kalman_filter(
        ...     transition, obs_model, process_noise, obs_noise, observations,
        ...     jnp.zeros(2), jnp.ones((2, 2)),
        ... )
        >>> means, covs = gaussx_infer.bryson_frazier_smoother(
        ...     state, transition, obs_model, obs_noise, observations
        ... )
        >>> means.shape, covs.shape
        ((3, 2), (3, 2, 2))
        >>> bool(jnp.allclose(means[:, 0], means[:, 1]))
        True
    """
    num_steps, obs_size = observations.shape
    state_size = filter_state.predicted_means.shape[-1]
    dtype = filter_state.predicted_covs.dtype

    # The smoother needs no Σ_η,t (the predicted covariances hold it), so a
    # zero matrix stands in for it.
    transitions, obs_models, _, obs_noises, masks, _ = _normalise_tv_inputs(
        transition,
        obs_model,
        jnp.zeros((state_size, state_size), dtype=dtype),
        obs_noise,
        T=num_steps,
        mask=mask,
        M=obs_size,
    )
    channel_masks = (
        masks if masks.ndim == 2 else repeat(masks, "t -> t obs", obs=obs_size)
    )
    # F_t+1 for each t; the last step has no successor, and λ_T+1 = 0
    last_transition = jnp.zeros((min(num_steps, 1), state_size, state_size), dtype)
    transitions_next = jnp.concatenate([transitions[1:], last_transition])

    adjoint_transitions, informations, precisions = jax.vmap(_adjoint_step)(
        transitions_next,
        obs_models,
        obs_noises,
        observations,
        channel_masks,
        filter_state.predicted_means,
        filter_state.predicted_covs,
    )
    # λ_t and Λ_t, backwards from zero
    adjoints, adjoint_precisions = affine_recursion(
        adjoint_transitions,
        informations,
        jnp.zeros((state_size,), dtype=informations.dtype),
        noise=precisions,
        reverse=True,
        parallel=parallel,
    )
    # λ_t+1 and Λ_t+1 for each t. The last step has F_T+1 = 0, so any value
    # does there, and the first one stands in.
    return jax.vmap(_smoothed_moments)(
        filter_state.filtered_means,
        filter_state.filtered_covs,
        transitions_next,
        jnp.concatenate([adjoints[1:], adjoints[:1]]),
        jnp.concatenate([adjoint_precisions[1:], adjoint_precisions[:1]]),
    )
