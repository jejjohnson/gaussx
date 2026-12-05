"""Fixed-point smoother: a smoothed state kept current as a filter runs forward.

`rts_smoother` needs every filtered step stored before it runs backward. The
fixed-point smoother instead carries the smoothed moments at one save time s,
and their cross-covariance with the current state, forward with the filter.
Its carry has a fixed size however many steps follow, so a long or adaptive
run can return smoothed values on a save grid under ``jit`` without storing
the trajectory (Krämer 2025).
"""

from __future__ import annotations

import equinox as eqx
import lineax as lx
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum
from gaussx_infer._quadrature._types import GaussianState
from gaussx_infer._ssm._kalman import _kalman_predict, _kalman_update
from gaussx_infer._ssm._utils import _innovation_covariance
from gaussx_linalg._linalg._linalg import solve_rows
from gaussx_linalg._linalg._symmetrize import symmetrize


class FixedPointState(eqx.Module):
    """Carry of the fixed-point smoother for one save time s.

        filtered: p(x_t ∣ y_1:t)
        smoothed: p(x_s ∣ y_1:t)
        cross:    Cov(x_s, x_t ∣ y_1:t)

    Attributes:
        filtered: Filtered state at the current time t, mean μ_x,t|t and
            covariance Σ_x,t|t.
        smoothed: State at the save time s given every observation up to t.
        cross: Cross-covariance C_t = Cov(x_s, x_t ∣ y_1:t), D_x × D_x.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> state = gaussx_infer.GaussianState(
        ...     mean=jnp.zeros(2), cov=lx.MatrixLinearOperator(jnp.eye(2))
        ... )
        >>> fp = gaussx_infer.fixed_point_init(state)
        >>> fp.cross.shape
        (2, 2)
    """

    filtered: GaussianState
    smoothed: GaussianState
    cross: Float[Array, "N N"]


def _psd(matrix: Float[Array, "N N"]) -> lx.AbstractLinearOperator:
    """A symmetrised covariance as a PSD-tagged operator.

    Args:
        matrix: Covariance, symmetric up to rounding.

    Returns:
        The symmetrised matrix, tagged positive semidefinite.
    """
    return lx.MatrixLinearOperator(symmetrize(matrix), lx.positive_semidefinite_tag)


def fixed_point_init(state: GaussianState) -> FixedPointState:
    """Start the fixed-point smoother at a save time s from the filtered state.

        p(x_s ∣ y_1:s) = p(x_t ∣ y_1:t) at t = s,    C_s = Σ_x,s|s

    At the save time the smoothed state is the filtered one, and its
    cross-covariance with the current state is that state's covariance.
    Both covariances become PSD-tagged dense operators, the form every step
    returns, so the carry keeps one pytree structure under `jax.lax.scan`.

    Args:
        state: Filtered state p(x_s ∣ y_1:s) at the save time.

    Returns:
        The carry, with ``smoothed`` equal to ``filtered``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> state = gaussx_infer.GaussianState(
        ...     mean=jnp.ones(2), cov=lx.MatrixLinearOperator(2.0 * jnp.eye(2))
        ... )
        >>> fp = gaussx_infer.fixed_point_init(state)
        >>> fp.smoothed.mean.tolist(), fp.cross.tolist()
        ([1.0, 1.0], [[2.0, 0.0], [0.0, 2.0]])
    """
    covariance = state.cov.as_matrix()
    # the carry's own form, whatever operator the caller passed
    start = GaussianState(mean=state.mean, cov=_psd(covariance))
    return FixedPointState(filtered=start, smoothed=start, cross=covariance)


def fixed_point_step(
    fp: FixedPointState,
    transition: Float[Array, "N N"],
    process_noise: Float[Array, "N N"],
    obs_model: Float[Array, "M N"],
    obs_noise: Float[Array, "M M"],
    y: Float[Array, " M"],
) -> FixedPointState:
    """One fixed-point smoother step: predict and update, then refresh x_s.

        C_t|t−1 = C_t−1 F_tᵀ
        Σ_y,t = H_t Σ_x,t|t−1 H_tᵀ + Σ_ε,t,    r_t = y_t − H_t μ_x,t|t−1
        G_t = Σ_x,t|t−1 H_tᵀ Σ_y,t⁻¹,    G_s,t = C_t|t−1 H_tᵀ Σ_y,t⁻¹
        μ_x,t|t = μ_x,t|t−1 + G_t r_t,    Σ_x,t|t = Σ_x,t|t−1 − G_t Σ_y,t G_tᵀ
        μ_s|t = μ_s|t−1 + G_s,t r_t,     Σ_s|t = Σ_s|t−1 − G_s,t H_t C_t|t−1ᵀ
        C_t = C_t|t−1 − G_s,t H_t Σ_x,t|t−1 = C_t|t−1 (I − G_t H_t)ᵀ

    This is a Kalman filter on the augmented state [x_t; x_s], with the
    transition blockdiag(F_t, I), process noise on x_t only and the
    observation of x_t only, written without forming the 2D_x state: x_s
    is frozen, so its block of the augmented filter needs only the
    cross-covariance C_t to receive each new innovation.

    Algorithm:
        1. Predict and update the filtered moments with `kalman_filter`'s
           own steps, and predict the cross-covariance.
        2. Solve Σ_y,t for the saved state's gain G_s,t.
        3. Update the smoothed state and C_t with the same innovation.

    Args:
        fp: The carry from `fixed_point_init` or the previous step.
        transition: Dynamics F_t.
        process_noise: Model-error covariance Σ_η,t.
        obs_model: Observation operator H_t.
        obs_noise: Observation-error covariance Σ_ε,t.
        y: Observation y_t.

    Returns:
        The carry at t, with the same shapes as ``fp``.

    Examples:
        After the steps that follow s, the smoothed state at s has used
        their observations:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> state = gaussx_infer.GaussianState(
        ...     mean=jnp.zeros(1), cov=lx.MatrixLinearOperator(jnp.eye(1))
        ... )
        >>> fp = gaussx_infer.fixed_point_init(state)
        >>> one = jnp.eye(1)
        >>> fp = gaussx_infer.fixed_point_step(
        ...     fp, one, 0.0 * one, one, one, jnp.ones(1)
        ... )
        >>> round(float(fp.smoothed.mean[0]), 4)
        0.5
    """
    filtered_cov = fp.filtered.cov.as_matrix()
    smoothed_cov = fp.smoothed.cov.as_matrix()
    # μ_x,t|t−1 = F_t μ, Σ_x,t|t−1 = F_t Σ F_tᵀ + Σ_η,t
    predicted_mean, predicted_cov = _kalman_predict(
        fp.filtered.mean,
        filtered_cov,
        transition,
        process_noise,
        transition_op=None,
    )
    # C_t|t−1 = C_t−1 F_tᵀ
    predicted_cross = einsum(fp.cross, transition, "s prev, next prev -> s next")
    # r_t = y_t − H_t μ_x,t|t−1
    residual = y - obs_model @ predicted_mean
    # μ_x,t|t and Σ_x,t|t, `kalman_filter`'s own update
    filtered_mean, filtered_cov, _ = _kalman_update(
        predicted_mean,
        predicted_cov,
        obs_model,
        obs_noise,
        residual,
        0.0,
        obs_size=obs_model.shape[0],
        solver=None,
        woodbury_innovation=False,
    )
    filtered = GaussianState(mean=filtered_mean, cov=_psd(filtered_cov))

    # Σ_y,t = H_t Σ_x,t|t−1 H_tᵀ + Σ_ε,t
    obs_covariance = _innovation_covariance(obs_model, predicted_cov, obs_noise)
    # C_t|t−1 H_tᵀ, and G_s,t = C_t|t−1 H_tᵀ Σ_y,t⁻¹
    saved_obs = einsum(predicted_cross, obs_model, "s col, obs col -> s obs")
    saved_gain = solve_rows(obs_covariance, saved_obs)
    # μ_s|t = μ_s|t−1 + G_s,t r_t, Σ_s|t = Σ_s|t−1 − G_s,t (C_t|t−1 H_tᵀ)ᵀ
    smoothed = GaussianState(
        mean=fp.smoothed.mean + saved_gain @ residual,
        cov=_psd(smoothed_cov - einsum(saved_gain, saved_obs, "i obs, j obs -> i j")),
    )
    # H_t Σ_x,t|t−1, and C_t = C_t|t−1 − G_s,t H_t Σ_x,t|t−1
    obs_state = einsum(obs_model, predicted_cov, "obs state, state col -> obs col")
    cross = predicted_cross - einsum(saved_gain, obs_state, "s obs, obs j -> s j")
    return FixedPointState(filtered=filtered, smoothed=smoothed, cross=cross)
