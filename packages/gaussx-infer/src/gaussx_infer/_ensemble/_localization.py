"""Covariance localization: the Hadamard-localized ensemble Kalman gain.

The taper matrices are arguments. gaussx holds no correlation functions or
distances: `kernellib.localization_matrix` and kernellib's tapers build them.
"""

from __future__ import annotations

import lineax as lx
from jaxtyping import Array, Float

from gaussx_infer._ensemble._ensemble_stats import (
    _check_obs_noise_shape,
    ensemble_cross_covariance,
)
from gaussx_linalg._linalg._linalg import solve_rows
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._strategies._base import AbstractSolverStrategy


def _check_localization_shapes(
    state_size: int,
    obs_size: int,
    localization: Float[Array, "N M"] | None,
    obs_localization: Float[Array, "M M"] | None,
    *,
    localization_name: str = "localization",
    obs_localization_name: str = "obs_localization",
) -> None:
    """Check the taper shapes; ``obs_localization`` only counts with a taper.

    Args:
        state_size: State length D_x.
        obs_size: Observation length D_y.
        localization: State-observation taper ρ_xy, or ``None``.
        obs_localization: Observation-observation taper ρ_yy, or ``None``.
        localization_name: Name used for the state-observation taper in errors.
        obs_localization_name: Name used for the observation taper in errors.

    Raises:
        ValueError: If a taper given alongside ``localization`` has the wrong
            shape.
    """
    if localization is None:
        return
    # Broadcast-compatible but wrong shapes are the danger: a (D_x, 1) taper
    # repeats one observation's taper across all D_y, and a (1, 1)
    # obs_localization rescales the whole observation covariance. Both give a
    # plausible, wrong gain rather than an error.
    if localization.shape != (state_size, obs_size):
        raise ValueError(
            f"{localization_name} must have shape ({state_size}, {obs_size}) to "
            f"match particles and obs_particles, got {localization.shape}."
        )
    if obs_localization is not None and obs_localization.shape != (obs_size, obs_size):
        raise ValueError(
            f"{obs_localization_name} must have shape ({obs_size}, {obs_size}) to "
            f"match obs_particles, got {obs_localization.shape}."
        )


def localized_kalman_gain(
    particles: Float[Array, "J N"],
    obs_particles: Float[Array, "J M"],
    obs_noise: lx.AbstractLinearOperator,
    rho_xy: Float[Array, "N M"],
    rho_yy: Float[Array, "M M"],
    *,
    solver: AbstractSolverStrategy | None = None,
    bessel: bool = True,
) -> Float[Array, "N M"]:
    """Ensemble Kalman gain with Hadamard (Schur-product) localization.

        G = (ρ_xy ⊙ Σ̂_xy) (ρ_yy ⊙ Σ̂_h + Σ_ε)⁻¹

    where Σ̂_xy is the state-observation sample cross-covariance and Σ̂_h the
    sample covariance of the observation-space ensemble. Tapering removes
    spurious long-range sample correlations; because Gaspari-Cohn is positive
    definite, the Schur product theorem keeps ρ_yy ⊙ Σ̂_h positive semi-definite,
    so the observation covariance stays invertible.

    This is the localized counterpart of `ensemble_kalman_gain`. The Hadamard
    product destroys the low-rank structure, so Σ_y is materialised and the
    solve costs O(D_x D_y + D_y³). The unlocalized gain is the c → ∞ limit,
    ρ_xy = ρ_yy = 1.

    Algorithm:
        1. Form the sample covariances Σ̂_xy and Σ̂_h.
        2. Taper them by ρ_xy and ρ_yy.
        3. Add Σ_ε and symmetrise to get Σ_y.
        4. Solve for the gain G row by row.

    Args:
        particles: Prior ensemble x⁽ᵉ⁾ in state space.
        obs_particles: Its image h⁽ᵉ⁾ = h(x⁽ᵉ⁾) in observation space.
        obs_noise: Observation-error covariance Σ_ε.
        rho_xy: State-observation taper ρ_xy.
        rho_yy: Observation-observation taper ρ_yy.
        solver: Solver strategy for the dense Σ_y; ``None`` uses structural
            dispatch.
        bessel: Use the 1 / (|ℰ| − 1) divisor (the EnKF convention, default).

    Returns:
        The dense localized Kalman gain G.

    Raises:
        ValueError: If the two ensembles have different sizes, or if
            ``obs_noise`` or the tapers do not match the state and observation
            dimensions, or if ``bessel`` is set with |ℰ| < 2.

    Examples:
        Unit tapers recover the unlocalized gain:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> particles = jr.normal(jr.key(0), (8, 3))
        >>> obs_particles = particles[:, :2]
        >>> obs_noise = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> gain = gaussx_infer.localized_kalman_gain(
        ...     particles, obs_particles, obs_noise, jnp.ones((3, 2)), jnp.ones((2, 2))
        ... )
        >>> plain = gaussx_infer.ensemble_kalman_gain(
        ...     particles, obs_particles, obs_noise
        ... )
        >>> bool(jnp.allclose(gain, plain, atol=1e-4))
        True

        A zero taper removes that coupling from the gain:

        >>> rho_xy = jnp.ones((3, 2)).at[2, :].set(0.0)
        >>> gain = gaussx_infer.localized_kalman_gain(
        ...     particles, obs_particles, obs_noise, rho_xy, jnp.ones((2, 2))
        ... )
        >>> bool(jnp.allclose(gain[2], 0.0))
        True
    """
    if particles.shape[0] != obs_particles.shape[0]:
        raise ValueError(
            "particles and obs_particles must share the same ensemble size, "
            f"got J={particles.shape[0]} and J={obs_particles.shape[0]}."
        )
    state_size, obs_size = particles.shape[1], obs_particles.shape[1]
    _check_obs_noise_shape(obs_size, obs_noise)
    _check_localization_shapes(
        state_size,
        obs_size,
        rho_xy,
        rho_yy,
        localization_name="rho_xy",
        obs_localization_name="rho_yy",
    )
    # Σ̂_xy
    cross_covariance = ensemble_cross_covariance(
        particles, obs_particles, bessel=bessel
    )
    # Σ̂_h
    obs_ensemble_covariance = ensemble_cross_covariance(
        obs_particles, obs_particles, bessel=bessel
    )

    # ρ_xy ⊙ Σ̂_xy
    localized_cross = rho_xy * cross_covariance
    # Σ_y = ρ_yy ⊙ Σ̂_h + Σ_ε
    obs_covariance = rho_yy * obs_ensemble_covariance + obs_noise.as_matrix()
    obs_covariance = symmetrize(obs_covariance)
    obs_covariance_op = lx.MatrixLinearOperator(
        obs_covariance, lx.positive_semidefinite_tag
    )
    # G = (ρ_xy ⊙ Σ̂_xy) Σ_y⁻¹, row by row since Σ_y is symmetric
    return solve_rows(obs_covariance_op, localized_cross, solver=solver)
