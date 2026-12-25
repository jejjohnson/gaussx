"""One-step square-root Kalman predict, update and smoothing steps.

The covariance-form steps of `kalman_filter` are private, and the factor
algebra of `parallel_kalman_filter(..., square_root=True)` runs only inside
a whole-sequence scan. These functions take one step at a time on a mean
and a factor L with Σ = L Lᵀ, and never form a covariance, for a caller that
owns its own loop and whose covariances are too ill-conditioned to survive
the covariance form (Krämer and Hennig 2024): a predict and an update for
the filter, and the backward conditional and the RTS step for the smoother.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum, reduce
from gaussx_infer._ssm._parallel_kalman_factor import _factor, _solve_lower, _t, _tria


def sqrt_kalman_predict(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    transition: Float[Array, "N N"],
    chol_process_noise: Float[Array, "N N"],
) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
    """Square-root Kalman predict: push a mean and a factor through the dynamics.

        μ_x,t|t−1 = F_t μ_x,t−1|t−1
        L_x,t|t−1 L_x,t|t−1ᵀ = F_t L L ᵀ F_tᵀ + L_η L_ηᵀ

    with L = L_x,t−1|t−1 and Σ_η,t = L_η L_ηᵀ. The predicted factor is the
    lower-triangular factor of the stack [F_t L, L_η], found by a QR of its
    transpose, so the sum of the two covariances is never formed.

    Algorithm:
        1. Propagate the mean through F_t.
        2. Triangularise the D_x × 2D_x stack [F_t L, L_η] with a QR of its
           transpose, with the diagonal made non-negative.

    Note:
        The derivative of the returned factor is JAX's QR rule, which needs
        the stack to have full row rank. That holds whenever Σ_η,t is
        nonsingular.

    Args:
        mean: Filtered mean μ_x,t−1|t−1.
        chol: Square-root factor L of the filtered covariance; any square
            factor with L Lᵀ = Σ_x,t−1|t−1 will do, triangular or not.
        transition: Dynamics F_t.
        chol_process_noise: Square-root factor L_η of the model-error
            covariance Σ_η,t.

    Returns:
        Tuple ``(mean, chol)`` holding μ_x,t|t−1 and the lower-triangular
        L_x,t|t−1 with a non-negative diagonal.

    Examples:
        The factor reproduces the covariance-form prediction:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> F = jnp.array([[1.0, 0.1], [0.0, 1.0]])
        >>> mean, chol = jnp.zeros(2), jnp.eye(2)
        >>> L_eta = 0.1 * jnp.eye(2)
        >>> m, L = gaussx_infer.sqrt_kalman_predict(mean, chol, F, L_eta)
        >>> bool(jnp.allclose(L @ L.T, F @ F.T + L_eta @ L_eta.T))
        True
        >>> bool(jnp.allclose(L, jnp.tril(L)))
        True
    """
    # μ_x,t|t−1 = F_t μ_x,t−1|t−1
    predicted_mean = transition @ mean
    # F_t L
    propagated = einsum(transition, chol, "next prev, prev col -> next col")
    # L_x,t|t−1 = tria([F_t L, L_η])
    predicted_chol = _tria(jnp.block([[propagated, chol_process_noise]]))
    return predicted_mean, predicted_chol


def sqrt_kalman_update(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    obs_model: Float[Array, "M N"],
    chol_obs_noise: Float[Array, "M M"] | None,
    y: Float[Array, " M"],
) -> tuple[
    Float[Array, " N"],
    Float[Array, "N N"],
    Float[Array, " M"],
    Float[Array, "M M"],
]:
    """Square-root Kalman update: condition a mean and a factor on y = H x + ε.

        L_y L_yᵀ = Σ_y = H L Lᵀ Hᵀ + L_ε L_εᵀ
        G = L (H L)ᵀ L_y⁻ᵀ,    μ_x,t|t = μ_x,t|t−1 + G L_y⁻¹ r,    r = y − H μ_x,t|t−1
        L_x,t|t = tria([(I − G L_y⁻¹ H) L, G L_y⁻¹ L_ε])

    with L = L_x,t|t−1, ε ~ 𝒩(0, L_ε L_εᵀ) and G L_y⁻¹ the Kalman gain. The
    posterior factor is Joseph's form, a sum of two PSD terms for any gain,
    triangularised by a QR; no covariance is formed. ``chol_obs_noise=None``
    conditions exactly (ε = 0), as an ODE filter does on its residual.

    The innovation r and its factor L_y give this step's log-likelihood
    term, log 𝒩(r; 0, L_y L_yᵀ), and an ODE filter's local error estimate.

    Algorithm:
        1. Triangularise [H L, L_ε] to L_y with a QR (JAX's rule, exact
           derivatives); check its diagonal, row by row against the stack's
           row norms, for a redundant observation.
        2. Form G = L (H L)ᵀ L_y⁻ᵀ and the whitened innovation L_y⁻¹ r by
           triangular solves, then the mean.
        3. Triangularise Joseph's stack for the posterior factor.

    Note:
        With exact conditioning, or a degenerate L_ε, the posterior
        covariance is singular and has no unique Cholesky factor, so JAX's
        QR rule would divide by its zero pivots. The posterior factor is
        therefore always built with a derivative that drops the factor's
        rotation: it is exact for anything computed from L Lᵀ (means,
        covariances, log-likelihoods, the next `sqrt_kalman_predict`), but
        not for the factor's entries one by one, such as a log-determinant
        read off its diagonal. L_y keeps JAX's exact rule.

    Args:
        mean: Predicted mean μ_x,t|t−1.
        chol: Square-root factor L of the predicted covariance; any square
            factor will do.
        obs_model: Observation operator H.
        chol_obs_noise: Square-root factor L_ε of the observation-error
            covariance, or ``None`` for exact conditioning.
        y: Observation y.

    Raises:
        EquinoxRuntimeError: If a diagonal entry of L_y is at or below
            D_y ε times the norm of its row of [H L, L_ε], with ε the dtype's
            machine epsilon: an observation that is redundant given the
            others (possible only with exact or degenerate noise), where the
            gain is undefined. The test is relative to each channel's own
            size, so a change of units passes it unchanged.

    Returns:
        Tuple ``(mean, chol, innovation, chol_innovation)`` holding
        μ_x,t|t, the lower-triangular L_x,t|t, the innovation r and the
        lower-triangular L_y, each factor with a non-negative diagonal.

    Examples:
        The factor form reproduces the covariance-form update:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> mean, chol = jnp.zeros(2), jnp.array([[1.0, 0.0], [0.5, 1.0]])
        >>> H, L_eps = jnp.array([[1.0, 0.0]]), jnp.array([[0.5]])
        >>> m, L, r, L_y = gaussx_infer.sqrt_kalman_update(
        ...     mean, chol, H, L_eps, jnp.array([1.0])
        ... )
        >>> Sigma = chol @ chol.T
        >>> S = H @ Sigma @ H.T + L_eps @ L_eps.T
        >>> K = Sigma @ H.T / S
        >>> bool(jnp.allclose(m, K[:, 0] * 1.0))
        True
        >>> bool(jnp.allclose(L @ L.T, Sigma - K @ S @ K.T))
        True
        >>> round(float(L_y[0, 0] ** 2), 4)
        1.25
    """
    obs_size = obs_model.shape[0]
    # H L
    projected = einsum(obs_model, chol, "obs state, state col -> obs col")
    # L_y = tria([H L, L_ε]); without noise, tria(H L)
    obs_stack = (
        projected
        if chol_obs_noise is None
        else jnp.block([[projected, chol_obs_noise]])
    )
    chol_innovation = _tria(obs_stack)
    pivots = jnp.diagonal(chol_innovation)
    # ‖row i of [H L, L_ε]‖ = √Σ_y,ii: pivot i over it is unit-free
    row_norms = _row_norms(obs_stack)
    floor = obs_size * jnp.finfo(pivots.dtype).eps * row_norms
    chol_innovation = eqx.error_if(
        chol_innovation,
        jnp.any(pivots <= floor),
        "sqrt_kalman_update: the innovation factor is singular, so an "
        "observation is redundant given the others and the gain is undefined.",
    )

    # r = y − H μ_x,t|t−1
    innovation = y - obs_model @ mean
    # L_y⁻¹ H L, whitened before the product so that Σ_xy = L (H L)ᵀ, which
    # can overflow where the gain does not, is never formed
    whitened_projected = _solve_lower(chol_innovation, projected)
    # G = Σ_xy L_y⁻ᵀ = L (L_y⁻¹ H L)ᵀ
    scaled_gain = einsum(chol, whitened_projected, "state col, obs col -> state obs")
    # K = G L_y⁻¹, from L_yᵀ Kᵀ = Gᵀ
    gain = _t(
        jax.scipy.linalg.solve_triangular(
            chol_innovation, _t(scaled_gain), lower=True, trans="T"
        )
    )
    # μ_x,t|t = μ_x,t|t−1 + K r, by the gain rather than through L_y⁻¹ r,
    # which can overflow where K r does not
    updated_mean = mean + gain @ innovation
    # (I − K H) L = L − K (H L)
    joseph = chol - einsum(gain, projected, "state obs, obs col -> state col")
    # The posterior may be singular (exact or degenerate noise), so its
    # factor takes a derivative that does not divide by zero pivots.
    if chol_obs_noise is None:
        updated_chol = _factor(joseph)
    else:
        # K L_ε
        noise_term = einsum(gain, chol_obs_noise, "state obs, obs col -> state col")
        # L_x,t|t = tria([(I − K H) L, K L_ε])
        updated_chol = _factor(jnp.block([[joseph, noise_term]]))
    return updated_mean, updated_chol, innovation, chol_innovation


def sqrt_backward_conditional(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    transition: Float[Array, "N N"],
    chol_process_noise: Float[Array, "N N"],
) -> tuple[Float[Array, "N N"], Float[Array, " N"], Float[Array, "N N"]]:
    """Square-root backward conditional of one predict step, for a smoother.

        x_t = F_t x_t−1 + η,    x_t−1 ~ 𝒩(μ, L Lᵀ),    η ~ 𝒩(0, L_η L_ηᵀ)
        p(x_t−1 | x_t) = 𝒩(G x_t + b, L_b L_bᵀ)
        G = L (F_t L)ᵀ Σ_x,t|t−1⁻¹,    b = μ − G F_t μ
        L_b = tria([(I − G F_t) L, G L_η])

    with Σ_x,t|t−1 = L_x,t|t−1 L_x,t|t−1ᵀ the predicted covariance of
    `sqrt_kalman_predict`. The backward conditional is the update of
    x_t−1 on the next state as an observation with noise L_η, so the factor
    L_b is Joseph's stack, as in `sqrt_kalman_update`. A smoother stores
    (G, b, L_b) at each step of its filter and runs `sqrt_rts_step`
    backwards; the chain of conditionals is also the posterior as a
    Gauss-Markov process run backwards in time.

    Algorithm:
        1. Triangularise [F_t L, L_η] to L_x,t|t−1 with a QR (JAX's rule,
           exact derivatives; full rank whenever L_η is nonsingular).
        2. Form G from the cross-covariance L (F_t L)ᵀ by two triangular
           solves against L_x,t|t−1, and the offset b.
        3. Triangularise Joseph's stack for L_b.

    Note:
        After an exact update (``chol_obs_noise=None``) or from a known
        initial state, L is singular, and so is L_b. Its factor is built
        with the derivative `sqrt_kalman_update` uses for an exact
        update: exact for anything computed from L_b L_bᵀ, but not for the
        factor's entries one by one.

    Args:
        mean: Filtered mean μ_x,t−1|t−1.
        chol: Square-root factor L of the filtered covariance; any square
            factor will do.
        transition: Dynamics F_t.
        chol_process_noise: Square-root factor L_η of the model-error
            covariance Σ_η,t, nonsingular.

    Returns:
        Tuple ``(gain, offset, chol_backward)`` holding G, b and the
        lower-triangular L_b with a non-negative diagonal.

    Examples:
        The gain and the noise reproduce the covariance-form RTS step:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> F = jnp.array([[1.0, 0.1], [0.0, 1.0]])
        >>> mean, chol = jnp.zeros(2), jnp.eye(2)
        >>> L_eta = 0.1 * jnp.eye(2)
        >>> G, b, L_b = gaussx_infer.sqrt_backward_conditional(mean, chol, F, L_eta)
        >>> P_pred = F @ F.T + L_eta @ L_eta.T
        >>> bool(jnp.allclose(G, F.T @ jnp.linalg.inv(P_pred)))
        True
        >>> backward_covariance = jnp.eye(2) - G @ P_pred @ G.T
        >>> bool(jnp.allclose(L_b @ L_b.T, backward_covariance, atol=1e-5))
        True
    """
    # F_t L
    propagated = einsum(transition, chol, "next prev, prev col -> next col")
    # L_x,t|t−1 = tria([F_t L, L_η])
    predicted_chol = _tria(jnp.block([[propagated, chol_process_noise]]))
    # L_x,t|t−1⁻¹ F_t L, whitened before the product so that the
    # cross-covariance L (F_t L)ᵀ, which can overflow, is never formed
    whitened_propagated = _solve_lower(predicted_chol, propagated)
    # Σ_x,t−1 x,t L_x,t|t−1⁻ᵀ = L (L_x,t|t−1⁻¹ F_t L)ᵀ
    scaled_gain = einsum(chol, whitened_propagated, "prev col, next col -> prev next")
    # G = (Σ L⁻ᵀ) L⁻¹, from Lᵀ Gᵀ = (Σ L⁻ᵀ)ᵀ
    gain = _t(
        jax.scipy.linalg.solve_triangular(
            predicted_chol, _t(scaled_gain), lower=True, trans="T"
        )
    )
    # b = μ − G F_t μ
    offset = mean - gain @ (transition @ mean)
    # (I − G F_t) L = L − G (F_t L)
    joseph = chol - einsum(gain, propagated, "prev next, next col -> prev col")
    # G L_η
    noise_term = einsum(gain, chol_process_noise, "prev next, next col -> prev col")
    # L_b = tria([(I − G F_t) L, G L_η]), singular after an exact update
    chol_backward = _factor(jnp.block([[joseph, noise_term]]))
    return gain, offset, chol_backward


def sqrt_rts_step(
    smoothed_mean: Float[Array, " N"],
    smoothed_chol: Float[Array, "N N"],
    gain: Float[Array, "N N"],
    offset: Float[Array, " N"],
    chol_backward: Float[Array, "N N"],
) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
    """Square-root RTS step: carry a smoothed state one step back.

        μ_x,t−1|T = G μ_x,t|T + b
        L_x,t−1|T = tria([G L_x,t|T, L_b])

    with (G, b, L_b) the backward conditional p(x_t−1 | x_t) of
    `sqrt_backward_conditional`, marginalised over the smoothed state
    𝒩(μ_x,t|T, L_x,t|T L_x,t|Tᵀ). Starting from the last filtered state
    and stepping back gives the RTS smoother without forming a covariance.

    Note:
        Smoothed covariances may be singular, as after exact updates, so
        the factor uses the derivative of `sqrt_backward_conditional`: exact
        for anything computed from L Lᵀ.

    Args:
        smoothed_mean: Smoothed mean μ_x,t|T of the later state.
        smoothed_chol: Square-root factor L_x,t|T of its covariance; any
            square factor will do.
        gain: Backward gain G.
        offset: Backward offset b.
        chol_backward: Square-root factor L_b of the backward noise.

    Returns:
        Tuple ``(mean, chol)`` holding μ_x,t−1|T and the lower-triangular
        L_x,t−1|T with a non-negative diagonal.

    Examples:
        A known later state leaves the backward conditional itself:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> G, b, L_b = 0.5 * jnp.eye(2), jnp.ones(2), 0.1 * jnp.eye(2)
        >>> m, L = gaussx_infer.sqrt_rts_step(
        ...     jnp.zeros(2), jnp.zeros((2, 2)), G, b, L_b
        ... )
        >>> m.tolist()
        [1.0, 1.0]
        >>> bool(jnp.allclose(L @ L.T, L_b @ L_b.T))
        True
    """
    # μ_x,t−1|T = G μ_x,t|T + b,   L_x,t−1|T = tria([G L_x,t|T, L_b])
    return _sqrt_marginal(smoothed_mean, smoothed_chol, gain, offset, chol_backward)


def _sqrt_marginal(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    transition: Float[Array, "N N"],
    offset: Float[Array, " N"],
    chol_noise: Float[Array, "N N"],
) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
    """Moments of x' = F x + b + η, in factor form.

        μ' = F μ + b,    L' = tria([F L, L_η])

    The factor takes the derivative that drops its rotation: exact for
    anything computed from L' L'ᵀ, and finite when that is singular.

    Args:
        mean: Mean μ of x.
        chol: Square-root factor L of its covariance.
        transition: Linear map F.
        offset: Offset b.
        chol_noise: Square-root factor L_η of the noise.

    Returns:
        Tuple ``(mean, chol)`` holding μ' and L'.
    """
    # F L
    propagated = einsum(transition, chol, "next prev, prev col -> next col")
    # L' = tria([F L, L_η])
    return transition @ mean + offset, _factor(jnp.block([[propagated, chol_noise]]))


def _row_norms(X: Float[Array, "M K"]) -> Float[Array, " M"]:
    """Euclidean norm of each row, scaled first so no square overflows.

        ‖xᵢ‖ = mᵢ √(∑ⱼ (x_ij / mᵢ)²),    mᵢ = maxⱼ |x_ij|

    Args:
        X: The rows.

    Returns:
        The norm of each row; zero for a zero row.
    """
    largest = reduce(jnp.abs(X), "obs col -> obs", "max")
    # a zero row keeps its zero norm without dividing by zero
    safe = jnp.where(largest > 0, largest, jnp.ones_like(largest))
    scaled = einsum(X, 1.0 / safe, "obs col, obs -> obs col")
    return largest * jnp.sqrt(reduce(scaled**2, "obs col -> obs", "sum"))
