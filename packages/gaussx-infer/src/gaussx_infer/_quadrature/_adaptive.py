"""Quadrature points that follow a likelihood narrower than the cavity."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_infer._quadrature._integrator import AbstractIntegrator
from gaussx_infer._quadrature._types import GaussianState
from gaussx_linalg._primitives._diag import diag


# log c: how much more the rule at the mode counts than the rule on the cavity.
_LOG_MODE_SHARE = math.log(1e6)
_NEWTON_STEPS = 10
# Newton steps are tried at lengths 1, 1/4, 1/16, … down to 1e-9: far below the
# mode of an exponential likelihood the full step is thousands too long.
_STEP_LENGTHS = 16


def _tilted_mode(
    log_tilted: Callable[[Float[Array, ""]], Float[Array, ""]],
    starts: Float[Array, " P"],
    cavity_variance: Float[Array, ""],
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """A mode f̂ of a scalar tilted density and the variance of its peak.

        σ̂² = 1 / max(−∂² log p_tilt(f̂) / ∂f², 1 / σ²_cav)

    Algorithm:
        1. Start at the best of ``starts``.
        2. Take a Newton step, at the best of a few lengths, and stay put if
           none is better.

    Args:
        log_tilted: Unnormalised log density a log p(y ∣ f) + log 𝒩(f ∣ μ_cav, σ²_cav).
        starts: Candidate starts.
        cavity_variance: Cavity variance σ²_cav, the widest peak allowed.

    Returns:
        Tuple ``(mode, variance)`` holding f̂ and σ̂².
    """
    slope = jax.grad(log_tilted)
    curvature = jax.grad(slope)
    # 1, ¼, 1/16, …, and 0 to stay put
    lengths = jnp.append(0.25 ** jnp.arange(_STEP_LENGTHS), 0.0)
    lengths = lengths.astype(starts.dtype)

    def precision(f: Float[Array, ""]) -> Float[Array, ""]:
        # max(−∂² log p_tilt / ∂f², 1 / σ²_cav); a NaN curvature gives 1 / σ²_cav
        return jnp.fmax(-curvature(f), 1.0 / cavity_variance)

    def newton(f: Float[Array, ""], _: None) -> tuple[Float[Array, ""], None]:
        candidates = f + lengths * jnp.nan_to_num(slope(f) / precision(f))
        values = jax.vmap(log_tilted)(candidates)
        # A NaN never wins
        best = jnp.argmax(jnp.where(jnp.isnan(values), -jnp.inf, values))
        return candidates[best], None

    values = jax.vmap(log_tilted)(starts)
    start = starts[jnp.argmax(jnp.where(jnp.isnan(values), -jnp.inf, values))]
    mode, _ = jax.lax.scan(newton, start, None, length=_NEWTON_STEPS)
    return mode, 1.0 / precision(mode)


def adaptive_points_and_weights(
    log_lik_fn: Callable[[Float[Array, " D"]], Float[Array, ""]],
    state: GaussianState,
    integrator: AbstractIntegrator,
    power: float,
) -> tuple[Float[Array, "P D"], Float[Array, " P"], Float[Array, " P"]]:
    """Points of a rule on the cavity and on the tilted peak, for a scalar latent.

        β(f) = 𝒩_cav(f) / (𝒩_cav(f) + c 𝒩_peak(f))
        weight = wᵢ β(fᵢ) on the cavity,    c wᵢ β(fᵢ) at the peak

    A rule on the cavity alone misses a likelihood much narrower than the
    cavity: every point then lies in its tail. Here the rule is placed twice,
    on 𝒩_cav = 𝒩(μ_cav, σ²_cav) and on 𝒩_peak = 𝒩(f̂, σ̂²), the Laplace
    approximation of the tilted density. Each point is weighted by the balance
    heuristic of multiple importance sampling, with the peak counted c = 10⁶
    times: the peak's points decide wherever they reach, which keeps their
    accuracy for a single peak, and the cavity's points cover the rest, such as
    the second peak of a Student-t outlier.

    The placement (f̂, σ̂²) is held fixed in derivatives. The weights are not, so
    the derivatives of the moments follow the cavity.

    Args:
        log_lik_fn: Maps a latent f of size one to log p(y ∣ f), twice
            differentiable.
        state: Cavity distribution, of dimension one.
        integrator: Point-based rule.
        power: Power-EP exponent a.

    Returns:
        Tuple ``(points, weights, log_balance)`` with twice the points of the
        rule: its own weights, and the logarithm of the factor on each. The
        factor stays a logarithm because it underflows where the peak lies far
        in the cavity's tail, until it meets the likelihood.

    Raises:
        ValueError: If the latent is not of size one.
    """
    if state.mean.shape != (1,):
        msg = f"adaptive nodes need a scalar latent, got mean shape {state.mean.shape}."
        raise ValueError(msg)
    cavity_mean, cavity_variance = state.mean[0], diag(state.cov)[0]

    def log_normal(
        f: Float[Array, ...], mean: Float[Array, ""], variance: Float[Array, ""]
    ) -> Float[Array, ...]:
        # log 𝒩(f ∣ m, v), without the constant all densities share
        return -0.5 * ((f - mean) ** 2 / variance + jnp.log(variance))

    def log_tilted(f: Float[Array, ""]) -> Float[Array, ""]:
        cavity = jax.lax.stop_gradient((cavity_mean, cavity_variance))
        return power * log_lik_fn(jnp.atleast_1d(f)) + log_normal(f, *cavity)

    cavity_points, cavity_weights, _ = integrator.points_and_weights(state)
    # (f̂, σ̂²)
    mode, variance = jax.lax.stop_gradient(
        _tilted_mode(
            log_tilted,
            jax.lax.stop_gradient(cavity_points[:, 0]),
            jax.lax.stop_gradient(cavity_variance),
        )
    )
    peak = GaussianState(
        jnp.atleast_1d(mode), lx.DiagonalLinearOperator(jnp.atleast_1d(variance))
    )
    peak_points, peak_weights, _ = integrator.points_and_weights(peak)

    points = jnp.concatenate([cavity_points, peak_points])
    # d = log 𝒩_peak − log 𝒩_cav
    log_ratio = log_normal(points[:, 0], mode, variance) - log_normal(
        points[:, 0], cavity_mean, cavity_variance
    )
    # log β = −log(1 + c eᵈ) on the cavity, log c β = −log(1/c + eᵈ) at the peak:
    # adding and subtracting log c instead costs a digit of the moments in float32
    size = cavity_weights.size
    log_balance = -jnp.concatenate(
        [
            jnp.logaddexp(0.0, log_ratio[:size] + _LOG_MODE_SHARE),
            jnp.logaddexp(-_LOG_MODE_SHARE, log_ratio[size:]),
        ]
    )
    weights = jnp.concatenate([cavity_weights, peak_weights])
    return points, weights, log_balance
