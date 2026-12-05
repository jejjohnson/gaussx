"""Bayesian Learning Rule (BLR) updates of a Gaussian's natural parameters.

A Gaussian q(x) = 𝒩(μ_x, Λ_x⁻¹) has natural parameters (Λ_x μ_x, −½ Λ_x), the
``nat1`` and ``nat2`` below. With a step size γ and the derivatives g and ∇²_x of
the log-likelihood at μ_x, one BLR step moves them towards the Newton target
(g − ∇²_x μ_x, ½ ∇²_x). ``nat2`` may also be stored as +Λ_x (``convention``).
"""

from __future__ import annotations

from typing import Literal

import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._strategies._base import AbstractSolverStrategy
from gaussx_linalg._strategies._dispatch import dispatch_solve


NaturalConvention = Literal["expfam", "precision"]


def _to_expfam(nat2, convention: NaturalConvention):
    """Read −½ Λ_x from either convention of the second natural parameter.

    Args:
        nat2: Second natural parameter, −½ Λ_x or +Λ_x.
        convention: ``"expfam"`` when ``nat2`` is −½ Λ_x, ``"precision"`` when
            it is +Λ_x.

    Returns:
        The exponential-family parameter −½ Λ_x.

    Raises:
        ValueError: If ``convention`` is neither of the two.
    """
    if convention == "expfam":
        return nat2
    if convention == "precision":
        # −½ Λ_x
        return -0.5 * nat2
    raise ValueError(
        f"convention must be 'expfam' (eta2 = -Lambda/2) or 'precision' "
        f"(nat2 = +Lambda), got {convention!r}."
    )


def _from_expfam(eta2, convention: NaturalConvention):
    """Write −½ Λ_x in the caller's convention; the inverse of `_to_expfam`.

    Args:
        eta2: Exponential-family parameter −½ Λ_x.
        convention: ``"expfam"`` returns it as is; anything else returns +Λ_x.

    Returns:
        The second natural parameter in the caller's convention.
    """
    # Λ_x = −2 (−½ Λ_x)
    return eta2 if convention == "expfam" else -2.0 * eta2


def blr_diag_update(
    nat1: Float[Array, " d"],
    nat2_diag: Float[Array, " d"],
    grad: Float[Array, " d"],
    hessian_diag: Float[Array, " d"],
    lr: float | Float[Array, ""],
    *,
    convention: NaturalConvention = "expfam",
) -> tuple[Float[Array, " d"], Float[Array, " d"]]:
    """Damped BLR step on the natural parameters of a diagonal Gaussian.

        μ_x = (Λ_x μ_x) / Λ_x
        Λ_x μ_x ← (1 − γ) Λ_x μ_x + γ (g − h ⊙ μ_x)
        −½ Λ_x ← (1 − γ) (−½ Λ_x) + γ (½ h)

    with g the gradient and h the diagonal of ∇²_x of the log-likelihood.

    Algorithm:
        1. Convert ``nat2_diag`` to −½ Λ_x and recover the mean μ_x.
        2. Form the Newton target (g − h ⊙ μ_x, ½ h).
        3. Interpolate both parameters towards it with step size γ.

    Args:
        nat1: Current first natural parameter Λ_x μ_x, in both conventions.
        nat2_diag: Current diagonal second natural parameter, −½ Λ_x or +Λ_x.
        grad: Gradient g of the log-likelihood.
        hessian_diag: Diagonal h of ∇²_x of the log-likelihood, negative where
            it is log-concave.
        lr: Step size γ.
        convention: Convention of ``nat2_diag`` and of the returned parameter.
            ``"expfam"`` (default) is −½ Λ_x, matching
            `gaussx_infer.mean_cov_to_natural`; ``"precision"`` is +Λ_x, matching
            `gaussx_infer.newton_update` and `gaussx_infer.cavity_distribution`.
            `gaussx_infer.damped_natural_update` is linear, so it works in either as
            long as both of its arguments share it.

    Returns:
        Tuple ``(nat1_new, nat2_new)``, the updated natural parameters.

    Raises:
        ValueError: If ``convention`` is unknown.

    Examples:
        A unit Gaussian at its Newton target does not move:

        >>> import jax.numpy as jnp
        >>> mean = jnp.array([1.0, 2.0])
        >>> nat1, nat2 = blr_diag_update(
        ...     mean, -0.5 * jnp.ones(2), jnp.zeros(2), -jnp.ones(2), 0.5
        ... )
        >>> bool(jnp.allclose(nat1, mean)), bool(jnp.allclose(nat2, -0.5))
        (True, True)

        The precision convention reads and returns +Λ_x:

        >>> _, precision = blr_diag_update(
        ...     mean, jnp.ones(2), jnp.zeros(2), -jnp.ones(2), 0.5,
        ...     convention="precision",
        ... )
        >>> bool(jnp.allclose(precision, 1.0))
        True

        An unknown convention is rejected:

        >>> blr_diag_update(
        ...     mean, jnp.ones(2), mean, mean, 0.5, convention="other"
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValueError: convention must be 'expfam' (eta2 = -Lambda/2) or 'precision' ...
    """
    nat2_expfam = _to_expfam(nat2_diag, convention)
    # μ_x = (Λ_x μ_x) / Λ_x
    mean = nat1 / (-2.0 * nat2_expfam)

    # --- Newton target ---
    # g − h ⊙ μ_x
    nat1_target = grad - hessian_diag * mean
    # ½ h = −½ (−h)
    nat2_target = -0.5 * (-hessian_diag)

    # --- damped update ---
    # (1 − γ) Λ_x μ_x + γ (g − h ⊙ μ_x)
    nat1_new = (1.0 - lr) * nat1 + lr * nat1_target
    # (1 − γ) (−½ Λ_x) + γ (½ h)
    nat2_new = (1.0 - lr) * nat2_expfam + lr * nat2_target

    return nat1_new, _from_expfam(nat2_new, convention)


def blr_full_update(
    nat1: Float[Array, " d"],
    nat2: Float[Array, "d d"],
    grad: Float[Array, " d"],
    hessian: Float[Array, "d d"],
    lr: float | Float[Array, ""],
    *,
    solver: AbstractSolverStrategy | None = None,
    convention: NaturalConvention = "expfam",
) -> tuple[Float[Array, " d"], Float[Array, "d d"]]:
    """Damped BLR step on the natural parameters of a full-rank Gaussian.

        μ_x = Λ_x⁻¹ (Λ_x μ_x)
        Λ_x μ_x ← (1 − γ) Λ_x μ_x + γ (g − ∇²_x μ_x)
        −½ Λ_x ← (1 − γ) (−½ Λ_x) + γ (½ ∇²_x)

    with g the gradient and ∇²_x the Hessian of the log-likelihood.

    Algorithm:
        1. Convert ``nat2`` to −½ Λ_x and solve Λ_x μ_x for the mean.
        2. Form the Newton target (g − ∇²_x μ_x, ½ ∇²_x).
        3. Interpolate both parameters towards it with step size γ.

    Args:
        nat1: Current first natural parameter Λ_x μ_x, in both conventions.
        nat2: Current second natural parameter, −½ Λ_x or +Λ_x.
        grad: Gradient g of the log-likelihood.
        hessian: Hessian ∇²_x of the log-likelihood, negative definite where it
            is log-concave.
        lr: Step size γ.
        solver: Solver strategy for Λ_x; ``None`` uses structural dispatch.
        convention: Convention of ``nat2`` and of the returned parameter.
            ``"expfam"`` (default) is −½ Λ_x, matching
            `gaussx_infer.mean_cov_to_natural`; ``"precision"`` is +Λ_x, matching
            `gaussx_infer.newton_update` and `gaussx_infer.cavity_distribution`.
            `gaussx_infer.damped_natural_update` is linear, so it works in either as
            long as both of its arguments share it.

    Returns:
        Tuple ``(nat1_new, nat2_new)``, the updated natural parameters.

    Raises:
        ValueError: If ``convention`` is unknown.

    Examples:
        A unit Gaussian at its Newton target does not move:

        >>> import jax.numpy as jnp
        >>> mean, eye = jnp.array([1.0, 2.0]), jnp.eye(2)
        >>> nat1, nat2 = blr_full_update(
        ...     mean, -0.5 * eye, jnp.zeros(2), -eye, 0.5
        ... )
        >>> bool(jnp.allclose(nat1, mean)), bool(jnp.allclose(nat2, -0.5 * eye))
        (True, True)

        The precision convention reads and returns +Λ_x:

        >>> _, precision = blr_full_update(
        ...     mean, eye, jnp.zeros(2), -eye, 0.5, convention="precision"
        ... )
        >>> bool(jnp.allclose(precision, eye))
        True
    """
    nat2_expfam = _to_expfam(nat2, convention)
    # Λ_x = −2 (−½ Λ_x)
    precision = -2.0 * nat2_expfam
    precision_op = lx.MatrixLinearOperator(precision, lx.positive_semidefinite_tag)
    # μ_x = Λ_x⁻¹ (Λ_x μ_x)
    mean = dispatch_solve(precision_op, nat1, solver)

    # --- Newton target ---
    # g − ∇²_x μ_x
    nat1_target = grad - hessian @ mean
    # ½ ∇²_x
    nat2_target = 0.5 * hessian

    # --- damped update ---
    # (1 − γ) Λ_x μ_x + γ (g − ∇²_x μ_x)
    nat1_new = (1.0 - lr) * nat1 + lr * nat1_target
    # (1 − γ) (−½ Λ_x) + γ (½ ∇²_x)
    nat2_new = (1.0 - lr) * nat2_expfam + lr * nat2_target

    return nat1_new, _from_expfam(nat2_new, convention)
