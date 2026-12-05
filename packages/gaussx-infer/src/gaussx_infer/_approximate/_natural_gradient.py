"""Natural-gradient primitives: damped updates, PSD correction, Gauss-Newton.

The damped update interpolates natural parameters with a step size γ; the
Riemannian correction keeps the damped precision positive definite; and the two
Gauss-Newton constructors build Jᵀ Λ J with or without a stored Jacobian.
"""

from __future__ import annotations

import jax
import jax.flatten_util
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._operators._block_tridiag import BlockTriDiag


def damped_natural_update(
    nat1_old: Float[Array, " d"],
    nat2_old: lx.AbstractLinearOperator | Float[Array, "d d"],
    nat1_target: Float[Array, " d"],
    nat2_target: lx.AbstractLinearOperator | Float[Array, "d d"],
    lr: float | Float[Array, ""] = 1.0,
) -> tuple[Float[Array, " d"], lx.AbstractLinearOperator | Float[Array, "d d"]]:
    """Damped update in natural-parameter space.

        nat1 ← (1 − γ) nat1 + γ nat1_target
        nat2 ← (1 − γ) nat2 + γ nat2_target

    The universal primitive of iterative approximate inference (EP, VI, Newton,
    PL): every method reduces to computing target natural parameters and applying
    this update.

    The update is linear, so it is convention-agnostic: it works with the +Λ_x of
    `gaussx_infer.newton_update` and `gaussx_infer.cavity_distribution` and with the −½
    Λ_x of `gaussx_infer.blr_diag_update` and `gaussx_infer.mean_cov_to_natural` alike.
    Both arguments must use the same one; mixing them silently flips the sign and halves
    the precision.

    Args:
        nat1_old: Current first natural parameter.
        nat2_old: Current second natural parameter: an array, a `BlockTriDiag`
            or any linear operator.
        nat1_target: Target first natural parameter.
        nat2_target: Target second natural parameter.
        lr: Step size γ; 1 is the undamped update.

    Returns:
        Tuple ``(nat1_new, nat2_new)``. Arrays stay arrays and two `BlockTriDiag`
        stay one; any other pair of operators comes back as a dense operator.

    Raises:
        TypeError: If one of ``nat2_old`` and ``nat2_target`` is an operator and
            the other an array.

    Examples:
        Halfway between two array parameters:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> nat1, nat2 = damped_natural_update(
        ...     jnp.zeros(2), jnp.eye(2), jnp.ones(2), 3.0 * jnp.eye(2), lr=0.5
        ... )
        >>> bool(jnp.allclose(nat1, 0.5)), bool(jnp.allclose(nat2, 2.0 * jnp.eye(2)))
        (True, True)

        Operators come back as an operator:

        >>> unit = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> _, nat2 = damped_natural_update(jnp.zeros(2), unit, jnp.ones(2), unit)
        >>> bool(jnp.allclose(nat2.as_matrix(), jnp.eye(2)))
        True

        Mixing an array with an operator is rejected:

        >>> damped_natural_update(
        ...     jnp.zeros(2), jnp.eye(2), jnp.ones(2), unit
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        TypeError: nat2_old and nat2_target must both be arrays or both be linear ...
    """
    # (1 − γ) nat1 + γ nat1_target
    nat1_new = (1.0 - lr) * nat1_old + lr * nat1_target

    # Anything that is not an operator is an array-like (NumPy arrays and
    # nested lists included); normalise those before dispatching on type.
    if not isinstance(nat2_old, lx.AbstractLinearOperator):
        nat2_old = jnp.asarray(nat2_old)
    if not isinstance(nat2_target, lx.AbstractLinearOperator):
        nat2_target = jnp.asarray(nat2_target)

    if isinstance(nat2_old, jax.Array) and isinstance(nat2_target, jax.Array):
        # (1 − γ) nat2 + γ nat2_target
        nat2_new: lx.AbstractLinearOperator | Float[Array, "d d"] = (
            1.0 - lr
        ) * nat2_old + lr * nat2_target
    elif isinstance(nat2_old, BlockTriDiag) and isinstance(nat2_target, BlockTriDiag):
        # (1 − γ) nat2 + γ nat2_target, keeping the block structure
        nat2_new = (1.0 - lr) * nat2_old + lr * nat2_target
    elif isinstance(nat2_old, lx.AbstractLinearOperator) and isinstance(
        nat2_target, lx.AbstractLinearOperator
    ):
        # (1 − γ) nat2 + γ nat2_target
        nat2_matrix = (1.0 - lr) * nat2_old.as_matrix() + lr * nat2_target.as_matrix()
        nat2_new = lx.MatrixLinearOperator(nat2_matrix)
    else:
        msg = (
            "nat2_old and nat2_target must both be arrays or both be linear "
            f"operators, got {type(nat2_old).__name__} and "
            f"{type(nat2_target).__name__}."
        )
        raise TypeError(msg)

    return nat1_new, nat2_new


def riemannian_psd_correction(
    hessian: Float[Array, "d d"],
    site_precision: Float[Array, "d d"],
    site_covariance: Float[Array, "d d"],
    lr: float | Float[Array, ""] = 1.0,
) -> Float[Array, "d d"]:
    """Riemannian gradient correction for PSD precision updates.

        C = Λ_site + ∇²_x
        ∇²_x,psd = ∇²_x − ½ γ C Σ_site C

    Stabilises Newton, EP and VI when the raw Hessian ∇²_x is indefinite.

    The corrected Hessian itself is **not** guaranteed to be negative
    semi-definite: with ∇²_x = diag(−1, 2), Λ_site = I and γ = 0.1 it has
    eigenvalues [−1, 1.55]. What the correction guarantees is that the damped
    precision update stays positive definite. With Σ_site = Λ_site⁻¹,

        (1 − γ) Λ_site − γ ∇²_x,psd
            = ½ Λ_site + ½ (I − γ C Σ_site) Λ_site (I − γ Σ_site C)

    which follows by expanding both sides to Λ_site − γ C + (γ² / 2) C Σ_site C.
    The right-hand side is a positive definite matrix plus a positive
    semi-definite one.

    Args:
        hessian: Raw second derivative ∇²_x.
        site_precision: Current site precision Λ_site.
        site_covariance: Current site covariance Σ_site.
        lr: Step size γ.

    Returns:
        The corrected Hessian ∇²_x,psd.

    Examples:
        The case above:

        >>> import jax.numpy as jnp
        >>> hessian = jnp.diag(jnp.array([-1.0, 2.0]))
        >>> corrected = riemannian_psd_correction(
        ...     hessian, jnp.eye(2), jnp.eye(2), lr=0.1
        ... )
        >>> bool(jnp.allclose(jnp.diag(corrected), jnp.array([-1.0, 1.55])))
        True

        At Λ_site = −∇²_x there is nothing to correct:

        >>> corrected = riemannian_psd_correction(-jnp.eye(2), jnp.eye(2), jnp.eye(2))
        >>> bool(jnp.allclose(corrected, -jnp.eye(2)))
        True
    """
    # C = Λ_site + ∇²_x
    gap = site_precision + hessian
    # C Σ_site
    gap_covariance = gap @ site_covariance
    # C Σ_site C
    correction = gap_covariance @ gap
    # ∇²_x − ½ γ C Σ_site C
    return hessian - 0.5 * lr * correction
