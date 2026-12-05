"""Gauss-Newton operators Λ + Jᵀ Λ_ε J of a residual function.

J is the Jacobian of the residual at a point, Λ_ε the precision that weights
the residual and Λ an optional precision added to it. The two constructors
build the operator with or without a stored Jacobian.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.flatten_util
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, PyTree

from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._solve_frontend import as_linear_operator


def gauss_newton_operator(
    residual_fn: Callable[[PyTree], Float[Array, "*obs"]],
    point: PyTree,
    *,
    noise_precision: lx.AbstractLinearOperator
    | Callable[[Float[Array, "*obs"]], Float[Array, "*obs"]]
    | None = None,
    prior_precision: lx.AbstractLinearOperator
    | Callable[[PyTree], PyTree]
    | None = None,
    jac: Literal["fwd", "bwd"] = "fwd",
) -> lx.AbstractLinearOperator:
    """Matrix-free Gauss-Newton precision of a residual function.

        Λ_GN = Λ_θ + J_rᵀ Λ_ε J_r,   Λ_GN v = Λ_θ v + J_rᵀ (Λ_ε (J_r v))

    J_r = ∂r/∂θ at θ⋆ is the Jacobian of the residual r, Λ_ε the noise precision
    and Λ_θ the prior precision. Λ_GN is the Gauss-Newton approximation of the
    Hessian of ½ rᵀ Λ_ε r + ½ θᵀ Λ_θ θ (Nocedal & Wright 2006, *Numerical
    Optimization*, ch. 10): it drops the second-order residual term, so it is
    PSD whenever Λ_ε and Λ_θ are. This is the sibling of
    `gauss_newton_precision` for a state too large for a dense Jacobian.

    Algorithm:
        1. With ``jac="fwd"``, linearise r at θ⋆ with `lineax.linearise` of a
           `lineax.JacobianLinearOperator`, so each matvec costs one J_r and one
           J_rᵀ product and one Λ_ε apply, and no Jacobian is formed.
        2. With ``jac="bwd"``, for an r that defines only a VJP (a ``custom_vjp``
           ODE solver, say), form J_r once by `jax.jacrev`, at one reverse pass
           per residual entry. J_r v cannot come from transposing the VJP, as
           that fails on a reverse pass that runs a ``while_loop``.
        3. Wrap v ↦ Λ_θ v + J_rᵀ (Λ_ε (J_r v)) as a PSD-tagged operator.

    Args:
        residual_fn: The residual θ ↦ r(θ).
        point: The linearisation point θ⋆, an array or a pytree of arrays.
        noise_precision: Λ_ε, as an operator on r's structure or a callable
            r ↦ Λ_ε r. Default ``None`` is the identity.
        prior_precision: Λ_θ, as an operator on θ's structure or a callable
            θ ↦ Λ_θ θ. Default ``None`` is zero, which leaves Λ_GN singular when
            J_r does not have full column rank.
        jac: How to differentiate r, ``"fwd"`` or ``"bwd"``.

    Returns:
        The lazy PSD operator Λ_GN, whose ``in_structure`` is that of ``point``.

    Raises:
        ValueError: If ``jac`` is neither ``"fwd"`` nor ``"bwd"``.

    Examples:
        For a linear residual r(θ) = H θ − y, Λ_GN is exactly Λ_θ + Hᵀ Λ_ε H:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> obs_operator = jnp.array([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
        >>> noise = lx.DiagonalLinearOperator(jnp.array([2.0, 1.0, 1.0]))
        >>> prior = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> precision = gaussx_linalg.gauss_newton_operator(
        ...     lambda params: obs_operator @ params,
        ...     jnp.zeros(2),
        ...     noise_precision=noise,
        ...     prior_precision=prior,
        ... )
        >>> [round(float(v), 4) for v in precision.mv(jnp.array([1.0, 0.0]))]
        [4.0, 4.0]
        >>> solver = gaussx_linalg.CGSolver(rtol=1e-4, atol=1e-4)
        >>> solution = solver.solve(precision, jnp.array([4.0, 4.0]))
        >>> bool(jnp.allclose(solution, jnp.array([1.0, 0.0]), atol=1e-3))
        True
    """
    if jac not in ("fwd", "bwd"):
        raise ValueError(f"jac must be 'fwd' or 'bwd', got {jac!r}.")
    tangent, adjoint = (
        _matrix_free_jacobian(residual_fn, point)
        if jac == "fwd"
        else _dense_jacobian(residual_fn, point)
    )

    def matvec(direction: PyTree) -> PyTree:
        # J_r v
        observed = tangent(direction)
        # Λ_ε J_r v
        weighted = _apply_precision(noise_precision, observed)
        # J_rᵀ Λ_ε J_r v
        data_term = adjoint(weighted)
        if prior_precision is None:
            return data_term
        # Λ_θ v
        prior_term = _apply_precision(prior_precision, direction)
        # Λ_θ v + J_rᵀ Λ_ε J_r v
        return jax.tree.map(jnp.add, prior_term, data_term)

    structure = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), point
    )
    return as_linear_operator(
        matvec, in_structure=structure, positive_semidefinite=True
    )


def _matrix_free_jacobian(
    residual_fn: Callable[[PyTree], Float[Array, "*obs"]],
    point: PyTree,
) -> tuple[Callable[[PyTree], Array], Callable[[Array], PyTree]]:
    """The tangent v ↦ J_r v and adjoint w ↦ J_rᵀ w, by forward-mode linearisation.

    Args:
        residual_fn: The residual θ ↦ r(θ).
        point: The linearisation point θ\\*.

    Returns:
        The pair ``(tangent, adjoint)``, which lineax caches at θ\\*.
    """
    jacobian = lx.linearise(
        lx.JacobianLinearOperator(lambda theta, _: residual_fn(theta), point, jac="fwd")
    )
    return jacobian.mv, jacobian.T.mv


def _dense_jacobian(
    residual_fn: Callable[[PyTree], Float[Array, "*obs"]],
    point: PyTree,
) -> tuple[Callable[[PyTree], Array], Callable[[Array], PyTree]]:
    """The tangent v ↦ J_r v and adjoint w ↦ J_rᵀ w, from a J_r by `jax.jacrev`.

    Args:
        residual_fn: The residual θ ↦ r(θ).
        point: The linearisation point θ\\*.

    Returns:
        The pair ``(tangent, adjoint)``.
    """
    flat_point, unravel_point = jax.flatten_util.ravel_pytree(point)
    _, unravel_residual = jax.flatten_util.ravel_pytree(residual_fn(point))

    def flat_residual(flat: Float[Array, " D"]) -> Float[Array, " M"]:
        # vec r(θ)
        return jnp.ravel(residual_fn(unravel_point(flat)))

    # J_r = ∂ vec r / ∂ vec θ, one reverse pass per residual entry
    jacobian = jax.jacrev(flat_residual)(flat_point)

    def tangent(direction: PyTree) -> Array:
        flat_direction, _ = jax.flatten_util.ravel_pytree(direction)
        # J_r v
        return unravel_residual(jacobian @ flat_direction)

    def adjoint(weighted: Array) -> PyTree:
        # J_rᵀ w, jnp and not einx: an empty residual leaves an empty axis
        return unravel_point(jnp.ravel(weighted) @ jacobian)

    return tangent, adjoint


def _apply_precision(
    precision: lx.AbstractLinearOperator | Callable[[PyTree], PyTree] | None,
    vector: PyTree,
) -> PyTree:
    """Apply a precision Λ to a vector v; ``None`` is the identity.

    Args:
        precision: The precision Λ: an operator, a callable matvec or ``None``.
        vector: The vector v.

    Returns:
        The product Λ v.
    """
    if precision is None:
        return vector
    if isinstance(precision, lx.AbstractLinearOperator):
        return precision.mv(vector)
    return precision(vector)


def gauss_newton_precision(
    jacobian: Float[Array, "D_obs D_latent"],
    *,
    base: lx.AbstractLinearOperator | None = None,
) -> lx.AbstractLinearOperator:
    """Gauss-Newton precision J_rᵀ J_r, optionally plus a prior precision.

        Λ_z = Λ_base + J_rᵀ J_r

    For a likelihood with residual structure r(z), the Gauss-Newton approximation
    of the Hessian ∇²_z is −J_rᵀ J_r, which gives a precision that is always PSD.

    With ``base`` (a prior precision Λ_base), returns Λ_base + J_rᵀ J_r as a
    `LowRankUpdate` on ``base``, for any D_y. `gaussx_linalg.solve` and
    `gaussx_linalg.logdet` then use the Woodbury identity and ``base``'s own structured
    solve. This is the form to use whenever the precision will be solved against.

    Without ``base``, J_rᵀ J_r has rank at most D_y. When D_y < D_z it is returned
    as a `LowRankUpdate` on a zero base, which is **singular**: it is meant as a
    summand or for ``mv``, and `gaussx_linalg.solve` and `gaussx_linalg.logdet` on it
    are undefined (``NaN``). Adding a prior afterwards (``gauss_newton_precision(J) +
    prior``) gives a plain lineax sum that is solved densely; pass ``base=prior``
    instead.

    Args:
        jacobian: Jacobian J_r of the residual, of shape (D_y, D_z).
        base: Optional prior precision Λ_base of shape (D_z, D_z). Its symmetry
            and positive-semidefiniteness tags carry over to the result.

    Returns:
        The PSD precision operator Λ_z of shape (D_z, D_z).

    Raises:
        ValueError: If ``base`` is not of shape (D_z, D_z).

    Examples:
        More residuals than latents gives a dense matrix:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> jacobian = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        >>> precision = gauss_newton_precision(jacobian)
        >>> expected = jnp.array([[2.0, 1.0], [1.0, 2.0]])
        >>> bool(jnp.allclose(precision.as_matrix(), expected))
        True

        A prior keeps the low-rank structure, so the solve is by Woodbury:

        >>> prior = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> precision = gauss_newton_precision(jacobian, base=prior)
        >>> type(precision).__name__
        'LowRankUpdate'
        >>> bool(jnp.allclose(precision.as_matrix(), expected + jnp.eye(2)))
        True

        A prior of the wrong size is rejected:

        >>> gauss_newton_precision(
        ...     jacobian, base=lx.DiagonalLinearOperator(jnp.ones(3))
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValueError: base must be (2, 2) to match the Jacobian's D_latent
    """
    obs_size, latent_size = jacobian.shape
    ones = jnp.ones(obs_size, dtype=jacobian.dtype)

    if base is not None:
        if base.in_size() != latent_size or base.out_size() != latent_size:
            raise ValueError(
                f"base must be ({latent_size}, {latent_size}) to match the "
                f"Jacobian's D_latent, got ({base.out_size()}, {base.in_size()})."
            )
        # J_rᵀ J_r is PSD, so the sum keeps whatever the prior can claim.
        tags = frozenset(
            tag
            for query, tag in (
                (lx.is_symmetric, lx.symmetric_tag),
                (lx.is_positive_semidefinite, lx.positive_semidefinite_tag),
            )
            if query(base)
        )
        # jnp, not einx: einx cannot resolve an empty Jacobian (D_y = 0).
        # J_rᵀ
        jacobian_adjoint = jnp.matrix_transpose(jacobian)
        # Λ_base + J_rᵀ J_r
        return LowRankUpdate(base=base, U=jacobian_adjoint, d=ones, tags=tags)

    if obs_size < latent_size:
        zero_base = lx.DiagonalLinearOperator(
            jnp.zeros(latent_size, dtype=jacobian.dtype)
        )
        # jnp, not einx: einx cannot resolve an empty Jacobian (D_y = 0).
        # J_rᵀ
        jacobian_adjoint = jnp.matrix_transpose(jacobian)
        # 0 + J_rᵀ J_r
        return LowRankUpdate(
            base=zero_base,
            U=jacobian_adjoint,
            d=ones,
            tags=frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
        )

    # jnp, not einx: einx cannot resolve an empty Jacobian (D_z = 0), and its
    # contraction differs from this product in the last bit.
    # J_rᵀ
    jacobian_adjoint = jnp.matrix_transpose(jacobian)
    # J_rᵀ J_r
    gauss_newton = jacobian_adjoint @ jacobian
    return lx.MatrixLinearOperator(gauss_newton, lx.positive_semidefinite_tag)
