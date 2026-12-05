"""The Hessian ∇²f(θ⋆) of a scalar function as a matrix-free operator.

f maps parameters θ (an array or a pytree of arrays with N entries in all)
to a scalar, and θ⋆ is the point where the Hessian H = ∇²f(θ⋆) is taken.
H is symmetric when f is twice continuously differentiable.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import lineax as lx
from jaxtyping import Array, Float, PyTree


def hessian_operator(
    fn: Callable[[PyTree], Float[Array, ""]],
    point: PyTree,
    *,
    tags: object | frozenset[object] = lx.symmetric_tag,
    linearise: bool = True,
) -> lx.AbstractLinearOperator:
    """Matrix-free Hessian ∇²f(θ⋆) of a scalar function at a point.

        H v = d/dε ∇f(θ⋆ + ε v) |_(ε = 0) = jvp(∇f, θ⋆, v)

    Each matvec is a forward-over-reverse Hessian-vector product (Pearlmutter
    1994): one forward pass of ∇f with its tangent, about 2 to 4 gradient
    evaluations and O(N) memory, and no N × N matrix. Unlike
    `gauss_newton_operator`, it keeps the second-order residual terms, so it
    is the curvature for Newton-CG, a Laplace approximation of an objective
    that is not least squares, and curvature diagnostics.

    The default tag is symmetric only: a Hessian is PSD only where f is
    convex, so a caller who knows that (at a minimum, say) passes
    ``tags=lx.positive_semidefinite_tag``, which lets a solve take CG or
    Cholesky.

    Algorithm:
        1. With ``linearise=True``, run `jax.linearize` of ∇f at θ⋆ once: the
           forward pass of ∇f is stored, and each matvec applies only the
           linear map. This pays off where the same H is applied many times
           (CG, Lanczos, Hutchinson), at the memory of one ∇f evaluation.
        2. With ``linearise=False``, each matvec runs `jax.jvp` of ∇f, for an
           f whose stored forward pass would not fit in memory.
        3. Wrap v ↦ H v as a `lineax.FunctionLinearOperator` on the structure
           of ``point``, with ``tags``.

    Args:
        fn: The scalar function θ ↦ f(θ).
        point: The point θ⋆, an array or a pytree of arrays.
        tags: lineax tags of H; the default is ``lineax.symmetric_tag``.
        linearise: Store the linearisation of ∇f at θ⋆ (default) or recompute
            it at every matvec.

    Returns:
        The lazy operator H, whose ``in_structure`` and ``out_structure`` are
        those of ``point``.

    Examples:
        The Hessian of f(θ) = ½ θᵀ A θ − bᵀ θ is A:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = jnp.array([[3.0, 1.0], [1.0, 2.0]])
        >>> b = jnp.array([1.0, 1.0])
        >>> def f(theta):
        ...     return 0.5 * theta @ A @ theta - b @ theta
        >>> H = gaussx_linalg.hessian_operator(
        ...     f, jnp.zeros(2), tags=lx.positive_semidefinite_tag
        ... )
        >>> [round(float(v), 4) for v in H.mv(jnp.array([1.0, 0.0]))]
        [3.0, 1.0]

        A Newton step solves ∇²f(θ⋆) δ = −∇f(θ⋆) by CG, without forming H:

        >>> import jax
        >>> theta = jnp.zeros(2)
        >>> step = gaussx_linalg.solve(
        ...     H, -jax.grad(f)(theta), solver=gaussx_linalg.CGSolver()
        ... )
        >>> bool(jnp.allclose(A @ step, b, atol=1e-4))
        True
    """
    gradient = jax.grad(fn)
    if linearise:
        # θ⋆ ↦ ∇f(θ⋆), linearised once: v ↦ H v
        _, matvec = jax.linearize(gradient, point)
    else:

        def matvec(direction: PyTree) -> PyTree:
            # H v = jvp(∇f, θ⋆, v)
            _, product = jax.jvp(gradient, (point,), (direction,))
            return product

    structure = jax.eval_shape(lambda: point)
    return lx.FunctionLinearOperator(matvec, structure, tags)
