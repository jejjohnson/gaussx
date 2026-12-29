"""f(A) v of a real A that need not be symmetric, by Arnoldi.

A is a real N × N operator, v a vector and f an analytic function given on
small dense matrices (the matrix exponential, say). With m Arnoldi steps
from v,

    A Q ≈ Q H,   f(A) v ≈ Q f(H) Qᵀ v,

where Q (N × m) is orthonormal and H (m × m) upper Hessenberg. The
derivative has its own rule. Autodiff through the loop would drop the
residual at a breakdown (a constant field under diffusion ends the Krylov
space after one step), and with it the residual's derivative, which is not
zero there; it would also store the basis at every step.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable

import jax
import jax.flatten_util
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._primitives._lanczos import arnoldi_projection


def arnoldi_function_apply(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    dense_fn: Callable[[Float[Array, "m m"]], Float[Array, "m m"]],
    vector: Float[Array, " N"],
    depth: int,
    *,
    with_change: bool = False,
) -> tuple[Float[Array, " N"], Float[Array, ""]]:
    """f(A) v by m Arnoldi steps, with exact first derivatives.

        f(A) v ≈ Q f(H) Qᵀ v,   A Q ≈ Q H

    The derivative with respect to v, to the arrays the product of A holds
    and to those f holds (a time step) comes from two Krylov spaces rather
    than from the loop. With w the cotangent and Q_w, H_w from Aᵀ and w,

        v̄ = f(Aᵀ) w ≈ Q_w f(H_w) Q_wᵀ w,   Ā ≈ Q_w X Qᵀ,
        X = the upper right block of f([[H_w, (Q_wᵀ w)(Qᵀ v)ᵀ], [0, Hᵀ]]).

    So reverse mode costs m products with A, m with Aᵀ and m derivatives of
    a product, and stores N m numbers. Forward mode runs m steps from v̇ and
    2 m steps on [[A, Ȧ], [0, A]] from [0; v]. Whether m steps are enough for
    f(Aᵀ) w depends on w, not on v: a v in a small invariant subspace gives
    the exact value in few steps and its gradient may still need more.

    Args:
        matvec: The product x ↦ A x, linear and transposable.
        dense_fn: f of a small square matrix. It must be analytic on the
            spectrum of A, so that f of a block triangular matrix holds the
            derivative.
        vector: The vector v.
        depth: The number of steps m, with 1 ≤ m ≤ N.
        with_change: Whether to measure what the last m / 5 steps changed.

    Returns:
        Tuple ``(value, change)``: the product f(A) v, and ‖f(H) Qᵀ v −
        [f(H') (Qᵀ v)'; 0]‖₂ with H' the leading block of H, without a
        derivative; 0 when not asked for.
    """
    # every traced value that A or f holds, as an explicit argument
    apply, consts = jax.closure_convert(lambda x: matvec(x), vector)
    # f at size m for the value, 2 m for the derivative and m − s for the
    # change, since a converted function has a fixed size; each comes with its
    # own arrays
    sizes = [depth, 2 * depth]
    if with_change and depth > 1:
        sizes.append(shorter_depth(depth))
    functions, parameters = [], []
    for size in sizes:
        example = jnp.zeros((size, size), dtype=vector.dtype)
        function, held = jax.closure_convert(lambda matrix: dense_fn(matrix), example)
        functions.append(function)
        parameters.append(tuple(held))
    return _apply(
        apply,
        tuple(functions),
        depth,
        with_change,
        tuple(consts),
        tuple(parameters),
        vector,
    )


def shorter_depth(depth: int) -> int:
    """The number of steps m − s that m is compared with, s ≈ m / 5.

    Args:
        depth: The number of Krylov steps m ≥ 1.

    Returns:
        m − max(1, m // 5), at least 0.
    """
    return depth - max(1, depth // 5)


def change_norm(
    full: Float[Array, " m"], earlier: Float[Array, " k"] | None
) -> Float[Array, ""]:
    """‖y − [y'; 0]‖₂ for coordinates y and the shorter, earlier y'.

    Args:
        full: The coordinates y after m steps.
        earlier: The coordinates y' after m − s steps; ``None`` for no steps.

    Returns:
        The norm, without a derivative.
    """
    full = jax.lax.stop_gradient(full)
    if earlier is not None:
        count = earlier.shape[0]
        full = full.at[:count].add(-jax.lax.stop_gradient(earlier))
    return jnp.linalg.norm(full)


def _projected(
    matvec: Callable, vector: Array, depth: int
) -> tuple[Array, Array, Array]:
    """Q, H and Qᵀ v from m Arnoldi steps.

    Args:
        matvec: The product x ↦ A x.
        vector: The start vector v.
        depth: The number of steps m.

    Returns:
        Tuple ``(basis, hessenberg, coordinates)``.
    """
    # the key only draws restart vectors after a breakdown
    basis, hessenberg, _ = arnoldi_projection(matvec, vector, depth, jr.key(0))
    # Qᵀ v = ‖v‖ e₁
    return basis, hessenberg, einsum(basis, vector, "n m, n -> m")


@ft.partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2, 3))
def _apply(
    apply: Callable,
    functions: tuple[Callable, ...],
    depth: int,
    with_change: bool,
    consts: tuple,
    parameters: tuple,
    vector: Array,
) -> tuple[Array, Array]:
    """`arnoldi_function_apply` with the traced values of A and f explicit.

    Args:
        apply: The product, called as ``apply(x, *consts)``.
        functions: f for m × m, for 2 m × 2 m and, for the change, for
            (m − s) × (m − s) matrices, each called with its own entry of
            ``parameters`` behind the matrix.
        depth: The number of steps m.
        with_change: Whether to measure the change.
        consts: The arrays A holds.
        parameters: The arrays f holds, once for each function.
        vector: The vector v.

    Returns:
        Tuple ``(f(A) v, change)``.
    """
    return _evaluate(apply, functions, depth, with_change, consts, parameters, vector)[
        0
    ]


def _evaluate(
    apply: Callable,
    functions: tuple[Callable, ...],
    depth: int,
    with_change: bool,
    consts: tuple,
    parameters: tuple,
    vector: Array,
) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
    """The outputs of `_apply` and the Krylov space they came from.

    Args:
        apply: As `_apply`.
        functions: As `_apply`.
        depth: As `_apply`.
        with_change: As `_apply`.
        consts: As `_apply`.
        parameters: As `_apply`.
        vector: As `_apply`.

    Returns:
        Tuple ``((f(A) v, change), (Q, H, Qᵀ v))``.
    """
    basis, hessenberg, coordinates = _projected(
        lambda x: apply(x, *consts), vector, depth
    )
    small = einsum(functions[0](hessenberg, *parameters[0]), coordinates, "a b, b -> a")
    # Q f(H) Qᵀ v
    value = einsum(basis, small, "n m, m -> n")
    change = jnp.zeros((), value.dtype)
    if with_change:
        earlier = None
        if depth > 1:
            count = shorter_depth(depth)
            leading = functions[2](hessenberg[:count, :count], *parameters[2])
            earlier = einsum(leading, coordinates[:count], "a b, b -> a")
        change = change_norm(small, earlier)
    return (value, change), (basis, hessenberg, coordinates)


@_apply.defjvp
def _apply_jvp(
    apply: Callable,
    functions: tuple,
    depth: int,
    with_change: bool,
    primals: tuple,
    tangents: tuple,
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    """The derivative of `_apply`; see `arnoldi_function_apply`.

    Args:
        apply: The product, called as ``apply(x, *consts)``.
        functions: f for m × m, for 2 m × 2 m and, for the change, for
            (m − s) × (m − s) matrices, each called with its own entry of
            ``parameters`` behind the matrix.
        depth: The number of steps m.
        with_change: Whether to measure the change.
        primals: ``(consts, parameters, vector)``.
        tangents: Their tangents.

    Returns:
        Tuple of the outputs and their tangents; that of the change is 0.
    """
    consts, parameters, vector = primals
    size = vector.shape[0]
    outputs, (basis, hessenberg, coordinates) = _evaluate(
        apply, functions, depth, with_change, consts, parameters, vector
    )
    value, change = outputs

    def tangent(operands: tuple) -> Array:
        consts_dot, parameters_dot, vector_dot = operands

        def moved(x: Array) -> tuple[Array, Array]:
            # A x and Ȧ x
            return jax.jvp(lambda *leaves: apply(x, *leaves), consts, consts_dot)

        # α ≈ ‖Ȧ‖_F / ‖A‖_F, so that Ȧ / α is as large as A: f of a matrix with
        # one huge block would lose all its digits
        probe = jr.normal(jr.key(1), (size,), vector.dtype)
        scale = _ratio(*(jnp.linalg.norm(image) for image in moved(probe)[::-1]))

        def augmented(stacked: Array) -> Array:
            lower, upper = moved(stacked[size:])
            return jnp.concatenate(
                [apply(stacked[:size], *consts) + upper / scale, lower]
            )

        # f([[A, Ȧ / α], [0, A]]) [0; v] = [ḟ(A) v / α; f(A) v]
        stacked = jnp.concatenate([jnp.zeros_like(vector), vector])
        basis, hessenberg, coordinates = _projected(augmented, stacked, 2 * depth)
        matrix, matrix_dot = jax.jvp(
            lambda *leaves: functions[1](hessenberg, *leaves),
            parameters[1],
            parameters_dot[1],
        )
        from_operator = einsum(basis[:size], matrix, coordinates, "n a, a b, b -> n")
        # f's own derivative applied to v
        from_function = einsum(
            basis[size:], matrix_dot, coordinates, "n a, a b, b -> n"
        )
        # f(A) v̇
        (from_vector, _), _ = _evaluate(
            apply, functions, depth, False, consts, parameters, vector_dot
        )
        return from_vector + scale * from_operator + from_function

    def transpose(cotangent: Array) -> tuple:
        # Q_w, H_w and Q_wᵀ w from Aᵀ and w
        transposed = jax.linear_transpose(lambda x: apply(x, *consts), vector)
        left, left_hessenberg, left_coordinates = _projected(
            lambda x: transposed(x)[0], cotangent, depth
        )
        # [[H_w, C], [0, Hᵀ]] with C = (Q_wᵀ w)(Qᵀ v)ᵀ brought to the size of H:
        # X is linear in C, and f of a matrix with one huge block would lose
        # all its digits
        corner = einsum(left_coordinates, coordinates, "a, b -> a b")
        scale = _ratio(
            jnp.max(jnp.abs(corner)),
            jnp.maximum(
                jnp.max(jnp.abs(left_hessenberg)), jnp.max(jnp.abs(hessenberg))
            ),
        )
        block = jnp.block(
            [
                [left_hessenberg, corner / scale],
                [jnp.zeros_like(corner), rearrange(hessenberg, "a b -> b a")],
            ]
        )
        image = functions[1](block, *parameters[1])
        # Q_w f(H_w) Q_wᵀ w
        vector_bar = einsum(
            left, image[:depth, :depth], left_coordinates, "n a, a b, b -> n"
        )
        # Ā = Q_w X Qᵀ, pulled back through the products A q_j
        weights = scale * einsum(left, image[:depth, depth:], "n a, a b -> n b")

        def products(*leaves: Array) -> Array:
            return jax.vmap(lambda x: apply(x, *leaves), in_axes=1, out_axes=1)(basis)

        consts_bar = jax.vjp(products, *consts)[1](weights)
        # wᵀ Q ḟ(H) Qᵀ v, for the arrays f holds
        projected = einsum(basis, cotangent, "n m, n -> m")
        corner = einsum(projected, coordinates, "a, b -> a b")
        parameters_bar = jax.vjp(
            lambda *leaves: functions[0](hessenberg, *leaves), *parameters[0]
        )[1](corner)
        # the arrays f holds are given once per size; the first copy takes the
        # cotangent
        unused = jax.tree.map(jnp.zeros_like, parameters[1:])
        return tuple(consts_bar), (tuple(parameters_bar), *unused), vector_bar

    value_dot = _linear_with_transpose(
        tangent, transpose, tangents, value, (consts, parameters, vector)
    )
    return outputs, (value_dot, jnp.zeros_like(change))


def _ratio(size: Array, reference: Array) -> Array:
    """size / reference, or ``size`` when the reference is 0, and never 0.

    Args:
        size: A nonnegative number.
        reference: The nonnegative number to compare it with.

    Returns:
        The positive ratio, 1 when ``size`` is 0.
    """
    ratio = size / jnp.where(reference == 0, 1, reference)
    return jnp.where(ratio == 0, 1, ratio)


def _linear_with_transpose(
    forward: Callable, transpose: Callable, operands: tuple, like: Array, held: tuple
) -> Array:
    """L p for a linear map L given by itself and its transpose.

        [[I, 0], [−L, I]] [p; y] = [p; 0]   ⇒   y = L p

    ``jax.custom_derivatives.linear_call`` says this directly, but it cannot
    be used under `jax.vmap`; a linear solve with its own solver can.

    Args:
        forward: The map p ↦ L p.
        transpose: The map y ↦ Lᵀ y.
        operands: The point p.
        like: An array with the shape of L p.
        held: The arrays L depends on. Differentiating with respect to them,
            a second derivative, raises.

    Returns:
        L p.
    """
    one = _once_differentiable(jnp.ones((), like.dtype), held)
    # one array, since the transpose of the solve needs every entry of its
    # right-hand side to be a tangent, and some operands may be constants
    flat, unflatten = jax.flatten_util.ravel_pytree(operands)
    count = flat.shape[0]
    size = like.shape[0]

    def matvec(point: Array) -> Array:
        # stands for the block matrix; only its shape is used
        return one * point

    def solve(_: Callable, right: Array) -> Array:
        # [p; 0] ↦ [p; L p]
        moved = right[count:] + forward(unflatten(right[:count]))
        return jnp.concatenate([right[:count], moved])

    def transpose_solve(_: Callable, right: Array) -> Array:
        # [p̄; ȳ] ↦ [p̄ + Lᵀ ȳ; ȳ]
        pulled, _ = jax.flatten_util.ravel_pytree(transpose(right[count:]))
        return jnp.concatenate([right[:count] + pulled, right[count:]])

    start = jnp.concatenate([flat, jnp.zeros((size,), flat.dtype)])
    result = jax.lax.custom_linear_solve(matvec, start, solve, transpose_solve)
    return result[count:].astype(like.dtype)


@jax.custom_jvp
def _once_differentiable(value: Array, held: tuple) -> Array:
    """``value`` itself, with a derivative in ``held`` that raises.

    Args:
        value: Any array.
        held: The arrays whose derivative does not exist here.

    Returns:
        ``value``.
    """
    return value


@_once_differentiable.defjvp
def _once_differentiable_jvp(primals: tuple, tangents: tuple) -> tuple:
    """Refuse the second derivative instead of returning a wrong one."""
    raise NotImplementedError(
        "f(A) v by Arnoldi has first derivatives only; use the dense f(A) for a "
        "second one."
    )
