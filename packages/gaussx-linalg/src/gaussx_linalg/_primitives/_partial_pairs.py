"""Derivatives of a partial eigen- or singular value decomposition.

A is applied to vectors only, and an iteration (Lanczos) returned its top K
pairs. Autodiff through that iteration is right for the values and wrong
for the vectors as soon as the Krylov space closes early: at a breakdown the
loop drops a residual that is zero and has a derivative that is not
(gh-1059). A covariance of low rank plus σ² I always does that. The rules
here use the pairs and not the way they were found:

    dθ_k = u_kᵀ dA u_k
    du_k = ∑_j≠k u_j (u_jᵀ dA u_k) / (θ_k − θ_j) + (θ_k I − A)⁺ P dA u_k,

with j over the other K − 1 pairs and P the projector onto the complement of
all K, where θ_k I − A is definite and the last term is a CG solve. They
hold for converged pairs, need no loop to be stored, and can be
differentiated again.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.linalg
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum


def _products(
    operator: lx.AbstractLinearOperator, columns: Float[Array, "N K"]
) -> Float[Array, "M K"]:
    """A X, column by column.

    Args:
        operator: The operator A.
        columns: The matrix X.

    Returns:
        The products.
    """
    return jax.vmap(operator.mv, in_axes=1, out_axes=1)(columns)


def _outside(
    basis: Float[Array, "N K"], columns: Float[Array, "N C"]
) -> Float[Array, "N C"]:
    """(I − U Uᵀ) X for an orthonormal U.

    Args:
        basis: The basis U.
        columns: The matrix X.

    Returns:
        The part of X orthogonal to U.
    """
    inner = einsum(basis, columns, "n a, n c -> a c")
    return columns - einsum(basis, inner, "n a, a c -> n c")


def _symmetric_part(matrix: Float[Array, "K K"]) -> Float[Array, "K K"]:
    """(M + Mᵀ) / 2.

    Args:
        matrix: The square matrix M.

    Returns:
        Its symmetric part.
    """
    return (matrix + matrix.T) / 2


def _inverse_gaps(values: Float[Array, " K"]) -> Float[Array, "K K"]:
    """1 / (θ_k − θ_j) at entry (j, k), and 0 for equal values.

    Equal values leave their vectors free up to a rotation. With the 0 a
    function of their span, as U Uᵀ, has the right derivative; one that pairs
    each vector with its value, as U diag(θ) Uᵀ, loses the entries of dA that
    would split them, which no derivative of (θ, U) can carry.

    Args:
        values: The values θ.

    Returns:
        The K × K matrix.
    """
    gaps = einx.subtract("k, j -> j k", values, values)
    return jnp.where(gaps == 0, 0, 1 / jnp.where(gaps == 0, 1, gaps))


def _definite_solve(
    matvec: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    rhs: Float[Array, " N"],
    noise: Float[Array, ""],
) -> Float[Array, " N"]:
    """B⁻¹ b by CG for a definite B, and NaN when CG did not get there.

    Args:
        matvec: The product with the symmetric positive definite B, of
            size one.
        rhs: The right-hand side b.
        noise: The rounding error of a product, under which CG cannot go.

    Returns:
        The solution. Its derivative is implicit, of any order.
    """
    double = rhs.dtype == jnp.float64
    # where CG stops, and what counts as solved
    target, enough = (1e-11, 1e-6) if double else (1e-6, 1e-2)

    def solve(matvec: Callable, rhs: Array) -> Array:
        size = jnp.max(jnp.abs(rhs))
        scale = jnp.where(size == 0, 1, size)
        scaled = rhs / scale
        operator = lx.FunctionLinearOperator(
            matvec,
            jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
            lx.positive_semidefinite_tag,
        )
        solver = lx.CG(
            rtol=0.0,
            # an array, which lineax only compares with
            atol=jnp.clip(noise, target, enough / 10),  # ty: ignore[invalid-argument-type]
            max_steps=min(1000, 20 * rhs.shape[0]),
        )
        solution = lx.linear_solve(operator, scaled, solver, throw=False).value
        residual = jnp.max(jnp.abs(matvec(solution) - scaled))
        # a silent wrong derivative is worse than none
        return jnp.where(residual <= enough, scale * solution, jnp.nan)

    return jax.lax.custom_linear_solve(matvec, rhs, solve, symmetric=True)


def _solve_outside(
    products: Callable[[Float[Array, " N"]], Float[Array, " N"]],
    basis: Float[Array, "N C"],
    shifts: Float[Array, " K"],
    rhs: Float[Array, "N K"],
    sign: int,
) -> Float[Array, "N K"]:
    """(μ_k I − A)⁺ b_k on the complement of a basis, one CG solve per column.

    Where μ_k I − A is zero to rounding there, the answer is 0: μ_k is then
    one of many equal values, inside the K pairs and out (a covariance of
    rank below K, with or without noise), and as in `_inverse_gaps` its
    vector is free up to a rotation.

    Args:
        products: The product with the symmetric A.
        basis: Orthonormal basis to stay orthogonal to, which holds the
            vectors of μ_1, …, μ_K.
        shifts: The shifts μ, at one end of the spectrum of A on the
            complement.
        rhs: The columns b_k; their part in the basis is dropped.
        sign: 1 when the shifts are above that spectrum, −1 when below.

    Returns:
        The solutions, one per column.
    """
    eps = jnp.finfo(shifts.dtype).eps
    # rounding error of a product with A
    noise = eps * jax.lax.stop_gradient(jnp.max(jnp.abs(shifts)))
    probe = jr.normal(jr.PRNGKey(0), (basis.shape[0],), shifts.dtype)

    def outside(vector: Array) -> Array:
        return vector - einsum(
            basis, einsum(basis, vector, "n a, n -> a"), "n a, a -> n"
        )

    def solve(shift: Array, column: Array) -> Array:
        def on_complement(vector: Array) -> Array:
            return outside(shift * vector - products(vector))

        # the size of μ_k I − A on the complement, so that CG sees one
        ends = outside(outside(probe))
        moved = jnp.max(jnp.abs(on_complement(ends)))
        size = jax.lax.stop_gradient(moved / jnp.max(jnp.abs(probe)))
        is_flat = size <= 16 * noise
        size = jnp.where(is_flat, 1, size)

        def matvec(vector: Array) -> Array:
            # P_U + P (μ I − A) P / c, definite on the whole space
            rest = outside(vector)
            image = sign * on_complement(rest) / size + (vector - rest)
            return jnp.where(is_flat, vector, image)

        column = jnp.where(is_flat, 0, column)
        return sign * _definite_solve(matvec, column, 4 * noise / size) / size

    # Projected twice on both sides, which rounding needs when nearly all of a
    # column is in the basis; the solution, so that the adjoint column is too.
    rhs = _outside(basis, _outside(basis, rhs))
    solution = jax.vmap(solve, in_axes=(0, 1), out_axes=1)(shifts, rhs)
    return _outside(basis, _outside(basis, solution))


# ---------------------------------------------------------------------------
# eigenpairs
# ---------------------------------------------------------------------------


@eqx.filter_custom_jvp
def eigh_pairs(
    operator: lx.AbstractLinearOperator,
    deflate: Float[Array, "N K0"] | None,
    keys: Any,
    run: Callable[..., tuple],
    which: str,
) -> tuple:
    """The result of ``run``, with the derivative of its eigenpairs.

    Args:
        operator: The symmetric operator A.
        deflate: Orthonormal basis D the vectors are kept orthogonal to, or
            ``None``.
        keys: PRNG keys, handed to ``run``.
        run: ``(operator, deflate, keys) -> (θ, U, *rest)``, the iteration.
            It closes over no arrays.
        which: ``"largest"`` or ``"smallest"``: the end of the spectrum the
            pairs come from.

    Returns:
        The tuple of ``run``; only θ and U have a derivative.
    """
    return run(operator, deflate, keys)


@eigh_pairs.def_jvp
def _eigh_pairs_jvp(primals: tuple, tangents: tuple) -> tuple:
    """The rules of the module docstring, for A projected off the basis D.

    With D the vectors solve P_D A P_D u = θ u with Dᵀ u = 0, so the
    derivative of the projected product takes the place of dA and u gets the
    part −D (dDᵀ u).
    """
    operator, deflate, keys, run, which = primals
    operator_dot, deflate_dot = tangents[:2]
    values, vectors, *rest = eigh_pairs(operator, deflate, keys, run, which)
    outputs = (values, vectors, *rest)
    nothing = [jax.tree.map(lambda leaf: None, leaf) for leaf in rest]
    if vectors.shape[1] == 0:
        return outputs, (jnp.zeros_like(values), jnp.zeros_like(vectors), *nothing)

    def projected(
        operator: lx.AbstractLinearOperator, deflate: Array | None, columns: Array
    ) -> Array:
        if deflate is None:
            return _products(operator, columns)
        return _outside(deflate, _products(operator, _outside(deflate, columns)))

    # dB U for B = P_D A P_D
    _, moved = eqx.filter_jvp(
        lambda operator, deflate: projected(operator, deflate, vectors),
        (operator, deflate),
        (operator_dot, deflate_dot),
    )
    # Uᵀ dB U, symmetric to the last digit, which close values need
    inner = _symmetric_part(einsum(vectors, moved, "n j, n k -> j k"))
    basis = vectors if deflate is None else jnp.concatenate([vectors, deflate], 1)
    # (θ_k I − A)⁺ P dB u_k
    outside = _solve_outside(
        operator.mv,
        basis,
        values,
        moved,
        1 if which == "largest" else -1,
    )
    vectors_dot = outside + einsum(
        vectors, _inverse_gaps(values) * inner, "n j, j k -> n k"
    )
    if deflate is not None and deflate_dot is not None:
        crossed = einsum(deflate_dot, vectors, "n d, n k -> d k")
        vectors_dot = vectors_dot - einsum(deflate, crossed, "n d, d k -> n k")
    return outputs, (jnp.diagonal(inner), vectors_dot, *nothing)


# ---------------------------------------------------------------------------
# singular triplets
# ---------------------------------------------------------------------------


@eqx.filter_custom_jvp
def svd_triplets(
    operator: lx.AbstractLinearOperator, keys: Any, run: Callable[..., tuple]
) -> tuple:
    """The result of ``run``, with the derivative of its singular triplets.

    Args:
        operator: The operator A.
        keys: PRNG keys, handed to ``run``.
        run: ``(operator, keys) -> (U, s, V, *rest)`` with the vectors as
            columns. It closes over no arrays.

    Returns:
        The tuple of ``run``; only U, s and V have a derivative.
    """
    return run(operator, keys)


@svd_triplets.def_jvp
def _svd_triplets_jvp(primals: tuple, tangents: tuple) -> tuple:
    """The derivative of the top K triplets, with dP = Uᵀ dA V.

    (u_k, ±v_k) / √2 are the eigenvectors of [0 A; Aᵀ 0] with values ±s_k, so
    on the complement of the K pairs

        s_k du_k − A dv_k = P_U dA v_k,   s_k dv_k − Aᵀ du_k = P_V dAᵀ u_k,

    which is definite and does not square A. In their span, with S and T the
    symmetric and antisymmetric part of dP,

        du_k, dv_k = ∑_j≠k (u_j, v_j) (S_jk / (s_k − s_j) ± T_jk / (s_k + s_j)).
    """
    operator, keys, run = primals
    operator_dot = tangents[0]
    left, values, right, *rest = svd_triplets(operator, keys, run)
    rows = left.shape[0]
    transposed = operator.transpose()
    # dA V and dAᵀ U
    _, moved = eqx.filter_jvp(
        lambda operator: _products(operator, right), (operator,), (operator_dot,)
    )
    _, moved_back = eqx.filter_jvp(
        lambda operator: _products(operator.transpose(), left),
        (operator,),
        (operator_dot,),
    )

    # --- the complement ---
    def augmented(vector: Array) -> Array:
        top, bottom = vector[:rows], vector[rows:]
        return jnp.concatenate([operator.mv(bottom), transposed.mv(top)])

    steps = _solve_outside(
        augmented,
        jax.scipy.linalg.block_diag(left, right),
        values,
        jnp.concatenate([moved, moved_back]),
        1,
    )
    # --- the span of the K pairs ---
    inner = einsum(left, moved, "m j, m k -> j k")
    even = _symmetric_part(inner)
    sums = einx.add("j, k -> j k", values, values)
    odd = (inner - even) * jnp.where(sums == 0, 0, 1 / jnp.where(sums == 0, 1, sums))
    turned = _inverse_gaps(values) * even
    left_dot = steps[:rows] + einsum(left, turned + odd, "m j, j k -> m k")
    right_dot = steps[rows:] + einsum(right, turned - odd, "n j, j k -> n k")
    nothing = [jax.tree.map(lambda leaf: None, leaf) for leaf in rest]
    outputs = (left, values, right, *rest)
    return outputs, (left_dot, jnp.diagonal(inner), right_dot, *nothing)
