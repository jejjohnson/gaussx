"""Partial inverse: a stopped solve whose error bar counts what was left undone.

Σ_y is the N × N symmetric positive-definite training covariance (K_XX +
σ_ε² I for a GP), y the training targets and k_X* the cross-covariance
column between the training inputs and a test input x_*. A solve that has
seen y and Σ_y only through J directions s_1, …, s_J, stacked in the N × J
matrix S and scaled so that Sᵀ Σ_y S = I, knows the part

    C_J = S Sᵀ = S (Sᵀ Σ_y S)⁻¹ Sᵀ ⪯ Σ_y⁻¹

of the inverse. Putting C_J in place of Σ_y⁻¹ in both the predictive mean
and the predictive variance gives the computation-aware posterior of Wenger
et al. (2022).
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from gaussx_infer._einx import einsum, reduce
from gaussx_linalg._preconditioners._partial_cholesky import _mv_column
from gaussx_linalg._primitives._diag import matrix_free_diag


class PartialInverse(eqx.Module):
    """The part C_J = S Sᵀ of Σ_y⁻¹ that a stopped solve has seen.

        C_J = S Sᵀ,   Sᵀ Σ_y S = I,   C_J ⪯ Σ_y⁻¹

    `predict_mean` and `predict_variance` take it in place of a
    `PredictionCache`. The variance they return is the exact predictive
    variance plus the share that stopping early adds,

        k_** − k_X*ᵀ C_J k_X*
            = (k_** − k_X*ᵀ Σ_y⁻¹ k_X*) + k_X*ᵀ (Σ_y⁻¹ − C_J) k_X*,

    so it is never smaller than the exact one, and it can only shrink as
    directions are added.

    A direction that the others already span is stored as a column of zeros,
    which changes nothing.

    Attributes:
        alpha: The weights C_J y, the current guess of Σ_y⁻¹ y.
        directions: The directions S, one per column, with Sᵀ Σ_y S = I.
        products: The products Σ_y S, one per column.
        residual: What the weights leave unexplained, r = y − Σ_y C_J y.
        operator: The training covariance Σ_y.
    """

    alpha: Float[Array, " N"]
    directions: Float[Array, "N J"]
    products: Float[Array, "N J"]
    residual: Float[Array, " N"]
    operator: lx.AbstractLinearOperator


def partial_inverse(
    operator: lx.AbstractLinearOperator,
    y: Float[Array, " N"],
    *,
    readings: int = 0,
    steps: int = 0,
    diagonal: Float[Array, " N"] | None = None,
    column: Callable[[Int[Array, ""]], Float[Array, " N"]] | None = None,
) -> PartialInverse:
    """Look at Σ_y through a few directions and keep what they say of Σ_y⁻¹.

        C_J = S (Sᵀ Σ_y S)⁻¹ Sᵀ,   J = ``readings`` + ``steps``

    Two kinds of directions, taken in this order:

    - ``readings`` directions that each read one training target: e_n for
      the n whose remaining variance [Σ_y − Σ_y C Σ_y]_nn is largest. These
      are the pivots of a pivoted Cholesky factorisation, spread over the
      training inputs, and bring the variance down. With ``steps=0`` the
      result is the exact GP on those training targets alone.
    - ``steps`` directions that each start from the residual y − Σ_y C y.
      With ``readings=0`` these are conjugate-gradient steps and
      ``alpha`` is the CG iterate. They bring the mean to its final value,
      and do much less for the variance, which is then that of
      `love_cache` started from y.

    Cost: one column of Σ_y per reading, one product with Σ_y per step, and
    O(N J²) for keeping the directions conjugate. It stores 2 N J numbers,
    which bounds J for a large N.

    Algorithm:
        1. Start from C = 0, with residual r = y.
        2. Add the readings and then the steps with
           `extend_partial_inverse`.

    Args:
        operator: Training covariance Σ_y, symmetric positive definite.
        y: Training targets y.
        readings: Number of training targets read one at a time.
        steps: Number of steps on the residual.
        diagonal: diag(Σ_y), used to choose the readings. ``None`` reads it
            from ``operator``, which takes N products if the operator is
            matrix-free.
        column: ``n -> Σ_y[:, n]``, used for the readings instead of
            ``operator.mv(e_n)``. For a matrix-free kernel operator a
            column is N kernel evaluations, not N². With ``diagonal`` and
            ``column`` both given, the readings never apply ``operator``.

    Returns:
        A `PartialInverse` for `predict_mean`, `predict_variance` and
        `extend_partial_inverse`.

    Raises:
        ValueError: If ``readings`` or ``steps`` is negative, or both are
            zero.

    Examples:
        Two of three targets read, then one step on the residual, which
        completes the inverse:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        >>> covariance = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> y = jnp.array([1.0, 2.0, 3.0])
        >>> K_cross = jnp.array([[1.0, 0.5, 0.5]])
        >>> prior = jnp.array([4.0])
        >>> read = gaussx_infer.partial_inverse(covariance, y, readings=2)
        >>> stopped = gaussx_infer.predict_variance(read, K_cross, prior)
        >>> full = gaussx_infer.extend_partial_inverse(read, steps=1)
        >>> finished = gaussx_infer.predict_variance(full, K_cross, prior)
        >>> round(float(stopped[0]), 3), round(float(finished[0]), 3)
        (3.727, 3.625)
        >>> bool(jnp.allclose(full.alpha, jnp.linalg.solve(matrix, y), atol=1e-4))
        True

    References:
        Wenger, Pleiss, Pförtner, Hennig and Cunningham (2022), Posterior
        and computational uncertainty in Gaussian processes, NeurIPS,
        Algorithm 1.
    """
    dtype = operator.in_structure().dtype
    size = operator.in_size()
    y = jnp.asarray(y, dtype=dtype)
    empty = PartialInverse(
        alpha=jnp.zeros_like(y),
        directions=jnp.zeros((size, 0), dtype=dtype),
        products=jnp.zeros((size, 0), dtype=dtype),
        residual=y,
        operator=operator,
    )
    return extend_partial_inverse(
        empty, readings=readings, steps=steps, diagonal=diagonal, column=column
    )


def extend_partial_inverse(
    inverse: PartialInverse,
    *,
    readings: int = 0,
    steps: int = 0,
    diagonal: Float[Array, " N"] | None = None,
    column: Callable[[Int[Array, ""]], Float[Array, " N"]] | None = None,
) -> PartialInverse:
    """Go on with a stopped solve, keeping everything it has done.

        C_J+M = C_J + ∑_j=J+1^J+M s_j s_jᵀ

    The earlier directions stay as they are, so stopping, looking at the
    error bar and going on costs the same as never having stopped, and
    gives the same answer.

    Algorithm:
        1. For each reading take s = e_n, for the n whose remaining
           variance [Σ_y − Σ_y C Σ_y]_nn is largest; for each step take
           s = r.
        2. Remove what the stored directions know, s ← s − S (Σ_y S)ᵀ s,
           twice against round-off, and scale it so that sᵀ Σ_y s = 1.
        3. After each, C ← C + s sᵀ and r ← r − Σ_y s (sᵀ r).

    Args:
        inverse: The `PartialInverse` to extend.
        readings: Number of further training targets to read, before the
            steps.
        steps: Number of further steps on the residual.
        diagonal: diag(Σ_y), as in `partial_inverse`.
        column: ``n -> Σ_y[:, n]``, as in `partial_inverse`.

    Returns:
        A new `PartialInverse` with ``readings`` + ``steps`` more
        directions.

    Raises:
        ValueError: If ``readings`` or ``steps`` is negative, or both are
            zero.

    Examples:
        Two steps and one more are the same as three steps:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        >>> covariance = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> y = jnp.array([1.0, 2.0, 3.0])
        >>> two = gaussx_infer.partial_inverse(covariance, y, steps=2)
        >>> three = gaussx_infer.extend_partial_inverse(two, steps=1)
        >>> at_once = gaussx_infer.partial_inverse(covariance, y, steps=3)
        >>> two.directions.shape, three.directions.shape
        ((3, 2), (3, 3))
        >>> bool(jnp.allclose(three.alpha, at_once.alpha, atol=1e-5))
        True
    """
    if readings < 0 or steps < 0 or readings + steps == 0:
        msg = (
            "Give a positive number of directions: readings and steps must be "
            f"non-negative and not both zero, got {readings=} and {steps=}."
        )
        raise ValueError(msg)
    return _add_directions(inverse, readings, steps, diagonal, column)


def _add_directions(
    inverse: PartialInverse,
    readings: int,
    steps: int,
    diagonal: Float[Array, " N"] | None,
    column: Callable[[Int[Array, ""]], Float[Array, " N"]] | None,
) -> PartialInverse:
    """Run the loop of `extend_partial_inverse`, one scan per kind."""
    operator = inverse.operator
    size, count = inverse.directions.shape
    dtype = inverse.directions.dtype
    room = jnp.zeros((size, readings + steps), dtype=dtype)
    state = _State(
        alpha=inverse.alpha,
        residual=inverse.residual,
        directions=jnp.hstack([inverse.directions, room]),
        products=jnp.hstack([inverse.products, room]),
    )

    if readings > 0:
        if diagonal is None:
            diagonal = matrix_free_diag(operator, estimate=False)
        diagonal = jnp.asarray(diagonal, dtype=dtype)
        read = _column_reader(operator, size, dtype) if column is None else column
        # N ε max_n [Σ_y]_nn: a target below it is read already, up to round-off
        floor = size * jnp.finfo(dtype).eps * jnp.max(diagonal)
        # diag(Σ_y − Σ_y C Σ_y)
        left = diagonal - reduce(state.products**2, "sample kept -> sample", "sum")

        def read_one(carry, index):
            state, left = carry
            target = jnp.argmax(left)
            unit = jnp.zeros(size, dtype=dtype).at[target].set(1.0)
            # Σ_y e_n
            product = read(target).astype(dtype)
            # s ← e_n − C Σ_y e_n and its product, twice against round-off
            direction, product = _deflate(state, unit, product)
            direction, product = _deflate(state, direction, product)
            state, product = _keep(
                state, index, direction, product, left[target] > floor
            )
            # a target is read at most once
            left = (left - product**2).at[target].set(0.0)
            return (state, left), None

        indices = jnp.arange(count, count + readings)
        (state, _), _ = jax.lax.scan(read_one, (state, left), indices)

    def step_one(state, index):
        # s = r / ‖r‖
        direction = _normalize(state.residual, jnp.dot(state.residual, state.residual))
        # s ← s − C Σ_y s, twice against round-off
        direction, _ = _deflate(state, direction, direction)
        direction, _ = _deflate(state, direction, direction)
        product = operator.mv(direction).astype(dtype)
        state, _ = _keep(state, index, direction, product, True)
        return state, None

    if steps > 0:
        indices = jnp.arange(count + readings, count + readings + steps)
        state, _ = jax.lax.scan(step_one, state, indices)
    return PartialInverse(
        alpha=state.alpha,
        directions=state.directions,
        products=state.products,
        residual=state.residual,
        operator=operator,
    )


class _State(eqx.Module):
    """What the loop carries: a `PartialInverse` without its operator.

    Attributes:
        alpha: The weights C y.
        residual: r = y − Σ_y C y.
        directions: S, with zero columns still to fill.
        products: Σ_y S, with zero columns still to fill.
    """

    alpha: Float[Array, " N"]
    residual: Float[Array, " N"]
    directions: Float[Array, "N J"]
    products: Float[Array, "N J"]


def _deflate(
    state: _State, direction: Float[Array, " N"], product: Float[Array, " N"]
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """s − S (Σ_y S)ᵀ s, and the same combination of the products."""
    # (Σ_y S)ᵀ s
    overlap = einsum(state.products, direction, "sample kept, sample -> kept")
    return direction - state.directions @ overlap, product - state.products @ overlap


def _keep(
    state: _State,
    index: Int[Array, ""],
    direction: Float[Array, " N"],
    product: Float[Array, " N"],
    wanted: Bool[Array, ""] | bool,
) -> tuple[_State, Float[Array, " N"]]:
    """Scale s to sᵀ Σ_y s = 1 and store it, or store zeros if it is not new.

    A direction that the stored ones already span is round-off after the
    deflation, and no scaling makes round-off conjugate to all of them. So a
    direction is new if its largest |s_jᵀ Σ_y s| stays below √ε.
    """
    # sᵀ Σ_y s
    curvature = jnp.dot(direction, product)
    direction = _normalize(direction, curvature)
    product = _normalize(product, curvature)
    # (Σ_y S)ᵀ s
    overlap = einsum(state.products, direction, "sample kept, sample -> kept")
    tolerance = jnp.sqrt(jnp.finfo(direction.dtype).eps)
    is_new = wanted & (jnp.max(jnp.abs(overlap)) <= tolerance)
    direction = jnp.where(is_new, direction, 0.0)
    product = jnp.where(is_new, product, 0.0)
    # sᵀ r = sᵀ y, since s is conjugate to the stored directions
    coefficient = jnp.dot(direction, state.residual)
    state = _State(
        alpha=state.alpha + coefficient * direction,
        residual=state.residual - coefficient * product,
        directions=state.directions.at[:, index].set(direction),
        products=state.products.at[:, index].set(product),
    )
    return state, product


def _column_reader(
    operator: lx.AbstractLinearOperator, size: int, dtype: DTypeLike
) -> Callable[[Int[Array, ""]], Float[Array, " N"]]:
    """n ↦ Σ_y[:, n], read off a stored matrix and one product otherwise."""
    if isinstance(operator, lx.MatrixLinearOperator):
        matrix = operator.as_matrix()
        return lambda index: matrix[:, index]
    return _mv_column(operator, size, dtype)


def _normalize(
    vector: Float[Array, " N"], square: Float[Array, ""]
) -> Float[Array, " N"]:
    """v / √c, or zero where c is not positive (with a finite gradient)."""
    positive = square > 0
    safe_square = jnp.where(positive, square, 1.0)
    return jnp.where(positive, vector / jnp.sqrt(safe_square), 0.0)
