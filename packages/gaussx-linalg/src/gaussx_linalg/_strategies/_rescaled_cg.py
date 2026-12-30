"""lineax's CG on the rescaled system A y = b / s, for the solve and its gradient.

A is a square N × N symmetric positive-definite operator, b the right-hand
side, s = maxₙ |b_n| and x = s y the solution. The scaling happens inside
the lineax solver, so the derivative solves that `lineax.linear_solve` runs
with a tangent or a cotangent as right-hand side are rescaled by their own
size too (gh-1030). x₀ is an optional first guess (gh-1041).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._strategies._tolerances import max_scale


# In float32: the true residual may exceed the tolerance, or the rounding of b
# where that is larger, by this factor.
_FLOAT32_SLACK = 10


def stabilise_every(dtype) -> int | None:
    """How often lineax's CG replaces its running residual by b − A x_j.

    In float32 the rounding error of A x_j is often above the tolerance.
    Taking it for the residual then undoes the convergence, and as
    β_j = r_j+1ᵀ z_j+1 / r_jᵀ z_j jumps with it the steps can diverge, more so
    with a good preconditioner. The running residual keeps falling, and
    `RescaledCG` checks the true one at the end.

    Args:
        dtype: The floating dtype of the solve.

    Returns:
        ``None``, never, in float32 and lineax's 10 in float64.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg._strategies._rescaled_cg import stabilise_every
        >>> print(stabilise_every(jnp.float32), stabilise_every(jnp.float64))
        None 10
    """
    return 10 if jnp.finfo(dtype).bits == 64 else None


def first_guess(
    guess: Float[Array, " N"], vector: Float[Array, " N"]
) -> Float[Array, " N"]:
    """The first guess x₀ as a solver option: no gradient, and the dtype of b.

    Args:
        guess: First guess x₀, of length N.
        vector: Right-hand side b, of length N.

    Returns:
        x₀, cast and with its gradient stopped.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg._strategies._rescaled_cg import first_guess
        >>> str(first_guess(jnp.ones(2), jnp.ones(2, jnp.float32)).dtype)
        'float32'
    """
    dtype = jnp.result_type(vector, jnp.float16)
    return jax.lax.stop_gradient(jnp.asarray(guess, dtype))


def usable_guess(
    guess: Float[Array, " N"],
    residual: Float[Array, " N"],
    vector: Float[Array, " N"],
) -> Float[Array, " N"]:
    """The first guess x₀, or zero when zero is the better start.

        x₀ if ‖b − A x₀‖₂ < ‖b‖₂, else 0

    A bad guess then costs one product and no accuracy. The check also
    drops x₀ from the derivative solves in lineax's JVP, whose right-hand
    side has nothing to do with x₀.

    Args:
        guess: First guess x₀, of length N.
        residual: Its residual b − A x₀, of length N.
        vector: Right-hand side b, of length N.

    Returns:
        The starting point, of length N.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg._strategies._rescaled_cg import usable_guess
        >>> b, near, far = jnp.ones(2), 0.9 * jnp.ones(2), 5.0 * jnp.ones(2)
        >>> [round(float(v), 3) for v in usable_guess(near, b - near, b)]
        [0.9, 0.9]
        >>> [float(v) for v in usable_guess(far, b - far, b)]
        [0.0, 0.0]
    """
    is_closer = jnp.linalg.norm(residual) < jnp.linalg.norm(vector)
    return jnp.where(is_closer, guess, jnp.zeros_like(guess))


class RescaledCG(lx.AbstractLinearSolver):
    """lineax CG that solves A y = b / s and returns x = s y.

        s = maxₙ |b_n|   (1 for a zero or non-finite b)

    The absolute tolerance of ``cg`` then applies to b / s, so the solve
    stops at the same relative residual whatever the size of b, and so do
    the solves of its gradient. The option ``"y0"`` is the first guess x₀,
    in the units of x; the transposed solve starts from zero.

    Attributes:
        cg: The lineax CG with its tolerances.
        rescale: Whether to rescale; ``False`` keeps s = 1.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from gaussx_linalg._strategies._rescaled_cg import RescaledCG
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> solver = RescaledCG(lx.CG(rtol=1e-3, atol=1e-3, max_steps=10), True)
        >>> x = lx.linear_solve(A, 1e-8 * jnp.array([1.0, 2.0]), solver).value
        >>> bool(jnp.allclose(1e8 * matrix @ x, jnp.array([1.0, 2.0]), atol=1e-2))
        True
    """

    cg: lx.CG
    rescale: bool

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        """The state of ``cg``: A (or −A when negative definite), linearised.

        Args:
            operator: Definite operator A, N × N.
            options: lineax options.

        Returns:
            lineax's CG state.
        """
        return self.cg.init(operator, options)

    def compute(
        self,
        state,
        vector: Float[Array, " N"],
        options: dict[str, Any],
    ) -> tuple[Float[Array, " N"], lx.RESULTS, dict[str, Any]]:
        """Run CG on b / s and undo the scaling.

            x = s · CG(A, b / s, x₀ / s)

        Args:
            state: lineax's CG state.
            vector: Right-hand side b, of length N.
            options: lineax options, with x₀ under ``"y0"``.

        Returns:
            Tuple ``(solution, result, stats)`` as lineax's CG returns it.
        """
        scale = max_scale(vector) if self.rescale else jnp.ones((), vector.dtype)
        # b / s
        rhs = vector / scale
        guess = options.get("y0")
        if guess is not None:
            # lineax stores (|A|, whether A is negative definite) and
            # returns −|A|⁻¹ b for the latter, so x₀ changes sign with it.
            operator, is_negative = state
            # x₀ / s
            guess = (-guess if is_negative.value else guess) / scale
            guess = usable_guess(guess, rhs - operator.mv(guess), rhs)
            options = {**options, "y0": guess}
        solution, result, stats = self.cg.compute(state, rhs, options)
        has_tolerance = self.cg.atol > 0 or self.cg.rtol > 0
        if self.cg.stabilise_every is None and has_tolerance:
            operator, is_negative = state
            image = operator.mv(solution)
            # b / s − A y
            residual = rhs + image if is_negative.value else rhs - image
            size = jnp.max(jnp.abs(rhs))
            # float32 cannot reach a tolerance below its own rounding
            rounding = jnp.finfo(rhs.dtype).eps * size
            bound = jnp.maximum(self.cg.atol + self.cg.rtol * size, rounding)
            result = lx.RESULTS.where(
                jnp.max(jnp.abs(residual)) <= _FLOAT32_SLACK * bound,
                result,
                lx.RESULTS.max_steps_reached,
            )
        # x = s y
        return scale * solution, result, stats

    def transpose(self, state, options: dict[str, Any]):
        """The state and options for Aᵀ; lineax's CG drops ``"y0"``.

        Args:
            state: lineax's CG state.
            options: lineax options.

        Returns:
            Tuple ``(state, options)`` for Aᵀ.
        """
        return self.cg.transpose(state, options)

    def conj(self, state, options: dict[str, Any]):
        """The state and options for the complex conjugate of A.

        Args:
            state: lineax's CG state.
            options: lineax options.

        Returns:
            Tuple ``(state, options)`` for the conjugate of A.
        """
        return self.cg.conj(state, options)

    def assume_full_rank(self) -> bool:
        """CG is used on nonsingular A.

        Returns:
            ``True``.
        """
        return True
