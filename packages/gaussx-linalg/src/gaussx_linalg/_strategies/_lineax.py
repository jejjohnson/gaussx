"""Adapter from a lineax solver to a gaussx solve strategy (gh-376).

A is the operator, b the right-hand side and x = A⁻¹ b the solution, computed
by whichever ``lineax.AbstractLinearSolver`` the caller chose.
"""

from __future__ import annotations

import equinox as eqx
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._strategies._base import (
    AbstractSolveStrategy,
    _default_tolerances,
    _lineax_stats,
    _SolveStats,
)


class LineaxSolver(AbstractSolveStrategy):
    """A lineax solver as a gaussx solve strategy.

        x = A⁻¹ b,   by ``lineax.linear_solve(A, b, solver)``

    ``solver=`` means a gaussx strategy everywhere except the fallback of
    `gaussx_linalg.solve`, which historically takes a lineax solver. Both
    `gaussx_linalg.linear_solve` and ``dispatch_solve`` wrap a bare
    ``lineax.AbstractLinearSolver`` in this class, so either kind works in
    either place.

    Attributes:
        solver: The lineax solver, e.g. ``lineax.CG(rtol=1e-6, atol=1e-6)``.
            Static configuration, like every strategy's.

    Examples:
        A Cholesky solve of a PSD matrix:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> b = jnp.array([1.0, 2.0])
        >>> x = gaussx_linalg.LineaxSolver(lx.Cholesky()).solve(A, b)
        >>> bool(jnp.allclose(matrix @ x, b, atol=1e-5))
        True
    """

    solver: lx.AbstractLinearSolver = eqx.field(static=True)

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Solve A x = b with the wrapped lineax solver.

            x = A⁻¹ b

        Args:
            operator: Linear operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            Solution x, of length N.
        """
        return lx.linear_solve(operator, vector, self.solver).value

    def _solve_with_stats(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
        initial_guess: Float[Array, " n"] | None = None,
    ) -> _SolveStats:
        """`solve`, with lineax's step count and verdict, never raising.

        An unconverged iterative solve is reported rather than raised.

        Args:
            operator: Linear operator A, N × N.
            vector: Right-hand side b, of length N.
            initial_guess: First guess x₀, of length N, or ``None`` for zero.

        Returns:
            The solution and how the solve ended.
        """
        self._refuse_guess(initial_guess)
        solution = lx.linear_solve(operator, vector, self.solver, throw=False)
        # an iterative lineax solver's own tolerances, else the defaults
        rtol, atol = _default_tolerances(operator, vector)
        rtol = getattr(self.solver, "rtol", rtol)
        atol = getattr(self.solver, "atol", atol)
        return _lineax_stats(solution, solution.value, rtol, atol, None)


def as_solve_strategy(solver: object) -> AbstractSolveStrategy | None:
    """Normalise a ``solver=`` argument into a gaussx solve strategy.

    Args:
        solver: ``None``, a gaussx `AbstractSolveStrategy`, or a
            ``lineax.AbstractLinearSolver`` (wrapped in `LineaxSolver`).

    Returns:
        The strategy, or ``None``.

    Raises:
        TypeError: For anything else, naming both accepted types.

    Examples:
        >>> import lineax as lx
        >>> from gaussx_linalg._strategies._lineax import as_solve_strategy
        >>> type(as_solve_strategy(lx.CG(rtol=1e-6, atol=1e-6))).__name__
        'LineaxSolver'
        >>> as_solve_strategy(None) is None
        True
        >>> as_solve_strategy("cg")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        TypeError: solver must be a gaussx_linalg.AbstractSolveStrategy ...
    """
    if solver is None or isinstance(solver, AbstractSolveStrategy):
        return solver
    if isinstance(solver, lx.AbstractLinearSolver):
        return LineaxSolver(solver)
    raise TypeError(
        "solver must be a gaussx_linalg.AbstractSolveStrategy "
        "(e.g. gaussx_linalg.CGSolver()) "
        "or a lineax.AbstractLinearSolver (e.g. lineax.CG(...)); got "
        f"{type(solver).__name__}."
    )
