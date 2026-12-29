"""Adapter from a lineax solver to a gaussx solve strategy (gh-376).

A is the operator, b the right-hand side and x = A⁻¹ b the solution, computed
by whichever ``lineax.AbstractLinearSolver`` the caller chose.
"""

from __future__ import annotations

import equinox as eqx
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._preconditioners import AbstractPreconditioner
from gaussx_linalg._strategies._base import (
    AbstractSolveStrategy,
    _default_tolerances,
    _lineax_stats,
    _SolveStats,
    raise_two_preconditioners,
)
from gaussx_linalg._strategies._cg import preconditioner_options


# the lineax solvers that read ``options["preconditioner"]``
_READ_A_PRECONDITIONER = (lx.CG, lx.GMRES, lx.BiCGStab)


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
        preconditioner: M⁻¹ ≈ A⁻¹ for the solvers that read one: ``lineax.CG``,
            ``lineax.GMRES`` and ``lineax.BiCGStab``. For the last two neither
            A nor M has to be symmetric, and the adjoint solve of a gradient
            uses M⁻ᵀ, so pass a non-symmetric M⁻¹ as a lineax operator: a
            callable is taken for a symmetric one. GMRES solves
            M⁻¹ A x = M⁻¹ b, so its tolerances bound the preconditioned
            residual; `gaussx_linalg.linear_solve_with_info` reports the one
            of A x = b.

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

        An implicit time step of advection and diffusion is not symmetric.
        The diffusion part, which is, preconditions GMRES:

        >>> diffusion = 2 * jnp.eye(9) - jnp.eye(9, k=1) - jnp.eye(9, k=-1)
        >>> advection = jnp.eye(9) - jnp.eye(9, k=-1)
        >>> step = lx.MatrixLinearOperator(jnp.eye(9) + 5 * diffusion + 0.2 * advection)
        >>> inverse = jnp.linalg.inv(jnp.eye(9) + 5 * diffusion)
        >>> solver = gaussx_linalg.LineaxSolver(
        ...     lx.GMRES(rtol=1e-5, atol=1e-5),
        ...     gaussx_linalg.OperatorPreconditioner(lambda v: inverse @ v),
        ... )
        >>> x = solver.solve(step, jnp.ones(9))
        >>> bool(jnp.allclose(step.mv(x), jnp.ones(9), atol=1e-3))
        True
    """

    solver: lx.AbstractLinearSolver = eqx.field(static=True)
    preconditioner: AbstractPreconditioner | None = None

    def __check_init__(self) -> None:
        if self.preconditioner is not None:
            self._check_reads_one(self.preconditioner)

    def _check_reads_one(self, preconditioner: AbstractPreconditioner) -> None:
        """Raise when the wrapped solver has no use for a preconditioner.

        Args:
            preconditioner: The one offered.

        Raises:
            ValueError: If it does not read one.
        """
        if not isinstance(self.solver, _READ_A_PRECONDITIONER):
            raise ValueError(
                f"LineaxSolver({type(self.solver).__name__}) takes no "
                f"preconditioner, so {type(preconditioner).__name__} cannot be "
                "attached; lineax.CG, lineax.GMRES and lineax.BiCGStab take one."
            )

    def with_preconditioner(
        self, preconditioner: AbstractPreconditioner
    ) -> LineaxSolver:
        """A copy whose solve uses ``preconditioner``.

        Args:
            preconditioner: The preconditioner to attach.

        Returns:
            The `LineaxSolver` with ``preconditioner`` set.

        Raises:
            ValueError: If it already carries one, or the lineax solver takes
                none.
        """
        if self.preconditioner is not None:
            raise_two_preconditioners(self, self.preconditioner, preconditioner)
        return LineaxSolver(self.solver, preconditioner)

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
        options = preconditioner_options(self.preconditioner, operator)
        return lx.linear_solve(operator, vector, self.solver, options=options).value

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
        options = preconditioner_options(self.preconditioner, operator)
        solution = lx.linear_solve(
            operator, vector, self.solver, options=options, throw=False
        )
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
