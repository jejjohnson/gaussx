"""Conjugate-gradient solver strategy: a CG solve and an SLQ log-determinant.

A is a square N × N symmetric positive-definite operator, b the right-hand
side and x the solution of A x = b. From x₀ = 0, CG builds iterates x_j,
residuals r_j = b − A x_j and search directions d_j, j = 0, 1, …, with step
sizes α_j and direction updates β_j; a preconditioner applies M⁻¹ ≈ A⁻¹ to
the residual, z_j = M⁻¹ r_j. The log-determinant is the stochastic Lanczos
quadrature (SLQ) estimate of `gaussx_linalg.SLQLogdet` over probes z^(i),
i = 1, …, N_probe.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import equinox as eqx
import jax
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._operators._definite import with_definite_tag
from gaussx_linalg._preconditioners import AbstractPreconditioner
from gaussx_linalg._strategies._base import (
    AbstractSolverStrategy,
    _lineax_stats,
    _SolveStats,
    raise_two_preconditioners,
    stop_gradient,
)
from gaussx_linalg._strategies._rescaled_cg import (
    RescaledCG,
    first_guess,
    stabilise_every,
)
from gaussx_linalg._strategies._slq_logdet import SLQLogdet
from gaussx_linalg._strategies._tolerances import (
    operator_dtype,
    resolve_tolerance,
    rhs_scaling,
)


def preconditioner_options(
    preconditioner: AbstractPreconditioner | None,
    operator: lx.AbstractLinearOperator,
) -> dict[str, Any]:
    """lineax CG ``options`` holding M⁻¹, with its gradient stopped.

    Args:
        preconditioner: The preconditioner, or ``None``.
        operator: The system A, for a preconditioner built at solve time.

    Returns:
        ``{"preconditioner": M⁻¹}``, or ``{}`` without one.
    """
    options: dict[str, Any] = {}
    if preconditioner is not None:
        # The CG solution does not depend on M⁻¹, only the iteration count
        # does, so stopping its gradient is exact (as `_inv_quad_logdet`
        # does). It is stopped before the build, so that the build itself is
        # not differentiated (gh-1007).
        precond_op = stop_gradient(preconditioner).as_operator(stop_gradient(operator))
        if precond_op is not None:
            # Again on the result: lineax raises if a tangent reaches
            # `options`, and a preconditioner may close over a traced value
            # that is not one of its leaves.
            options["preconditioner"] = stop_gradient(precond_op)
    return options


class CGSolver(AbstractSolverStrategy):
    """Conjugate-gradient solve with a stochastic log-determinant.

        α_j = r_jᵀ z_j / d_jᵀ A d_j,   x_j+1 = x_j + α_j d_j,
        r_j+1 = r_j − α_j A d_j,       β_j = r_j+1ᵀ z_j+1 / r_jᵀ z_j,
        d_j+1 = z_j+1 + β_j d_j,       z_j = M⁻¹ r_j

    stopping once every entry satisfies |r_j,n| ≤ tol_abs + tol_rel |b_n|.
    lineax CG runs the solve and matfree's stochastic Lanczos quadrature
    (SLQ) the log-determinant, for large PSD operators where a dense
    factorisation is too expensive.

    The relative tolerance tol_rel defaults to ``None``, which resolves from
    the operator's dtype at solve time: 1e-5 in float64 and 1e-3 in float32,
    where a relative residual of 1e-5 is out of reach once the condition
    number passes about 1e3 (gh-327). Set the tolerances explicitly to
    override.

    Attributes:
        rtol: Relative tolerance tol_rel. ``None``: 1e-5 in float64, 1e-3 in
            float32.
        atol: Absolute tolerance tol_abs. ``None``: relative to the right-hand side,
            1e-5 maxₙ |b_n| in float64 and √eps maxₙ |b_n| in float32 (the
            solve runs on b / maxₙ |b_n|; gh-639, gh-1030).
        max_steps: Maximum number of CG steps j.
        num_probes: Number of SLQ probe vectors N_probe.
        lanczos_order: Order of the Lanczos decomposition for SLQ.
        seed: Seed of the SLQ probes when `logdet` gets no ``key``. With no
            key every call reuses the same probes (common random numbers);
            see `gaussx_linalg.KeyedSolver`.
        preconditioner: Optional preconditioner. When set, its approximate
            inverse M⁻¹ ≈ A⁻¹ is passed to lineax CG to accelerate
            convergence.
        throw: Raise when CG does not converge within ``max_steps`` (the
            default). With ``False`` the last iterate is returned unchecked;
            an unconverged CG iterate can be far worse than zero, so only
            use it where the caller checks the result.

    Examples:
        A PSD system solved to the default tolerance:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> b = jnp.array([1.0, 2.0])
        >>> x = gaussx_linalg.CGSolver().solve(A, b)
        >>> bool(jnp.allclose(matrix @ x, b, atol=1e-3))
        True

        A Jacobi preconditioner gives the same solution:

        >>> solver = gaussx_linalg.CGSolver(
        ...     preconditioner=gaussx_linalg.JacobiPreconditioner()
        ... )
        >>> bool(jnp.allclose(solver.solve(A, b), x, atol=1e-3))
        True

        Running out of steps raises rather than returning a poor iterate:

        >>> tight = gaussx_linalg.CGSolver(max_steps=1, rtol=1e-12, atol=1e-12)
        >>> tight.solve(A, b)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        equinox.EquinoxRuntimeError: The maximum number of solver steps was reached.
    """

    rtol: float | None = eqx.field(static=True, default=None)
    atol: float | None = eqx.field(static=True, default=None)
    max_steps: int = eqx.field(static=True, default=1000)
    num_probes: int = eqx.field(static=True, default=20)
    lanczos_order: int = eqx.field(static=True, default=30)
    seed: int = eqx.field(static=True, default=0)
    preconditioner: AbstractPreconditioner | None = None
    throw: bool = eqx.field(static=True, default=True)

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Solve A x = b with (preconditioned) conjugate gradients.

            x = A⁻¹ b

        Algorithm:
            1. Resolve tol_rel and tol_abs for the dtype; with the default
               ``atol``, rescale to A y = b / s with s = maxₙ |b_n|.
            2. Build M⁻¹ from ``preconditioner``, with its gradient stopped.
            3. Run lineax CG to |r_j,n| ≤ tol_abs + tol_rel |b_n|, raising
               at ``max_steps`` when ``throw`` is set.
            4. Undo the rescaling, x = s y.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            Solution x, of length N.

        Raises:
            equinox.EquinoxRuntimeError: If CG has not converged after
                ``max_steps`` steps and ``throw`` is set.
        """
        return self._solve_with_stats(operator, vector).value

    def _solve_with_stats(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
        initial_guess: Float[Array, " n"] | None = None,
    ) -> _SolveStats:
        """`solve`, with lineax's step count and verdict.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            vector: Right-hand side b, of length N.
            initial_guess: First guess x₀, of length N, or ``None`` for zero.

        Returns:
            The solution and how CG ended.
        """
        operator = with_definite_tag(operator)
        dtype = operator_dtype(operator, vector)
        # tol_abs and s = maxₙ |b_n| (s is None: no rescaling)
        atol, scale = rhs_scaling(self.atol, dtype, 1e-5, vector)
        rtol = resolve_tolerance(self.rtol, dtype, 1e-5)
        cg = lx.CG(
            rtol=rtol,
            atol=atol,
            max_steps=self.max_steps,
            stabilise_every=stabilise_every(dtype),
        )
        options = preconditioner_options(self.preconditioner, operator)
        if initial_guess is not None:
            # x does not depend on x₀, only the iteration count does
            options["y0"] = first_guess(initial_guess, vector)
        # x = s A⁻¹ (b / s)
        solution = lx.linear_solve(
            operator,
            vector,
            RescaledCG(cg, rescale=scale is not None),
            options=options,
            throw=self.throw,
        )
        return _lineax_stats(solution, solution.value, rtol, atol, scale)

    def with_preconditioner(self, preconditioner: AbstractPreconditioner) -> CGSolver:
        """A copy whose solve uses ``preconditioner``.

        Args:
            preconditioner: The preconditioner to attach.

        Returns:
            The `CGSolver` with ``preconditioner`` set.

        Raises:
            ValueError: If it already carries a preconditioner.
        """
        if self.preconditioner is not None:
            raise_two_preconditioners(self, self.preconditioner, preconditioner)
        return dataclasses.replace(self, preconditioner=preconditioner)

    def logdet(
        self,
        operator: lx.AbstractLinearOperator,
        *,
        key: jax.Array | None = None,
    ) -> Float[Array, ""]:
        """Estimate log det A by stochastic Lanczos quadrature.

            log det A ≈ (1 / N_probe) ∑_i ‖z^(i)‖² e₁ᵀ log(T^(i)) e₁

        with T^(i) the Lanczos tridiagonal of A started at z^(i).

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            key: PRNG key for the probes z^(i). ``None`` uses
                ``jax.random.PRNGKey(seed)``: the same probes on every call.

        Returns:
            Scalar estimate of log det A.
        """
        return SLQLogdet(
            num_probes=self.num_probes,
            lanczos_order=self.lanczos_order,
            seed=self.seed,
        ).logdet(operator, key=key)
