"""BBMM solver strategy: a CG solve and an SLQ logdet (Gardner et al. 2018).

A is a square N × N symmetric positive-definite operator, b the right-hand
side and x the solution of A x = b, computed by conjugate gradients (CG)
with residuals r_j = b − A x_j. The log-determinant is the stochastic
Lanczos quadrature (SLQ) estimate over probes z^(i), i = 1, …, N_probe, with
T^(i) the Lanczos tridiagonal of A started at z^(i). The shared modified
batched CG (mBCG) pass lives in `gaussx_linalg.inv_quad_logdet`.
"""

from __future__ import annotations

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._operators._definite import with_definite_tag
from gaussx_linalg._preconditioners import AbstractPreconditioner
from gaussx_linalg._strategies._base import (
    AbstractSolverStrategy,
    _lineax_stats,
    _SolveStats,
    raise_two_preconditioners,
)
from gaussx_linalg._strategies._cg import preconditioner_options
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


class BBMMSolver(AbstractSolverStrategy):
    """CG solve and SLQ logdet with BBMM's defaults (Gardner et al. 2018).

        x = A⁻¹ b   by CG,
        log det A ≈ (1 / N_probe) ∑_i ‖z^(i)‖² e₁ᵀ log(T^(i)) e₁

    Solve: an ordinary lineax CG solve of each right-hand side.
    Logdet: stochastic Lanczos quadrature (SLQ) via matfree, with
    ``lanczos_order`` Lanczos steps on each of ``num_probes`` probes.

    The two are independent: `solve_and_logdet` is a convenience wrapper
    that calls `solve` and then `logdet`, sharing no matvecs (gh-396). The
    modified batched CG (mBCG) pass that *does* share them, running the
    right-hand sides and the probes through one block CG, is
    ``gaussx_linalg.inv_quad_logdet(operator, rhs, strategy=BBMMSolver(...))``. It
    is not automatically cheaper: it runs the probe columns to convergence
    rather than stopping at ``lanczos_order`` Lanczos steps, so it can apply
    the operator to more columns than a separate solve and SLQ do.

    Only the integer ``seed`` is stored. With no ``key``, `logdet` draws
    its probes from ``PRNGKey(seed)`` at every call, so it is a
    deterministic function of the operator: the same probes every time
    (common random numbers). Pass ``key`` or use `gaussx_linalg.KeyedSolver` to
    vary them.

    The options use the names shared by every iterative strategy (gh-405).

    **Preconditioner.** With a ``preconditioner``, `solve` passes its
    M⁻¹ = P⁻¹ to lineax CG (as `gaussx_linalg.CGSolver` does), and the shared pass
    of `gaussx_linalg.inv_quad_logdet` (and `logdet`, which runs that pass with no
    right-hand side) uses P itself, from the preconditioner's
    ``approximation``, ``logdet`` and ``sample`` (Artemev et al., 2021):

        log det A = log det P + tr log(P^(−½) A P^(−½)),

    with probes z^(i) ~ 𝒩(0, P) drawn by ``preconditioner.sample``, so only
    the near-identity remainder is estimated and its variance falls as
    P → A. The preconditioner must know P (``supports_slq()``), or the
    log-determinant raises. **The gradient does not get this reduction**:
    the backward pass estimates A⁻¹ ≈ (1 / N_probe) ∑_i (A⁻¹ z^(i))
    (P⁻¹ z^(i))ᵀ, which is unbiased but keeps its variance as P → A;
    gaussx#826 adds the control variate that fixes it.

    Attributes:
        rtol: Relative tolerance tol_rel. ``None``: 1e-4 in float64, 1e-3
            in float32 (gh-327).
        atol: Absolute tolerance tol_abs. ``None``: relative to the right-hand side,
            1e-4 maxₙ |b_n| in float64 and √eps maxₙ |b_n| in float32 (the
            solve runs on b / maxₙ |b_n|; gh-639, gh-1030).
        max_steps: Maximum number of CG steps j.
        lanczos_order: Number of Lanczos steps, the order of T^(i).
        num_probes: Number of probe vectors N_probe.
        seed: Seed of the probes z^(i) when `logdet` gets no ``key``.
        throw: Raise when CG does not converge within ``max_steps``. With
            ``False`` the last iterate is returned unchecked (see
            `gaussx_linalg.CGSolver`).
        preconditioner: Optional preconditioner, used by the solve and by
            the shared pass (see **Preconditioner**). Its gradient is
            stopped.
        probe_rtol: Relative residual at which the probes z^(i) stop in the
            shared pass of `gaussx_linalg.inv_quad_logdet`. ``None`` runs them
            to numerical breakdown; 1e-3 saves about two thirds of the
            products on a kernel matrix.

    Raises:
        ValueError: If ``probe_rtol`` is not in [0, 1).

    Examples:
        A solve, and an SLQ estimate that is exact on a diagonal:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> b = jnp.array([1.0, 2.0])
        >>> solver = gaussx_linalg.BBMMSolver(lanczos_order=2, num_probes=4)
        >>> bool(jnp.allclose(matrix @ solver.solve(A, b), b, atol=1e-3))
        True
        >>> diagonal = lx.MatrixLinearOperator(
        ...     jnp.diag(jnp.array([1.0, 2.0])), lx.positive_semidefinite_tag
        ... )
        >>> round(float(solver.logdet(diagonal)), 3)
        0.693

        With a preconditioner, for the solve and the shared pass:

        >>> import jax.random as jr
        >>> pre = gaussx_linalg.JacobiPreconditioner()
        >>> preconditioned = gaussx_linalg.BBMMSolver(num_probes=4, preconditioner=pre)
        >>> bool(jnp.allclose(matrix @ preconditioned.solve(A, b), b, atol=1e-3))
        True
        >>> estimate = preconditioned.logdet(A, key=jr.key(0))
        >>> bool(jnp.abs(estimate - jnp.log(11.0)) < 0.5)
        True

    References:
        Gardner, J. R., Pleiss, G., Weinberger, K. Q., Bindel, D., &
        Wilson, A. G. (2018). GPyTorch: Blackbox matrix-matrix Gaussian
        process inference with GPU acceleration. *Proc. NeurIPS*.
    """

    rtol: float | None = eqx.field(static=True, default=None)
    atol: float | None = eqx.field(static=True, default=None)
    max_steps: int = eqx.field(static=True, default=1000)
    lanczos_order: int = eqx.field(static=True, default=100)
    num_probes: int = eqx.field(static=True, default=10)
    seed: int = eqx.field(static=True, default=0)
    throw: bool = eqx.field(static=True, default=True)
    preconditioner: AbstractPreconditioner | None = None
    probe_rtol: float | None = eqx.field(static=True, default=None)

    def __init__(
        self,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int = 1000,
        lanczos_order: int = 100,
        num_probes: int = 10,
        seed: int = 0,
        throw: bool = True,
        preconditioner: AbstractPreconditioner | None = None,
        probe_rtol: float | None = None,
    ) -> None:
        if probe_rtol is not None and not 0.0 <= probe_rtol < 1.0:
            raise ValueError(
                f"BBMMSolver needs 0 <= probe_rtol < 1, got {probe_rtol}: the "
                "probes start at a relative residual of 1."
            )
        self.rtol = rtol
        self.atol = atol
        self.max_steps = max_steps
        self.lanczos_order = lanczos_order
        self.num_probes = num_probes
        self.seed = seed
        self.throw = throw
        self.preconditioner = preconditioner
        self.probe_rtol = probe_rtol

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Solve A x = b by conjugate gradients.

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
            The solution and how the solve ended.
        """
        operator = with_definite_tag(operator)
        dtype = operator_dtype(operator, vector)
        # tol_abs and s = maxₙ |b_n| (s is None: no rescaling)
        atol, scale = rhs_scaling(self.atol, dtype, 1e-4, vector)
        rtol = resolve_tolerance(self.rtol, dtype, 1e-4)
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

    def with_preconditioner(self, preconditioner: AbstractPreconditioner) -> BBMMSolver:
        """A copy whose solve uses ``preconditioner``.

        Args:
            preconditioner: The preconditioner to attach.

        Returns:
            The `BBMMSolver` with ``preconditioner`` set.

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

        With no ``key`` the probes z^(i) come from ``PRNGKey(seed)``, the
        same on every call. Without a ``preconditioner`` this is plain SLQ;
        with one it is the preconditioned mBCG pass of
        `gaussx_linalg.inv_quad_logdet` with no right-hand side.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            key: PRNG key for the probes z^(i). ``None`` uses
                ``jax.random.PRNGKey(seed)``.

        Returns:
            Scalar estimate of log det A.

        Raises:
            ValueError: If the preconditioner does not know P
                (``supports_slq()`` is ``False``).
        """
        if self.preconditioner is not None:
            # lazy import, cycle: _primitives._inv_quad_logdet -> _strategies._bbmm
            from gaussx_linalg._primitives._inv_quad_logdet import inv_quad_logdet

            dtype = operator.in_structure().dtype
            no_rhs = jnp.zeros((operator.in_size(), 0), dtype=dtype)
            _, logdet_value = inv_quad_logdet(operator, no_rhs, strategy=self, key=key)
            return logdet_value
        return SLQLogdet(
            num_probes=self.num_probes,
            lanczos_order=self.lanczos_order,
            seed=self.seed,
        ).logdet(operator, key=key)

    def solve_and_logdet(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> tuple[Float[Array, " n"], Float[Array, ""]]:
        """Solve A x = b and estimate log det A in one call.

            (x, log det A) = (A⁻¹ b, SLQ estimate)

        A convenience wrapper: it costs exactly `solve` plus `logdet`, with
        no shared matvecs. For the shared mBCG pass use
        ``gaussx_linalg.inv_quad_logdet(operator, rhs, strategy=self)``.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            Tuple ``(solution, logdet)`` holding x and the estimate of
            log det A.

        Raises:
            equinox.EquinoxRuntimeError: If CG has not converged after
                ``max_steps`` steps and ``throw`` is set.
        """
        return self.solve(operator, vector), self.logdet(operator)
