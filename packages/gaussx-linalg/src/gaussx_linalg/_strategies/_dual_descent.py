"""Stochastic dual descent: a solve that reads a few rows of A per step.

A is an N × N symmetric positive definite operator, b the right-hand side and
x = A⁻¹ b, the minimiser of the dual objective

    𝒥(x) = ½ xᵀ A x − bᵀ x,   ∇𝒥(x) = A x − b.

Conjugate gradients needs all N rows of A before it changes x once.
Stochastic dual descent (Lin et al., 2024) reads B rows I_t, the batch of
step t, and moves those B entries of x. With the velocity u_t, momentum ρ and
step length η (the paper's η N / B),

    w_t = x_t + ρ u_t,
    m_t = A[I_t, :] w_t − b[I_t],
    u_t+1 = ρ u_t,   u_t+1[I_t] −= η m_t,   x_t+1 = x_t + u_t+1,

and the answer is the running average x̄_t+1 = β x_t+1 + (1 − β) x̄_t with
β = 100 / T over T steps (an average over the last pass at most). The misses
m_t vanish at the solution, so the noise of the batches dies out as the
iterate converges and η needs no schedule.

Two choices differ from the paper. The rows are shuffled once per pass and cut
into batches, instead of drawn anew at every step, so a pass of ⌈N / B⌉ steps
reads every row (the last batch is filled up with rows of the first). The mean
square of its misses is then an estimate of the residual that costs no
product. And η is not tuned by hand. The velocity repeats a correction with
weights 1, ρ, ρ², …, so before its rows come up again an entry has moved by
η m / (1 − ρ) in all. That is a block relaxation, which converges if
η λ_max(A[I, I]) / (1 − ρ) < 2, so

    η = 1.5 (1 − ρ) / λ,

with λ the largest eigenvalue over a few sampled batches. A diagonal part of A
enters λ by its largest entry, so one noisy reading cannot be missed.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Int

from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators._definite import is_known_definite
from gaussx_linalg._operators._split import split_diagonal
from gaussx_linalg._primitives._submatrix import has_submatrix_rule, submatrix
from gaussx_linalg._strategies._base import (
    AbstractSolveStrategy,
    _lineax_stats,
    _SolveStats,
)
from gaussx_linalg._strategies._tolerances import (
    max_scale,
    operator_dtype,
    resolve_tolerance,
)


# Batches whose largest eigenvalue sets the step length
_STEP_SIZE_BATCHES = 4

# η λ / (1 − ρ), the relaxation factor: 2 is the limit, and the rest is a
# margin for batches with a larger λ than the sampled ones
_RELAXATION = 1.5


class DualDescentResult(eqx.Module):
    """What `stochastic_dual_descent` returns.

    Attributes:
        value: The averaged iterate x̄_T ≈ A⁻¹ b.
        residuals: An estimate of ‖b − A x‖₂ / ‖b‖₂ for each pass, from the
            misses the pass saw anyway. It is the average over the pass, so
            it lags behind the iterate while that still improves.
        step_size: The step length η that was used.
    """

    value: Float[Array, " N"]
    residuals: Float[Array, " passes"]
    step_size: Float[Array, ""]


def _system_parts(
    operator: lx.AbstractLinearOperator, dtype: DTypeLike
) -> tuple[lx.AbstractLinearOperator, Float[Array, " N"]]:
    """A = K + diag(d) as (K, d), with d = 0 where the system does not split."""
    split = split_diagonal(operator)
    if split is not None:
        return split.base, split.diagonal.astype(dtype)
    return operator, jnp.zeros(operator.in_size(), dtype)


def _largest_batch_eigenvalue(
    base: lx.AbstractLinearOperator,
    batches: Int[Array, "count B"],
) -> Float[Array, ""]:
    """max λ_max(K[I, I]) over the sampled batches I."""

    def largest_eigenvalue(indices: Int[Array, " B"]) -> Float[Array, ""]:
        return jnp.linalg.eigvalsh(submatrix(base, indices, indices))[-1]

    # one batch at a time
    return jnp.max(jax.lax.map(largest_eigenvalue, batches))


def stochastic_dual_descent(
    operator: lx.AbstractLinearOperator,
    vector: Float[Array, " N"],
    *,
    key: jax.Array,
    passes: int = 30,
    batch_size: int = 512,
    momentum: float = 0.9,
    step_size: float | Float[Array, ""] | None = None,
) -> DualDescentResult:
    """Solve A x = b by stochastic dual descent, for a fixed number of passes.

        x̄_T ≈ argmin_x ½ xᵀ A x − bᵀ x

    One pass reads each row of A once and costs about as much as one product
    A v, but it changes x N / B times. That pays when the budget is a few
    tens of products and A is badly conditioned: conjugate gradients converges
    faster in the end, yet its early iterates can be worse than zero. Under
    ``jax.vmap`` over b the rows of a batch are read once for all right-hand
    sides, so 64 posterior samples cost little more than one.

    `StochasticDualDescentSolver` is the same method as a solver strategy: it
    checks the last residual and differentiates implicitly. Call this function
    to see how the residual falls, for example to choose ``passes``.

    Algorithm:
        1. Split A = K + diag(d), so a diagonal costs no rows.
        2. Unless η is given, set η = 1.5 (1 − ρ) / λ with
           λ = max λ_max(K[I, I]) + max d over 4 sampled batches I. An outlier
           inside K can be missed; one in d cannot.
        3. In each pass shuffle the rows, cut them into ⌈N / B⌉ batches and
           take one step per batch: look ahead, read B rows, correct B
           entries, average. The descent runs on b / maxₙ |b_n|.

    Args:
        operator: Symmetric positive definite A, N × N, whose rows
            `gaussx_linalg.submatrix` can read: dense, structured, or of a
            class registered there.
        vector: Right-hand side b, of length N.
        key: PRNG key of the shuffles.
        passes: How often every row is read.
        batch_size: Rows per step B; N if that is smaller.
        momentum: ρ in [0, 1).
        step_size: Step length η, the paper's η N / B; ``None`` takes it
            from the batches.

    Returns:
        The averaged iterate, the residual estimate of each pass and η.

    Raises:
        ValueError: If ``passes`` or ``batch_size`` is below 1, or
            ``momentum`` outside [0, 1).
        NotImplementedError: If the rows of A cannot be read without
            forming A.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> x = jnp.linspace(0.0, 10.0, 200)
        >>> gram = jnp.exp(-0.5 * (x[:, None] - x[None, :]) ** 2)
        >>> A = lx.MatrixLinearOperator(
        ...     gram + 0.1 * jnp.eye(200), lx.positive_semidefinite_tag
        ... )
        >>> b = jnp.sin(x)
        >>> result = gaussx_linalg.stochastic_dual_descent(
        ...     A, b, key=jr.key(0), passes=50, batch_size=20
        ... )
        >>> bool(result.residuals[-1] < 1e-2 < result.residuals[0])
        True
        >>> bool(jnp.allclose(A.mv(result.value), b, atol=1e-2))
        True

    References:
        Lin et al. (2024), Stochastic gradient descent for Gaussian processes
        done right, arXiv:2310.20581.
    """
    if passes < 1:
        raise ValueError(f"passes must be at least 1, got {passes}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    if not 0.0 <= momentum < 1.0:
        raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
    size = vector.shape[0]
    rows = min(batch_size, size)
    steps_per_pass = -(-size // rows)
    # β = 100 / T, no averaging in a run of 100 steps or fewer, and never over
    # more than one pass: the residual is judged on the last one, and a longer
    # average gathers rounding error in float32
    share = max(min(1.0, 100.0 / (passes * steps_per_pass)), 1.0 / steps_per_pass)
    base, diagonal = _system_parts(operator, vector.dtype)
    if not has_submatrix_rule(base):
        raise NotImplementedError(
            f"Stochastic dual descent reads rows of the system, and those of "
            f"{type(base).__name__} cannot be read without forming the whole "
            "matrix. Register its class with @gaussx_linalg.submatrix.register, "
            "or use a solver that needs only products, such as "
            "gaussx_linalg.CGSolver."
        )
    # s = maxₙ |b_n|, so that the squared misses stay in float32's range
    scale = max_scale(vector)
    target = vector / scale
    columns = jnp.arange(size)

    def shuffled_batches(key: jax.Array) -> Int[Array, "steps B"]:
        order = jr.permutation(key, size)
        # fill the last batch with rows of the first
        order = jnp.concatenate([order, order[: steps_per_pass * rows - size]])
        return rearrange(order, "(steps b) -> steps b", b=rows)

    step_key, pass_key = jr.split(key)
    if step_size is None:
        count = min(_STEP_SIZE_BATCHES, steps_per_pass)
        eigenvalue = _largest_batch_eigenvalue(base, shuffled_batches(step_key)[:count])
        eigenvalue = eigenvalue + jnp.max(diagonal)
        # η = 1.5 (1 − ρ) / λ
        eta = _RELAXATION * (1.0 - momentum) / eigenvalue
    else:
        eta = jnp.asarray(step_size)
    eta = eta.astype(vector.dtype)

    def step(state, indices: Int[Array, " B"]):
        iterate, velocity, average = state
        # w = x + ρ u
        ahead = iterate + momentum * velocity
        # m = A[I, :] w − b[I]
        kernel_part = (submatrix(base, indices, columns) @ ahead).astype(vector.dtype)
        miss = kernel_part + diagonal[indices] * ahead[indices] - target[indices]
        # u ← ρ u, u[I] ← u[I] − η m
        velocity = (momentum * velocity).at[indices].add(-eta * miss)
        # x ← x + u
        iterate = iterate + velocity
        # x̄ ← β x + (1 − β) x̄, in the form that rounds less for a small β
        average = average + share * (iterate - average)
        return (iterate, velocity, average), einx.sum("[b]", miss**2)

    def one_pass(state, key: jax.Array):
        state, squares = jax.lax.scan(step, state, shuffled_batches(key))
        # ‖r‖₂² ≈ N mean(m²)
        return state, jnp.sqrt(size * jnp.mean(squares) / rows)

    zeros = jnp.zeros_like(target)
    (_, _, average), residual_norms = jax.lax.scan(
        one_pass, (zeros, zeros, zeros), jr.split(pass_key, passes)
    )
    rhs_norm = jnp.linalg.norm(target)
    # ‖b‖₂ = 0 for a zero right-hand side; divide by 1 instead
    residuals = residual_norms / jnp.where(rhs_norm > 0.0, rhs_norm, 1.0)
    return DualDescentResult(value=scale * average, residuals=residuals, step_size=eta)


class _DualDescent(lx.AbstractLinearSolver):
    """`stochastic_dual_descent` as a lineax solver, for its implicit gradients.

    The backward pass of x = A⁻¹ b is one more descent with Aᵀ = A, not a tape
    through the steps.

    Attributes:
        key: PRNG key of the shuffles.
        passes: How often every row is read.
        batch_size: Rows per step B.
        momentum: ρ.
        step_size: η, or ``None``.
        rtol: Relative tolerance tol_rel on the residual norm.
        atol: Absolute tolerance tol_abs on the residual norm.
    """

    key: jax.Array
    passes: int = eqx.field(static=True)
    batch_size: int = eqx.field(static=True)
    momentum: float = eqx.field(static=True)
    step_size: float | None = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)

    def init(
        self, operator: lx.AbstractLinearOperator, options: dict[str, Any]
    ) -> lx.AbstractLinearOperator:
        """Keep A itself: linearising it would lose its rows.

        Args:
            operator: Symmetric positive definite A.
            options: Unused lineax options.

        Returns:
            The operator, the solver state.

        Raises:
            ValueError: If A is not known to be positive semidefinite.
        """
        del options
        if not is_known_definite(operator):
            raise ValueError(
                "Stochastic dual descent needs a positive definite operator; tag "
                "it with lineax.positive_semidefinite_tag if it is one."
            )
        return operator

    def compute(
        self,
        state: lx.AbstractLinearOperator,
        vector: Float[Array, " N"],
        options: dict[str, Any],
    ) -> tuple[Float[Array, " N"], lx.RESULTS, dict[str, Any]]:
        """Run the descent and judge its last pass.

            success if ‖r‖₂ ≤ tol_abs + tol_rel ‖b‖₂

        Args:
            state: The operator A from `init`.
            vector: Right-hand side b, of length N.
            options: Unused lineax options.

        Returns:
            Tuple ``(solution, result, stats)``: x̄, lineax's success or
            ``max_steps_reached`` flag, and the passes made and allowed.
        """
        del options
        result = stochastic_dual_descent(
            state,
            vector,
            key=self.key,
            passes=self.passes,
            batch_size=self.batch_size,
            momentum=self.momentum,
            step_size=self.step_size,
        )
        # ‖r‖₂ / ‖b‖₂ ≤ tol_rel, or ‖r‖₂ ≤ tol_abs + tol_rel ‖b‖₂. NaN after a
        # divergence compares false, so it is reported too
        rhs_norm = jnp.linalg.norm(vector)
        residual = result.residuals[-1]
        converged = (residual <= self.rtol) | (
            residual * rhs_norm <= self.atol + self.rtol * rhs_norm
        )
        verdict = lx.RESULTS.where(
            converged, lx.RESULTS.successful, lx.RESULTS.max_steps_reached
        )
        stats = {"num_steps": jnp.asarray(self.passes), "max_steps": self.passes}
        return result.value, verdict, stats

    def transpose(self, state: lx.AbstractLinearOperator, options: dict[str, Any]):
        """The state for solving with Aᵀ = A, used by the implicit derivative.

        Args:
            state: The operator A.
            options: lineax options, passed through.

        Returns:
            Tuple ``(state, options)``.
        """
        return state, options

    def conj(self, state: lx.AbstractLinearOperator, options: dict[str, Any]):
        """The state for the complex conjugate of a real A, which is A.

        Args:
            state: The operator A.
            options: lineax options, passed through.

        Returns:
            Tuple ``(state, options)``.
        """
        return state, options

    def assume_full_rank(self) -> bool:
        """A is positive definite.

        Returns:
            ``True``.
        """
        return True


class StochasticDualDescentSolver(AbstractSolveStrategy):
    """Solve a kernel system by reading a few of its rows per step.

        x̄_T ≈ argmin_x ½ xᵀ A x − bᵀ x

    `stochastic_dual_descent` as a solver strategy, for a large, badly
    conditioned A and a budget of a few tens of products A v. The system must
    offer its rows (`gaussx_linalg.submatrix`): a dense matrix, or a
    matrix-free kernel operator whose library registered it.

    The descent always makes ``passes`` passes; it has no early stop, so the
    right-hand sides of a ``jax.vmap`` share every row that is read. It then
    raises if the residual of the last pass is above tolerance, unless
    ``throw=False``. The residual is an estimate from the misses of that pass.
    Gradients are implicit: one more descent, with the same shuffles.

    The strategy only solves. `gaussx_linalg.compose_solver` pairs it with a
    log-determinant.

    Attributes:
        key: PRNG key of the shuffles, a leaf that can change under ``jit``.
        passes: How often every row is read; one pass costs about one A v.
        batch_size: Rows per step B; N if that is smaller.
        momentum: ρ in [0, 1).
        step_size: Step length η; ``None``: 1.5 (1 − ρ) / λ, with λ
            the largest eigenvalue over sampled batches.
        rtol: Relative tolerance tol_rel. ``None``: 1e-2, looser than the
            Krylov strategies, since the method is meant for a small budget.
        atol: Absolute tolerance tol_abs. ``None``: 0.
        throw: Raise when the last residual is above tolerance.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> x = jnp.linspace(0.0, 10.0, 200)
        >>> gram = jnp.exp(-0.5 * (x[:, None] - x[None, :]) ** 2)
        >>> A = lx.MatrixLinearOperator(
        ...     gram + 0.1 * jnp.eye(200), lx.positive_semidefinite_tag
        ... )
        >>> solver = gaussx_linalg.StochasticDualDescentSolver(
        ...     jr.key(0), passes=50, batch_size=20
        ... )
        >>> weights = solver.solve(A, jnp.sin(x))
        >>> bool(jnp.allclose(A.mv(weights), jnp.sin(x), atol=1e-2))
        True

        Too few passes raise:

        >>> short = gaussx_linalg.StochasticDualDescentSolver(
        ...     jr.key(0), passes=1, batch_size=20
        ... )
        >>> short.solve(A, jnp.sin(x))  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        equinox.EquinoxRuntimeError: The maximum number of solver steps was reached.

    References:
        Lin et al. (2024), Stochastic gradient descent for Gaussian processes
        done right, arXiv:2310.20581.
    """

    _no_preconditioner_reason = "it has no preconditioned form here"

    key: jax.Array
    passes: int = eqx.field(static=True, default=30)
    batch_size: int = eqx.field(static=True, default=512)
    momentum: float = eqx.field(static=True, default=0.9)
    step_size: float | None = eqx.field(static=True, default=None)
    rtol: float | None = eqx.field(static=True, default=None)
    atol: float | None = eqx.field(static=True, default=None)
    throw: bool = eqx.field(static=True, default=True)

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " N"],
    ) -> Float[Array, " N"]:
        """Solve A x = b by stochastic dual descent.

            x = A⁻¹ b

        Args:
            operator: Symmetric positive definite A, N × N, tagged so.
            vector: Right-hand side b, of length N.

        Returns:
            The averaged iterate x̄, of length N.

        Raises:
            equinox.EquinoxRuntimeError: If the residual of the last pass is
                above tolerance and ``throw`` is set.
            ValueError: If A is not tagged positive semidefinite.
            NotImplementedError: If the rows of A cannot be read.
        """
        return self._solve_with_stats(operator, vector).value

    def _solve_with_stats(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " N"],
        initial_guess: Float[Array, " N"] | None = None,
    ) -> _SolveStats:
        """`solve`, with the passes made and the verdict.

        Args:
            operator: Symmetric positive definite A, N × N.
            vector: Right-hand side b, of length N.
            initial_guess: First guess x₀, of length N, or ``None`` for zero.

        Returns:
            The solution and how the solve ended.
        """
        dtype = operator_dtype(operator, vector)
        self._refuse_guess(initial_guess)
        rtol = resolve_tolerance(self.rtol, dtype, 1e-2)
        atol = 0.0 if self.atol is None else self.atol
        solver = _DualDescent(
            key=self.key,
            passes=self.passes,
            batch_size=self.batch_size,
            momentum=self.momentum,
            step_size=self.step_size,
            rtol=rtol,
            atol=atol,
        )
        solution = lx.linear_solve(operator, vector, solver, throw=self.throw)
        return _lineax_stats(solution, solution.value, rtol, atol, None)
