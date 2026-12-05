"""BayesCG: conjugate gradients with a Gaussian posterior over the solution.

A is an N × N symmetric positive-definite operator and b the right-hand side
of A x = b. BayesCG starts from a prior x ~ 𝒩(0, Σ₀) and, at step j, observes
the linear functional s_jᵀ A x = s_jᵀ b along a search direction s_j, the
directions being A Σ₀ A-conjugate. After m steps the posterior is
𝒩(x_m, Σ_m), and Σ_m says how far the truncated solve x_m may be from the
exact solution x = A⁻¹ b.
"""

from __future__ import annotations

from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int

from gaussx_infer._einx import einsum, rearrange
from gaussx_infer._gaussians._state import GaussianState
from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._solve_frontend import SolveInfo
from gaussx_linalg._strategies._base import AbstractSolverStrategy
from gaussx_linalg._strategies._slq_logdet import SLQLogdet
from gaussx_linalg._strategies._tolerances import operator_dtype, resolve_tolerance


_PRIORS = ("krylov", "given")


class BayesCGSolver(AbstractSolverStrategy):
    """BayesCG: the CG answer plus a Gaussian over the error of a capped solve.

        x ~ 𝒩(0, Σ₀),   observed sⱼᵀ A x = sⱼᵀ b,   j = 1, …, m
        x | data ~ 𝒩(x_m, Σ_m)

    ``solve`` returns the posterior mean x_m; `bayes_cg` returns the whole
    posterior. Two priors (Cockayne et al. 2019; Reid et al. 2020):

    - ``"krylov"``: the prior is never formed. The mean is the CG iterate,
      and Σ_m = ∑ᵢ αᵢ² pᵢ pᵢᵀ over the ``delay`` CG steps after step m, the
      increments CG would still have added (Reid et al.'s approximate Krylov
      posterior; the weights αᵢ² pᵢᵀ A pᵢ = γᵢ are CG's own coefficients, so
      no further scale is fitted). Its rank is ``delay``, and it costs
      ``delay`` more products with A.
    - ``"given"``: the caller passes Σ₀ to `bayes_cg`. Each step costs two
      products with A and one with Σ₀, and Σ_m = Σ₀ − U Uᵀ has rank m. With
      Σ₀ = A⁻¹ the mean is the CG iterate.

    Unlike the other iterative strategies, BayesCG does not raise when it
    runs out of ``max_steps``: an unconverged iterate is the point, and Σ_m
    reports how far it is from the solution. The residuals are
    reorthogonalised against the stored ones at every step, so the iterates
    keep their conjugacy in floating point; that stores N × ``max_steps``
    numbers, which bounds ``max_steps`` for a large N. ``logdet`` is the
    stochastic Lanczos quadrature estimate of `gaussx_linalg.SLQLogdet`.

    Attributes:
        max_steps: Maximum number of steps m.
        prior: ``"krylov"`` or ``"given"``.
        delay: The extra CG steps d that build the Krylov covariance.
        rtol: Relative tolerance tol_rel: stop once every
            |r_n| ≤ tol_abs + tol_rel |b_n|. ``None``: 1e-5 in float64, 1e-3
            in float32.
        atol: Absolute tolerance tol_abs, resolved as ``rtol``.

    References:
        Cockayne, Oates, Ipsen and Girolami (2019), A Bayesian conjugate
        gradient method, Bayesian Analysis 14(3), 937-1012,
        doi:10.1214/19-BA1145. Reid, Ipsen, Cockayne and Oates (2020),
        BayesCG as an uncertainty aware version of CG, arXiv:2008.03225.

    Examples:
        A capped solve of a 3 × 3 system returns the CG iterate:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> b = jnp.array([1.0, 2.0, 3.0])
        >>> solver = gaussx_infer.BayesCGSolver(max_steps=3, delay=1)
        >>> bool(jnp.allclose(matrix @ solver.solve(A, b), b, atol=1e-4))
        True

        The ``"given"`` prior needs Σ₀, which only `bayes_cg` takes:

        >>> gaussx_infer.BayesCGSolver(prior="given").solve(A, b)
        Traceback (most recent call last):
        ...
        ValueError: prior='given' needs Σ₀; call bayes_cg(..., prior_cov=Σ₀).
    """

    max_steps: int = eqx.field(static=True, default=50)
    prior: Literal["krylov", "given"] = eqx.field(static=True, default="krylov")
    delay: int = eqx.field(static=True, default=5)
    rtol: float | None = eqx.field(static=True, default=None)
    atol: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Check the options.

        Raises:
            ValueError: If ``prior`` is not a known prior, or ``max_steps`` or
                ``delay`` is below 1.
        """
        if self.prior not in _PRIORS:
            raise ValueError(f"prior must be one of {_PRIORS}, got {self.prior!r}.")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}.")
        if self.delay < 1:
            raise ValueError(f"delay must be at least 1, got {self.delay}.")

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Return the posterior mean x_m of A x = b under the Krylov prior.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            The posterior mean x_m, of length N.

        Raises:
            ValueError: If ``prior`` is ``"given"``, which needs Σ₀.
        """
        if self.prior == "given":
            raise ValueError(
                "prior='given' needs Σ₀; call bayes_cg(..., prior_cov=Σ₀)."
            )
        # through lineax, so reverse mode differentiates implicitly, by A⁻¹
        return lx.linear_solve(operator, vector, self.as_lineax()).value

    def logdet(
        self,
        operator: lx.AbstractLinearOperator,
        *,
        key: jax.Array | None = None,
    ) -> Float[Array, ""]:
        """Estimate log det A by stochastic Lanczos quadrature.

        Args:
            operator: Symmetric positive-definite operator A, N × N.
            key: PRNG key for the probes; ``None`` reuses the same probes.

        Returns:
            Scalar estimate of log det A.
        """
        return SLQLogdet().logdet(operator, key=key)

    def as_lineax(
        self, prior_cov: lx.AbstractLinearOperator | None = None
    ) -> lx.AbstractLinearSolver:
        """This solver as a lineax solver, with Σ_m in the solution's stats.

        ``lineax.linear_solve(A, b, solver.as_lineax())`` returns the mean
        x_m as its value and the posterior covariance Σ_m as
        ``stats["covariance"]``; its result is always successful, since Σ_m
        reports an unconverged solve.

        Args:
            prior_cov: Σ₀ for the ``"given"`` prior; ``None`` for ``"krylov"``.

        Returns:
            A lineax solver for symmetric positive-definite operators.

        Raises:
            ValueError: If ``prior_cov`` does not match ``prior``.
        """
        _check_prior(self, prior_cov)
        return _BayesCG(strategy=self, prior_cov=prior_cov)


def bayes_cg(
    operator: lx.AbstractLinearOperator,
    vector: Float[Array, " N"],
    *,
    solver: BayesCGSolver,
    prior_cov: lx.AbstractLinearOperator | None = None,
) -> tuple[GaussianState, SolveInfo]:
    """Solve A x = b by BayesCG and return the posterior over x.

        α_j = r_j₋₁ᵀ r_j₋₁ / s_jᵀ A Σ₀ A s_j,   x_j = x_j₋₁ + α_j Σ₀ A s_j
        r_j = r_j₋₁ − α_j A Σ₀ A s_j,         s_j₊₁ = r_j + β_j s_j
        Σ_m = Σ₀ − Σ₀ A S_m Λ_m⁻¹ S_mᵀ A Σ₀,  Λ_m = S_mᵀ A Σ₀ A S_m

    with β_j = r_jᵀ r_j / r_j₋₁ᵀ r_j₋₁, x₀ = 0 and s₁ = r₀ = b. This is
    `condition_linear` with H = S_mᵀ A and no noise, built one direction per
    step. Under the Krylov prior Σ₀ A is the identity, so the steps are CG's,
    and Σ_m = ∑ᵢ αᵢ² sᵢ sᵢᵀ over the next ``delay`` steps.

    Algorithm:
        1. Iterate the steps above to the tolerance or ``max_steps``,
           stopping early once the Krylov space is exhausted (N steps, or
           ‖r‖ ≤ N ε ‖b‖), reorthogonalising each residual against the earlier ones and
           storing the factor columns Σ₀ A s_j / √λ_j.
        2. ``"given"``: Σ_m = Σ₀ − U Uᵀ. ``"krylov"``: run ``delay`` more
           steps and keep their increments αᵢ sᵢ as the factor V of
           Σ_m = V Vᵀ.
        3. Recompute b − A x_m and judge convergence on it, not on the
           recurrence residual, for the solve info.

    Args:
        operator: Symmetric positive-definite operator A, N × N.
        vector: Right-hand side b, of length N.
        solver: The `BayesCGSolver` holding the prior, steps and tolerances.
        prior_cov: Σ₀ for ``prior="given"``; must be ``None`` for
            ``"krylov"``.

    Returns:
        Tuple ``(posterior, info)``: the posterior 𝒩(x_m, Σ_m) as a
        `GaussianState`, its covariance a PSD-tagged `LowRankUpdate`, and the
        steps, residual norm and convergence flag as a `SolveInfo`.

    Raises:
        ValueError: If ``prior_cov`` is missing for ``"given"`` or passed
            for ``"krylov"``.

    Examples:
        At m = N steps under Σ₀ = A⁻¹ the posterior collapses onto the
        solution:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> inverse = lx.MatrixLinearOperator(
        ...     jnp.linalg.inv(matrix), lx.positive_semidefinite_tag
        ... )
        >>> solver = gaussx_infer.BayesCGSolver(max_steps=2, prior="given")
        >>> posterior, info = gaussx_infer.bayes_cg(
        ...     A, jnp.array([1.0, 2.0]), solver=solver, prior_cov=inverse
        ... )
        >>> b = jnp.array([1.0, 2.0])
        >>> bool(jnp.allclose(matrix @ posterior.mean, b, atol=1e-4))
        True
        >>> bool(jnp.allclose(posterior.cov.as_matrix(), 0.0, atol=1e-4))
        True

        Capped early, the Krylov posterior keeps the error CG left:

        >>> capped = gaussx_infer.BayesCGSolver(max_steps=1, delay=1)
        >>> posterior, info = gaussx_infer.bayes_cg(A, b, solver=capped)
        >>> int(info.iterations), bool(info.converged), posterior.cov.rank
        (1, False, 1)
    """
    _check_prior(solver, prior_cov)
    dtype = operator_dtype(operator, vector)
    rtol = resolve_tolerance(solver.rtol, dtype, 1e-5)
    atol = resolve_tolerance(solver.atol, dtype, 1e-5)
    krylov = prior_cov is None

    def apply_prior(v: Array) -> Array:
        # Σ₀ v; under the Krylov prior Σ₀ A = I, so Σ₀ (A s) = s is never asked
        return v if prior_cov is None else prior_cov.mv(v)

    tolerance = atol + rtol * jnp.abs(vector)
    run = _iterate(
        operator.mv,
        apply_prior,
        vector,
        max_steps=solver.max_steps,
        tolerance=tolerance,
        krylov=krylov,
        spare=solver.delay if krylov else 0,
    )
    if krylov:
        factor = _krylov_factor(operator.mv, run, solver.delay)
        zeros = lx.DiagonalLinearOperator(jnp.zeros_like(vector))
        cov = LowRankUpdate(zeros, factor, tags=lx.positive_semidefinite_tag)
    else:
        weights = -jnp.ones(run.factor.shape[1], dtype=vector.dtype)
        cov = LowRankUpdate(
            prior_cov, run.factor, weights, tags=lx.positive_semidefinite_tag
        )
    # b − A x_m, recomputed from x_m: on an ill-conditioned A the
    # reorthogonalised recurrence residual can fall below the tolerance first
    true_residual = vector - operator.mv(run.mean)
    info = SolveInfo(
        iterations=run.steps,
        residual_norm=jnp.linalg.norm(true_residual),
        converged=jnp.all(jnp.abs(true_residual) <= tolerance),
    )
    return GaussianState(mean=run.mean, cov=cov), info


def _check_prior(
    solver: BayesCGSolver, prior_cov: lx.AbstractLinearOperator | None
) -> None:
    """Raise unless Σ₀ is passed exactly when the prior is ``"given"``."""
    if solver.prior == "given" and prior_cov is None:
        raise ValueError("prior='given' needs Σ₀; pass prior_cov=Σ₀.")
    if solver.prior == "krylov" and prior_cov is not None:
        raise ValueError("prior='krylov' builds its own prior; drop prior_cov.")


class _Run(eqx.Module):
    """The BayesCG iteration's state after step j.

    Attributes:
        steps: The steps j taken.
        mean: The iterate x_j.
        residual: r_j = b − A x_j, reorthogonalised.
        direction: The next search direction s_j₊₁.
        residual_sq: r_jᵀ r_j.
        factor: Columns Σ₀ A sᵢ / √λᵢ, i ≤ j; zero beyond j.
        basis: Orthonormal residual directions rᵢ / ‖rᵢ‖, i ≤ j; zero beyond.
        converged: Every |r_j,n| is within the tolerance.
    """

    steps: Int[Array, ""]
    mean: Float[Array, " N"]
    residual: Float[Array, " N"]
    direction: Float[Array, " N"]
    residual_sq: Float[Array, ""]
    factor: Float[Array, "N K"]
    basis: Float[Array, "N K1"]
    converged: Bool[Array, ""]


def _step(apply_a, apply_prior, run: _Run, *, krylov: bool):
    """One BayesCG step from ``run``: the new state, αⱼ and Σ₀ A sⱼ."""
    direction = run.direction
    # A s
    a_direction = apply_a(direction)
    # w = Σ₀ A s (s itself under the Krylov prior)
    prior_direction = direction if krylov else apply_prior(a_direction)
    # λ = sᵀ A Σ₀ A s
    curvature = jnp.dot(a_direction, prior_direction)
    positive = curvature > 0
    safe_curvature = jnp.where(positive, curvature, 1.0)
    # α = rᵀ r / λ, zero once the residual vanishes
    step_size = jnp.where(positive, run.residual_sq / safe_curvature, 0.0)
    mean = run.mean + step_size * prior_direction
    # A Σ₀ A s (A s under the Krylov prior)
    a_prior_direction = a_direction if krylov else apply_a(prior_direction)
    residual = run.residual - step_size * a_prior_direction
    # reorthogonalise against the earlier residuals: r ← r − Q (Qᵀ r)
    residual = residual - run.basis @ einsum(run.basis, residual, "n k, n -> k")
    residual_sq = jnp.dot(residual, residual)
    # β = r_jᵀ r_j / r_j₋₁ᵀ r_j₋₁
    ratio = jnp.where(
        run.residual_sq > 0,
        residual_sq / jnp.where(run.residual_sq > 0, run.residual_sq, 1.0),
        0.0,
    )
    new_direction = residual + ratio * direction
    norm = jnp.sqrt(residual_sq)
    unit_residual = jnp.where(norm > 0, residual / jnp.where(norm > 0, norm, 1.0), 0.0)
    column = jnp.where(positive, prior_direction / jnp.sqrt(safe_curvature), 0.0)
    index = jnp.minimum(run.steps, run.factor.shape[1] - 1)
    new_run = _Run(
        steps=run.steps + 1,
        mean=mean,
        residual=residual,
        direction=new_direction,
        residual_sq=residual_sq,
        factor=run.factor.at[:, index].set(column),
        basis=run.basis.at[:, index + 1].set(unit_residual),
        converged=run.converged,
    )
    return new_run, step_size, prior_direction


def _iterate(
    apply_a, apply_prior, vector, *, max_steps, tolerance, krylov, spare
) -> _Run:
    """Run BayesCG steps until every |r_n| ≤ tolerance_n or ``max_steps``.

    It also stops after N steps, or once ‖r‖ ≤ N ε ‖b‖, when the Krylov space
    is exhausted.

    ``spare`` columns beyond ``max_steps`` hold the Krylov delay steps.
    """
    size = vector.shape[0]
    norm = jnp.linalg.norm(vector)
    first = jnp.where(norm > 0, vector / jnp.where(norm > 0, norm, 1.0), 0.0)
    columns = max_steps + spare
    basis = jnp.zeros((size, columns + 1), vector.dtype).at[:, 0].set(first)
    run = _Run(
        steps=jnp.asarray(0),
        mean=jnp.zeros_like(vector),
        residual=vector,
        direction=vector,
        residual_sq=jnp.dot(vector, vector),
        factor=jnp.zeros((size, columns), vector.dtype),
        basis=basis,
        converged=jnp.all(jnp.abs(vector) <= tolerance),
    )

    # past N steps, or once r is round-off, the search space is exhausted: a
    # further direction is noise, and under the given prior its unit-norm
    # factor column would make Σ_m indefinite
    step_limit = min(max_steps, size)
    floor = (size * jnp.finfo(vector.dtype).eps * norm) ** 2

    def keep_going(run: _Run) -> Array:
        exhausted = run.residual_sq <= floor
        return (run.steps < step_limit) & ~run.converged & ~exhausted

    def body(run: _Run) -> _Run:
        new_run, _, _ = _step(apply_a, apply_prior, run, krylov=krylov)
        converged = jnp.all(jnp.abs(new_run.residual) <= tolerance)
        return eqx.tree_at(lambda r: r.converged, new_run, converged)

    return jax.lax.while_loop(keep_going, body, run)


def _krylov_factor(apply_a, run: _Run, delay: int) -> Float[Array, "N d"]:
    """The increments αᵢ sᵢ of ``delay`` more CG steps, the factor V of Σ_m."""

    def body(run: _Run, _: None) -> tuple[_Run, Array]:
        new_run, step_size, direction = _step(apply_a, None, run, krylov=True)
        return new_run, step_size * direction

    _, increments = jax.lax.scan(body, run, None, length=delay)
    # V, shape (N, d)
    return rearrange(increments, "d n -> n d")


class _BayesCG(lx.AbstractLinearSolver):
    """`BayesCGSolver` as a lineax solver, with Σ_m in the stats.

    Attributes:
        strategy: The `BayesCGSolver` configuration.
        prior_cov: Σ₀ for the ``"given"`` prior, else ``None``.
    """

    strategy: BayesCGSolver
    prior_cov: lx.AbstractLinearOperator | None

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        """Linearise A once for every solve with it.

        Args:
            operator: Square symmetric positive-definite operator A.
            options: Unused lineax options.

        Returns:
            The linearised operator, the solver state.

        Raises:
            ValueError: If A is not square.
        """
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError("BayesCG may only be used with square operators.")
        return lx.linearise(operator)

    def compute(
        self,
        state: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
        options: dict[str, Any],
    ) -> tuple[Float[Array, " n"], lx.RESULTS, dict[str, Any]]:
        """Solve A x = b by BayesCG, with Σ_m in the stats.

        Args:
            state: The linearised operator A from `init`.
            vector: Right-hand side b, of length N.
            options: Unused lineax options.

        Returns:
            Tuple ``(solution, result, stats)``: the mean x_m, lineax's
            success flag, and the steps, convergence flag and covariance Σ_m.
        """
        del options
        posterior, info = bayes_cg(
            state, vector, solver=self.strategy, prior_cov=self.prior_cov
        )
        stats = {
            "num_steps": info.iterations,
            "max_steps": self.strategy.max_steps,
            "converged": info.converged,
            "covariance": posterior.cov,
        }
        return posterior.mean, lx.RESULTS.successful, stats

    def transpose(self, state: lx.AbstractLinearOperator, options: dict[str, Any]):
        """The state for solving with Aᵀ = A, used by the implicit derivative.

        Args:
            state: The linearised operator A.
            options: lineax options, passed through.

        Returns:
            Tuple ``(state, options)`` for Aᵀ.
        """
        return state.transpose(), options

    def conj(self, state: lx.AbstractLinearOperator, options: dict[str, Any]):
        """The state for solving with the complex conjugate of A.

        Args:
            state: The linearised operator A.
            options: lineax options, passed through.

        Returns:
            Tuple ``(state, options)`` for the conjugate of A.
        """
        return lx.conj(state), options

    def assume_full_rank(self) -> bool:
        """BayesCG is used on positive-definite A, so lineax may assume full rank.

        Returns:
            ``True``.
        """
        return True
