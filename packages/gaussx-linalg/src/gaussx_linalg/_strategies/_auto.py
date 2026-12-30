"""Automatic solver strategy: pick the algorithm from A's type, size and tags.

A is an N × N operator. Structured A takes exact structural dispatch, small A
a dense factorisation and large PSD A conjugate gradients.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import equinox as eqx
import jax
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._preconditioners import AbstractPreconditioner
from gaussx_linalg._primitives._levinson import definite_toeplitz
from gaussx_linalg._primitives._logdet import _has_structural_logdet
from gaussx_linalg._primitives._matrix_free import holds_full_matrix
from gaussx_linalg._strategies._automatic import automatic_preconditioner
from gaussx_linalg._strategies._base import (
    AbstractSolverStrategy,
    _SolveStats,
    raise_two_preconditioners,
)
from gaussx_linalg._strategies._blockwise import (
    SCALED_OPERATORS,
    BlockwiseSolver,
    structural_parts,
)
from gaussx_linalg._strategies._cg import CGSolver
from gaussx_linalg._strategies._dense import DenseSolver


# The N up to which a Toeplitz system takes the exact O(N²) recursions, a few
# seconds on one core, rather than CG with its O(N log N) steps.
_LONG_SERIES = 20_000


class AutoSolver(AbstractSolverStrategy):
    """Automatic solver selection from the operator's type, size and tags.

        x = A⁻¹ b,   log |det A|,   by `DenseSolver` or `CGSolver`

    Selection logic:

    - Structured, i.e. any operator with an exact structural solve and
      log-determinant (Diagonal, DiagonalizedOperator, BlockDiag,
      Kronecker, LowRankUpdate, KroneckerSum, SpectralFunction,
      BlockTriDiag and its bidiagonal factors, eigen-reducible sums of
      Kronecker products; also inside ``TaggedLinearOperator``, ``c * A``,
      ``A / c`` and ``-A``): DenseSolver, whose structural dispatch is
      exact and cheap. A `BlockDiag`, `Kronecker` or product with a large
      matrix-free PSD part gets CG and stochastic Lanczos quadrature on that
      part, and the direct solver on the others
    - Small dense (N ≤ ``size_threshold``): DenseSolver
    - Large PSD: CGSolver. Its ``logdet`` is a **stochastic**, fixed-seed
      SLQ estimate (the same probes on every call unless a ``key`` is
      passed, e.g. through `gaussx_linalg.KeyedSolver`); for an exact one use
      ``ComposedSolver(CGSolver(), DenseLogdet())``. Where A is a kernel
      part plus a diagonal by type (`gaussx_linalg.split_diagonal`), CG gets a
      preconditioner: the closed form of the nearest full grid for a
      Kronecker kernel part (`gaussx_linalg.KroneckerNoisePreconditioner`), else a
      partial Cholesky factor (`gaussx_linalg.PartialCholeskyPreconditioner`) if
      the kernel part gives its columns without a full product. A single
      dense matrix K + σ² I does not say what σ² is, and gets plain CG:
      write the noise as a sum to have it used
    - Large general: DenseSolver (fallback)

    Attributes:
        size_threshold: Size N above which a PSD operator is solved
            iteratively. Default: 1000.
        throw: Forwarded to the `CGSolver` built for large PSD operators:
            raise when CG does not converge (the default), or return the
            last iterate unchecked.
        preconditioner: Used instead of the automatic one by the `CGSolver`
            built for a large PSD operator; ignored when a direct solve is
            chosen (gh-390), and for the parts of a structured operator.
        preconditioner_rank: Largest rank of the automatic partial Cholesky
            factor, which stops earlier once what is left of K is small
            against the noise. 0 turns the automatic preconditioner off.
        pivoting: How its pivots are chosen: ``"random"``, in proportion to
            the remaining diagonal, or ``"greedy"``, its largest entry, which
            spends its rank on isolated points when the data are clustered.
        key: PRNG key of the random pivots. ``None`` is a fixed one, so that
            a solve can be repeated.

    Examples:
        A small operator takes the exact dense path:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> b = jnp.array([1.0, 2.0])
        >>> x = gaussx_linalg.AutoSolver().solve(A, b)
        >>> bool(jnp.allclose(matrix @ x, b, atol=1e-5))
        True

        Above ``size_threshold`` a PSD operator goes to CG:

        >>> x = gaussx_linalg.AutoSolver(size_threshold=1).solve(A, b)
        >>> bool(jnp.allclose(matrix @ x, b, atol=1e-3))
        True

        A kernel plus noise, written as a sum, is preconditioned:

        >>> auto = gaussx_linalg.AutoSolver(size_threshold=1)
        >>> system = lx.TaggedLinearOperator(
        ...     A + lx.DiagonalLinearOperator(jnp.array([0.1, 0.1])),
        ...     lx.positive_semidefinite_tag,
        ... )
        >>> x, info = gaussx_linalg.linear_solve_with_info(system, b, solver=auto)
        >>> bool(info.converged)
        True
    """

    size_threshold: int = eqx.field(static=True, default=1000)
    throw: bool = eqx.field(static=True, default=True)
    preconditioner: AbstractPreconditioner | None = None
    preconditioner_rank: int = eqx.field(static=True, default=50)
    pivoting: Literal["random", "greedy"] = eqx.field(static=True, default="random")
    key: jax.Array | None = None

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Solve A x = b with the automatically selected strategy.

            x = A⁻¹ b

        Args:
            operator: Linear operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            Solution x, of length N.
        """
        return self._solver_for(operator).solve(operator, vector)

    def _solve_with_stats(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
        initial_guess: Float[Array, " n"] | None = None,
    ) -> _SolveStats:
        """`solve`, with the stats of the strategy it selects.

        Args:
            operator: Linear operator A, N × N.
            vector: Right-hand side b, of length N.
            initial_guess: First guess x₀, of length N, or ``None`` for zero.

        Returns:
            The solution and how the solve ended.
        """
        strategy = self._solver_for(operator)
        if not isinstance(strategy, CGSolver):
            # a direct solve has no first guess to start from
            initial_guess = None
        return strategy._solve_with_stats(operator, vector, initial_guess)

    def with_preconditioner(self, preconditioner: AbstractPreconditioner) -> AutoSolver:
        """A copy whose solve uses ``preconditioner``.

        Args:
            preconditioner: The preconditioner to attach.

        Returns:
            The `AutoSolver` with ``preconditioner`` set.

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
        """Compute log |det A| with the automatically selected strategy.

            log |det A| = ∑_d log |γ_d|

        with γ_d, d = 1, …, N, the eigenvalues of A; a large PSD A gets the
        stochastic SLQ estimate of `CGSolver`.

        Args:
            operator: Linear operator A, N × N.
            key: Optional PRNG key, forwarded to a stochastic estimator.

        Returns:
            Scalar log |det A|, exact or estimated.
        """
        return self._get_strategy(operator).logdet(operator, key=key)

    def _solver_for(
        self, operator: lx.AbstractLinearOperator
    ) -> AbstractSolverStrategy:
        """The strategy of `_get_strategy`, with a preconditioner for its solve.

        Args:
            operator: Linear operator A, N × N.

        Returns:
            The strategy to solve with. The log-determinant takes no
            preconditioner, so it is not built where only that is needed.
        """
        strategy = self._get_strategy(operator)
        if (
            isinstance(strategy, CGSolver)
            and strategy.preconditioner is None
            and self.preconditioner_rank > 0
        ):
            preconditioner = automatic_preconditioner(
                operator, self.preconditioner_rank, self.pivoting, self.key
            )
            return dataclasses.replace(strategy, preconditioner=preconditioner)
        return strategy

    def _get_strategy(
        self, operator: lx.AbstractLinearOperator
    ) -> AbstractSolverStrategy:
        """Select the strategy for ``operator``.

        Algorithm:
            1. A structured A with a part for rule 4 that does not store its
               matrix: these rules on each part, by `BlockwiseSolver`.
            2. An exact structural solve and log-determinant: `DenseSolver`.
            3. N ≤ ``size_threshold``: `DenseSolver`.
            4. A large PSD A: `CGSolver`, preconditioned where A splits; so
               does a `Toeplitz` with N > 20,000, instead of rule 2.
            5. Otherwise: `DenseSolver`.

        Args:
            operator: Linear operator A, N × N.

        Returns:
            The strategy to use for A.
        """

        if self._takes_parts(operator) and self._iterates(operator):
            # a preconditioner of the whole A does not fit its parts
            return BlockwiseSolver(dataclasses.replace(self, preconditioner=None))

        toeplitz = definite_toeplitz(operator)
        if toeplitz is not None and toeplitz.in_size() > _LONG_SERIES:
            return CGSolver(throw=self.throw, preconditioner=self.preconditioner)

        # Exact structural solve + logdet (gh-321). A sum of Kronecker
        # products only counts when the exact two-term reduction applies;
        # without it ``gaussx_linalg.solve`` would materialize, so it falls through
        # to the size/tag rules below and can still pick up CG.
        if _has_structural_logdet(operator):
            return DenseSolver()

        size = operator.in_size()
        if size <= self.size_threshold:
            return DenseSolver()

        # Large operators: use CG for PSD, DenseSolver otherwise
        if lx.is_positive_semidefinite(operator):
            return CGSolver(throw=self.throw, preconditioner=self.preconditioner)

        return DenseSolver()

    def _takes_parts(self, operator: lx.AbstractLinearOperator) -> bool:
        """Whether a solve with A is solves with its parts.

        Args:
            operator: Linear operator A, N × N.

        Returns:
            ``True`` for a structured A made of square parts, and for a
            product of square parts or a scaled part (−K, say) that is not
            one large PSD system itself.
        """
        if structural_parts(operator) is None:
            return False
        if _has_structural_logdet(operator):
            return True
        return isinstance(
            operator, lx.ComposedLinearOperator | SCALED_OPERATORS
        ) and not lx.is_positive_semidefinite(operator)

    def _iterates(self, operator: lx.AbstractLinearOperator) -> bool:
        """Whether some part of A, at any depth, goes to CG.

        Args:
            operator: Linear operator A, N × N.

        Returns:
            ``True`` for a large PSD part with no structure of its own. One
            that already stores its N² entries is ``False``: inside a
            structured A it keeps its factorisation, which is exact and needs
            no more memory than that.
        """
        if self._takes_parts(operator):
            parts = structural_parts(operator)
            assert parts is not None
            return any(self._iterates(part) for part in parts)
        return (
            operator.in_size() > self.size_threshold
            and not _has_structural_logdet(operator)
            and lx.is_positive_semidefinite(operator)
            and not holds_full_matrix(operator)
        )
