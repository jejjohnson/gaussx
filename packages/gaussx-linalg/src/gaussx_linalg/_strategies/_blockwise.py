"""One solver per block of a structured operator, chosen for each block.

An exact structural rule reduces A x = b to solves with its parts, and says
nothing about how a part is solved: a large matrix-free block still wants
conjugate gradients where a small dense one wants a factorisation.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators import BlockDiag, Kronecker
from gaussx_linalg._operators._sum_rules import fold_diagonal
from gaussx_linalg._operators._utils import split_scalar
from gaussx_linalg._strategies._base import (
    AbstractSolverStrategy,
    _default_tolerances,
    _SolveStats,
)
from gaussx_linalg._strategies._dense import DenseSolver


if TYPE_CHECKING:
    from gaussx_linalg._strategies._auto import AutoSolver


# c B, B / c and −B
SCALED_OPERATORS = lx.MulLinearOperator | lx.DivLinearOperator | lx.NegLinearOperator


def structural_parts(
    operator: lx.AbstractLinearOperator,
) -> tuple[lx.AbstractLinearOperator, ...] | None:
    """The square parts whose solves give A⁻¹ b, for an A made of some.

    Args:
        operator: The operator A.

    Returns:
        The blocks, the factors, or what a scaling or a sum with a diagonal
        folds into; ``None`` for an A that is one part.
    """
    if isinstance(operator, BlockDiag | Kronecker):
        parts = tuple(operator.operators)
    elif isinstance(operator, SCALED_OPERATORS):
        parts = (split_scalar(operator)[1],)
    elif isinstance(operator, lx.TaggedLinearOperator):
        parts = (_with_definite_blocks(operator),)
    elif isinstance(operator, lx.ComposedLinearOperator):
        parts = (operator.operator1, operator.operator2)
    elif isinstance(operator, lx.AddLinearOperator):
        folded = fold_diagonal(operator)
        parts = None if folded is None else (folded,)
    else:
        parts = None
    if parts is None or any(part.in_size() != part.out_size() for part in parts):
        return None
    return parts


def _with_definite_blocks(
    operator: lx.TaggedLinearOperator,
) -> lx.AbstractLinearOperator:
    """What a tag wraps, with a PSD tag handed on to the blocks.

    A sum of a `BlockDiag` and a diagonal folds into blocks that are not
    known to be definite one by one, but the diagonal blocks of a PSD matrix
    are PSD.

    Args:
        operator: The tagged operator.

    Returns:
        The operator inside, its blocks tagged where the whole is PSD.
    """
    inner = operator.operator
    if not lx.is_positive_semidefinite(operator):
        return inner
    if isinstance(inner, lx.AddLinearOperator):
        folded = fold_diagonal(inner)
        inner = inner if folded is None else folded
    if not isinstance(inner, BlockDiag):
        return inner
    psd = lx.positive_semidefinite_tag
    return BlockDiag(*(lx.TaggedLinearOperator(part, psd) for part in inner.operators))


class BlockwiseSolver(AbstractSolverStrategy):
    """The strategy of ``leaf`` on every part of a structured operator.

        blockdiag(A_1, …, A_B)⁻¹ b = (A_1⁻¹ b_1, …, A_B⁻¹ b_B)
        (A_1 ⊗ A_2)⁻¹ vec(X)       = vec(A_1⁻¹ X A_2⁻ᵀ)

    Attributes:
        leaf: The `AutoSolver` that gets each part it would iterate on, and
            comes back here for a part that is itself structured. The other
            parts go to `DenseSolver`.
    """

    leaf: AutoSolver

    def _solver_for(self, part: lx.AbstractLinearOperator) -> AbstractSolverStrategy:
        """The strategy of one part.

        Args:
            part: A block or factor.

        Returns:
            ``leaf`` where it iterates, `DenseSolver` elsewhere.
        """
        return self.leaf if self.leaf._iterates(part) else DenseSolver()

    def solve(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
    ) -> Float[Array, " n"]:
        """Solve A x = b, part by part.

            x = A⁻¹ b

        Args:
            operator: Structured operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            Solution x, of length N.
        """
        return self._solve_with_stats(operator, vector).value

    def _solve_with_stats(
        self,
        operator: lx.AbstractLinearOperator,
        vector: Float[Array, " n"],
        initial_guess: Float[Array, " n"] | None = None,
    ) -> _SolveStats:
        """`solve`, with the most steps any part took and whether all converged.

        Each part meets its tolerance for its own right-hand side. In a
        product of parts the next solve multiplies that error by up to its
        condition number, so the residual of A itself is solved for once more:

            x ← x + A⁻¹ (b − A x)

        Args:
            operator: Structured operator A, N × N.
            vector: Right-hand side b, of length N.
            initial_guess: Not used.

        Returns:
            The solution and how the solves ended.
        """
        del initial_guess
        first = self._sweep(operator, vector)
        if not isinstance(operator, Kronecker | lx.ComposedLinearOperator):
            return first
        # b − A x
        residual = vector - operator.mv(first.value)
        second = self._sweep(operator, residual)
        return first._replace(
            value=first.value + second.value,
            num_steps=first.num_steps + second.num_steps,
            success=first.success & second.success,
        )

    def _sweep(
        self, operator: lx.AbstractLinearOperator, vector: Float[Array, " n"]
    ) -> _SolveStats:
        """One pass over the parts.

        Args:
            operator: Structured operator A, N × N.
            vector: Right-hand side b, of length N.

        Returns:
            The solution and how the solves ended.
        """

        def solve(part, rhs):
            return self._solver_for(part)._solve_with_stats(part, rhs)

        all_stats: list[_SolveStats] = []
        if isinstance(operator, BlockDiag):
            pieces, start = [], 0
            for block in operator.operators:
                # A_b⁻¹ b_b
                stats = solve(block, vector[start : start + block.in_size()])
                start += block.in_size()
                pieces.append(stats.value)
                all_stats.append(stats)
            value = jnp.concatenate(pieces)
        elif isinstance(operator, Kronecker):
            value = vector
            for factor in reversed(operator.operators):
                # one solve along axis d for every other index, axis d moved
                # to the front, as in `gaussx_linalg.solve`
                rows = rearrange(value, "(rest col) -> rest col", col=factor.in_size())
                solve_row = functools.partial(_value_and_ending, solve, factor)
                stats = jax.vmap(solve_row)(rows)
                value = rearrange(stats[0], "rest col -> (col rest)")
                rtol, atol = _default_tolerances(factor, vector)
                all_stats.append(
                    _SolveStats(value, jnp.max(stats[1]), jnp.all(stats[2]), rtol, atol)
                )
        else:
            parts = structural_parts(operator)
            assert parts is not None
            value = vector
            for part in parts:
                # (A_1 A_2)⁻¹ b = A_2⁻¹ (A_1⁻¹ b)
                all_stats.append(solve(part, value))
                value = all_stats[-1].value
            value = value / split_scalar(operator)[0]
        steps = jnp.max(jnp.stack([stats.num_steps for stats in all_stats]))
        converged = jnp.all(jnp.stack([stats.success for stats in all_stats]))
        rtol, atol = _default_tolerances(operator, vector)
        return _SolveStats(value, steps, converged, rtol, atol)

    def _part_logdet(
        self, part: lx.AbstractLinearOperator, key: jax.Array, weight: int
    ) -> Float[Array, ""]:
        """log |det A_d|, averaged over more probes where it counts often.

        Args:
            part: The part A_d.
            key: PRNG key.
            weight: How often it enters the sum, N / N_d.

        Returns:
            The value, exact for a part that is factored.
        """
        solver = self._solver_for(part)
        if weight == 1 or isinstance(solver, DenseSolver):
            return solver.logdet(part, key=key)
        estimates = [
            solver.logdet(part, key=one) for one in jr.split(key, min(weight, 4))
        ]
        return jnp.mean(jnp.stack(estimates))

    def logdet(
        self,
        operator: lx.AbstractLinearOperator,
        *,
        key: jax.Array | None = None,
    ) -> Float[Array, ""]:
        """Compute log |det A| from the parts, each with a key of its own.

            log |det blockdiag(A_1, …)| = ∑_b log |det A_b|
            log |det(A_1 ⊗ … ⊗ A_D)|    = ∑_d (N / N_d) log |det A_d|

        The error of a stochastic estimate for a factor A_d is multiplied by
        N / N_d too, so such a factor gets four times the probes, which
        halves it.

        Args:
            operator: Structured operator A, N × N.
            key: PRNG key for the parts with a stochastic estimate; ``None`` is
                a fixed one.

        Returns:
            Scalar log |det A|.
        """
        parts = structural_parts(operator)
        assert parts is not None
        size, dtype = operator.in_size(), operator.in_structure().dtype
        # split without a key too: equal probes in every block would add their
        # errors up instead of averaging them
        keys = jr.split(jr.key(0) if key is None else key, len(parts))
        total = size * jnp.log(jnp.abs(jnp.asarray(split_scalar(operator)[0], dtype)))
        for part, part_key in zip(parts, keys, strict=True):
            weight = size // part.in_size() if isinstance(operator, Kronecker) else 1
            total = total + weight * self._part_logdet(part, part_key, weight)
        return total


def _value_and_ending(solve, factor, row) -> tuple[Array, Array, Array]:
    """One solve, as arrays that `jax.vmap` can stack.

    Args:
        solve: The solve with stats.
        factor: The factor A_d.
        row: The right-hand side.

    Returns:
        The solution, the number of steps and whether it converged.
    """
    stats = solve(factor, row)
    return stats.value, stats.num_steps, stats.success
