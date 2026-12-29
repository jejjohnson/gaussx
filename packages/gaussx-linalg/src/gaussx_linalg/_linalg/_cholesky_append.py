"""Append rows to a Cholesky factor instead of factoring again.

For a covariance A of N readings with factor L, and n new readings with
cross-covariance C (n × N) and covariance D (n × n),

    [ A  Cᵀ ]   [ L  0 ] [ Lᵀ  Bᵀ ]
    [ C  D  ] = [ B  G ] [ 0   Gᵀ ],   B = C L⁻ᵀ,   G Gᵀ = D − B Bᵀ,

so the old factor stays and only the rows [B G] are new. D − B Bᵀ is the
covariance of the new readings given the old ones. The cost is O(N² n), where
a new factorisation takes O((N + n)³).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._linalg._safe_cholesky import relative_jitter, safe_cholesky
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._primitives._logdet import cholesky_logdet
from gaussx_linalg._primitives._solve import solve


def _new_rows(
    factor: Float[Array, "N N"],
    cross: Float[Array, "n N"],
    new: Float[Array, "n n"],
) -> tuple[Float[Array, "n N"], Float[Array, "n n"]]:
    """The rows [B G] that the new readings add to the factor.

        B = C L⁻ᵀ,   G Gᵀ = D − B Bᵀ

    Args:
        factor: The factor L of the old readings.
        cross: C, one row per new reading.
        new: D.

    Returns:
        B and the lower-triangular G. The jitter of G, when it needs one,
        follows the size of D: for a near-copy of an old reading D − B Bᵀ
        itself is of the size of the rounding error.
    """
    cross_t = rearrange(cross, "new old -> old new")
    # Bᵀ = L⁻¹ Cᵀ
    rows_t = jax.scipy.linalg.solve_triangular(factor, cross_t, lower=True)
    rows = rearrange(rows_t, "old new -> new old")
    # D − B Bᵀ
    remaining = symmetrize(new - einsum(rows, rows, "i k, j k -> i j"))
    first, largest = relative_jitter(jnp.diag(new))
    corner = safe_cholesky(
        lx.MatrixLinearOperator(remaining, lx.positive_semidefinite_tag),
        initial_jitter=first,
        max_jitter=largest,
    )
    return rows, corner


def cholesky_append(
    factor: Float[Array, "N N"],
    cross: Float[Array, "n N"],
    new: Float[Array, "n n"],
) -> Float[Array, "N+n N+n"]:
    """Cholesky factor of a covariance that grew by n readings.

        [ L  0 ]
        [ B  G ],   B = C L⁻ᵀ,   G Gᵀ = D − B Bᵀ

    Costs O(N² n) for N old readings. The result is a larger array, so under
    ``jit`` every new size compiles again; inside a loop use `PaddedCholesky`.

    Args:
        factor: Lower Cholesky factor L of the covariance A of the N readings
            so far.
        cross: Covariance C between the new readings (rows) and the old ones.
        new: Covariance D of the new readings, noise included.

    Returns:
        The lower factor of the covariance of all N + n readings. When a new
        reading nearly repeats an old one, the new corner gets the jitter of
        `safe_cholesky`.

    References:
        Rasmussen & Williams (2006), *Gaussian Processes for Machine
        Learning*, appendix A.4.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> A = jnp.array([[4.0, 2.0, 1.0], [2.0, 3.0, 0.5], [1.0, 0.5, 2.0]])
        >>> L = jnp.linalg.cholesky(A[:2, :2])
        >>> grown = gaussx_linalg.cholesky_append(L, A[2:, :2], A[2:, 2:])
        >>> bool(jnp.allclose(grown, jnp.linalg.cholesky(A), atol=1e-6))
        True
    """
    rows, corner = _new_rows(factor, cross, new)
    zeros = jnp.zeros((factor.shape[0], new.shape[0]), dtype=factor.dtype)
    return jnp.block([[factor, zeros], [rows, corner]])


class PaddedCholesky(eqx.Module):
    """A Cholesky factor with room for more readings, of a fixed array size.

        [ L  0 ]
        [ 0  I ]

    The first ``count`` rows hold the factor L of the readings so far, the
    others the identity. A solve with zeros in the unused entries therefore
    returns zeros there, and the unused rows add log 1 = 0 to the
    log-determinant. All sizes are static, so it works as the carry of a
    ``lax.scan``.

    `gaussx_infer.PredictionCache` takes it for predictions, with
    ``alpha=state.solve(y)`` and
    ``factor=lx.MatrixLinearOperator(state.factor, lx.lower_triangular_tag)``,
    for targets and cross-covariances that are zero beyond ``count``.

    Attributes:
        factor: The padded factor, capacity × capacity.
        count: Number of readings in it.
        overflowed: An append did not fit. It was left out, as is every
            append after it, since nothing can raise under ``jit``.

    Examples:
        Readings that arrive one at a time:

        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> A = jnp.array([[4.0, 2.0], [2.0, 3.0]])
        >>> state = gaussx_linalg.PaddedCholesky.create(capacity=3, dtype=A.dtype)
        >>> state = state.append(jnp.zeros((1, 3)), A[:1, :1])
        >>> state = state.append(jnp.array([[2.0, 0.0, 0.0]]), A[1:, 1:])
        >>> x = state.solve(jnp.array([1.0, 1.0, 0.0]))
        >>> bool(jnp.allclose(x[:2], jnp.linalg.solve(A, jnp.ones(2)), atol=1e-6))
        True
        >>> int(state.count), float(x[2]), bool(state.overflowed)
        (2, 0.0, False)
    """

    factor: Float[Array, "capacity capacity"]
    count: Int[Array, ""]
    overflowed: Bool[Array, ""]

    @classmethod
    def create(cls, capacity: int, dtype: DTypeLike | None = None) -> PaddedCholesky:
        """An empty factor.

        Args:
            capacity: Largest number of readings it can hold.
            dtype: Dtype of the factor; JAX's default float when ``None``.

        Returns:
            A `PaddedCholesky` with ``count`` 0.
        """
        return cls(
            factor=jnp.eye(capacity, dtype=dtype),
            count=jnp.zeros((), dtype=int),
            overflowed=jnp.zeros((), dtype=bool),
        )

    def append(
        self,
        cross: Float[Array, "n capacity"],
        new: Float[Array, "n n"],
    ) -> PaddedCholesky:
        """Add n readings, as `cholesky_append` does.

        Args:
            cross: Covariance C between the new readings (rows) and the
                stored ones. Entries beyond ``count`` are ignored.
            new: Covariance D of the new readings, noise included.

        Returns:
            The state with n more readings, or with ``overflowed`` set and
            nothing added when they do not fit.
        """
        capacity, size = self.factor.shape[0], new.shape[0]
        if size > capacity:
            msg = f"Cannot append {size} readings to a capacity of {capacity}."
            raise ValueError(msg)
        used = jnp.arange(capacity) < self.count
        rows, corner = _new_rows(self.factor, jnp.where(used, cross, 0.0), new)
        # [B G 0], with G on the diagonal
        rows = jax.lax.dynamic_update_slice(
            rows, corner, (jnp.zeros_like(self.count), self.count)
        )
        grown = jax.lax.dynamic_update_slice(
            self.factor, rows, (self.count, jnp.zeros_like(self.count))
        )
        overflowed = self.overflowed | (self.count + size > capacity)
        return PaddedCholesky(
            factor=jnp.where(overflowed, self.factor, grown),
            count=jnp.where(overflowed, self.count, self.count + size),
            overflowed=overflowed,
        )

    def solve(self, vector: Float[Array, " capacity"]) -> Float[Array, " capacity"]:
        """A⁻¹ b by two triangular solves.

        Args:
            vector: Right-hand side b, zero beyond ``count``.

        Returns:
            The solution, zero beyond ``count``.
        """
        lower = lx.MatrixLinearOperator(self.factor, lx.lower_triangular_tag)
        # A⁻¹ b = L⁻ᵀ L⁻¹ b
        return solve(lower.transpose(), solve(lower, vector))

    def logdet(self) -> Float[Array, ""]:
        """log det A of the stored readings.

        Returns:
            2 ∑ₙ log Lₙₙ.
        """
        return cholesky_logdet(self.factor)
