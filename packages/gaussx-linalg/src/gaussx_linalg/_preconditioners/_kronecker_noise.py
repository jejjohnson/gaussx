"""Preconditioner from the closed form of a full grid with even noise."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, ArrayLike, Bool, Float, Int

from gaussx_linalg._operators import Kronecker
from gaussx_linalg._operators._factored_eigen import FactoredEigen, kronecker_eigen
from gaussx_linalg._preconditioners._base import AbstractPreconditioner


class KroneckerNoisePreconditioner(AbstractPreconditioner):
    """The inverse for a full grid with one noise variance, as a preconditioner.

        A = S (K_1 ⊗ … ⊗ K_D) Sᵀ + diag(d)
        M⁻¹ = S (K_1 ⊗ … ⊗ K_D + d̄ I)⁻¹ Sᵀ
            = S (Q_1 ⊗ … ⊗ Q_D) (Γ + d̄ I)⁻¹ (Q_1 ⊗ … ⊗ Q_D)ᵀ Sᵀ

    with K_a = Q_a Γ_a Q_aᵀ, Γ the products of the eigenvalues, S the
    selection of the observed cells (the identity on a full grid) and d̄ the
    median of the noise variances d. Over two decades of variances their mean
    and geometric mean take as many steps, within 3 %; the median also holds
    when some cells carry a huge variance to mark them as missing. One
    eigendecomposition per axis builds it, and one application costs as much
    as two products with K. A satellite level-3 grid with an error estimate
    per pixel, or with a few pixels under cloud, is such a system.

    - **Uneven noise, no holes.** The eigenvalues of M⁻¹ A are between
      min d / d̄ and max d / d̄, so the number of CG steps depends on the
      spread of the noise and not on the size of the grid.
    - **Holes.** M⁻¹ is exact with none and gets worse with their share: on a
      40 × 50 grid it saves four steps of five with 5 % missing, and half of
      them with 30 %.

    P itself is not known in closed form with holes, so ``supports_slq`` is
    ``False``.

    Build it with `from_operator`.

    Attributes:
        eigen: The eigenvectors Q_a, one per axis, and Γ + d̄ on the grid.
        cells: The observed cells' indices, or ``None`` for all.

    References:
        - Rakitsch, B., Lippert, C., Borgwardt, K., & Stegle, O. (2013). It is
          all in the noise: Efficient multi-task Gaussian process inference
          with structured residuals. NeurIPS 26.

    Examples:
        A 3 × 4 grid whose noise differs between the cells:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> psd = lx.positive_semidefinite_tag
        >>> rows = lx.MatrixLinearOperator(0.5 * jnp.eye(3) + 0.5, psd)
        >>> cols = lx.MatrixLinearOperator(0.2 * jnp.eye(4) + 0.8, psd)
        >>> K = gaussx_linalg.Kronecker(rows, cols)
        >>> noise = jnp.linspace(0.1, 0.3, 12)
        >>> A = lx.TaggedLinearOperator(K + lx.DiagonalLinearOperator(noise), psd)
        >>> preconditioner = gaussx_linalg.KroneckerNoisePreconditioner.from_operator(
        ...     K, noise
        ... )
        >>> solver = gaussx_linalg.CGSolver(preconditioner=preconditioner)
        >>> x = solver.solve(A, jnp.ones(12))
        >>> bool(jnp.allclose(A.mv(x), jnp.ones(12), atol=1e-2))
        True

        With even noise and no holes it is the inverse:

        >>> even = gaussx_linalg.KroneckerNoisePreconditioner.from_operator(
        ...     K, jnp.full(12, 0.1)
        ... )
        >>> x = even(jnp.ones(12))
        >>> bool(jnp.allclose(K.mv(x) + 0.1 * x, jnp.ones(12), atol=1e-4))
        True
    """

    eigen: FactoredEigen
    cells: Int[Array, " M"] | None = None

    @classmethod
    def from_operator(
        cls,
        operator: Kronecker,
        noise: Float[ArrayLike, " M"] | Float[ArrayLike, ""],
        mask: Bool[Array, " N"] | None = None,
    ) -> KroneckerNoisePreconditioner:
        """Decompose the factors once and store the inverse.

        Args:
            operator: The kernel part on the whole grid, K_1 ⊗ … ⊗ K_D with
                symmetric positive semi-definite factors.
            noise: The noise variances d > 0, one per observed cell (which
                also says how many there are, so ``mask`` may be traced).
            mask: The observed cells of the grid in the order of ``operator``,
                N entries, or ``None`` for all.

        Returns:
            The preconditioner for `K + diag(noise)` on the observed cells.

        Raises:
            ValueError: If the sizes do not match, or a mask comes with a
                scalar ``noise``.
        """
        dtype = operator.in_structure().dtype
        noise = jnp.asarray(noise, dtype)
        size = operator.in_size()
        if mask is not None and (mask.shape != (size,) or noise.ndim != 1):
            raise ValueError(
                f"KroneckerNoisePreconditioner needs a mask of the {size} cells and "
                f"one noise variance per observed cell; got shapes {mask.shape} "
                f"and {noise.shape}."
            )
        if mask is None and noise.shape not in ((), (size,)):
            raise ValueError(
                f"noise has shape {noise.shape} for {size} cells; pass the mask of "
                "the observed ones."
            )
        factors = (
            factor
            if lx.is_symmetric(factor)
            else lx.TaggedLinearOperator(factor, lx.symmetric_tag)
            for factor in operator.operators
        )
        # K_1 ⊗ … ⊗ K_D = Q Γ Qᵀ
        eigen = kronecker_eigen(*factors)
        assert eigen is not None
        # Γ + d̄, where rounding makes a small eigenvalue negative
        values = jnp.maximum(eigen.eigenvalues, 0) + jnp.median(noise)
        eigen = FactoredEigen(eigen.bases, values)
        cells = None if mask is None else jnp.nonzero(mask, size=noise.shape[0])[0]
        return cls(eigen, cells)

    def as_operator(
        self, operator: lx.AbstractLinearOperator | None = None
    ) -> lx.AbstractLinearOperator:
        """Return M⁻¹ as a PSD operator.

            M⁻¹ v = S Q (Γ + d̄ I)⁻¹ Qᵀ Sᵀ v

        Args:
            operator: Not used; everything is stored.

        Returns:
            The matrix-free M⁻¹, tagged positive semidefinite.
        """
        del operator
        size = self.eigen.eigenvalues.size
        observed = size if self.cells is None else self.cells.shape[0]

        def matvec(vector: Float[Array, " M"]) -> Float[Array, " M"]:
            if self.cells is not None:
                # Sᵀ v, zero in the holes
                vector = jnp.zeros(size, vector.dtype).at[self.cells].set(vector)
            # Q (Γ + d̄)⁻¹ Qᵀ
            filled = self.eigen.solve(vector)
            return filled if self.cells is None else filled[self.cells]

        structure = jax.ShapeDtypeStruct((observed,), self.eigen.eigenvalues.dtype)
        return lx.FunctionLinearOperator(
            matvec, structure, lx.positive_semidefinite_tag
        )
