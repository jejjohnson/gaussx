"""Elementwise product A ∘ B of two operators, without forming either.

A ∈ ℝ^{M × N} is an operator with a fast product and B = R Sᵀ has rank at
most E, with columns r_e ∈ ℝ^M and s_e ∈ ℝ^N, e = 1, …, E. This is not
`gaussx_sketch.hadamard_transform`, the Walsh-Hadamard transform.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum
from gaussx_linalg._operators._block_diag import _resolve_dtype, _to_frozenset
from gaussx_linalg._operators._low_rank_update import inherited_tags


class HadamardProduct(lx.AbstractLinearOperator):
    """Elementwise product A ∘ (R Sᵀ) of an operator with a low-rank matrix.

        (A ∘ R Sᵀ) x = ∑_e r_e ∘ A (s_e ∘ x),   [A ∘ R Sᵀ]_mn = A_mn ∑_e R_me S_ne

    One matvec is E products with A, and nothing of size M × N is formed.
    The main use is a localised ensemble covariance ρ ∘ (R Rᵀ): the N × E
    anomalies R of an ensemble, and a taper ρ (a `gaussx_linalg.Kronecker` or
    `gaussx_linalg.Toeplitz`, say) that removes spurious long-range links.

    By Schur's product theorem A ∘ R Rᵀ is positive semidefinite when A is,
    and the tag follows. A ∘ R Rᵀ has no cheap factorisation: ``solve`` and
    ``logdet`` without a strategy are dense. Use `gaussx_linalg.CGSolver`,
    with `gaussx_linalg.add_jitter` for the noise.

    `gaussx_linalg.hadamard_product` takes two operators and picks the
    structure of the result. Not to be confused with the Walsh-Hadamard
    transform, `gaussx_sketch.hadamard_transform`.

    Args:
        operator: The operator A, M × N.
        root: The factor R, M × E.
        right_root: The factor S, N × E; ``None`` for S = R.
        tags: Extra lineax tags for the product.

    Raises:
        ValueError: If the factors do not match A in size, or each other in
            rank.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> psd = lx.positive_semidefinite_tag
        >>> taper = gaussx_linalg.Toeplitz(jnp.array([1.0, 0.5, 0.0]), tags=psd)
        >>> R = jnp.array([[1.0], [2.0], [3.0]])
        >>> P = gaussx_linalg.HadamardProduct(taper, R)
        >>> P.as_matrix().tolist()
        [[1.0, 1.0, 0.0], [1.0, 4.0, 3.0], [0.0, 3.0, 9.0]]
        >>> lx.is_positive_semidefinite(P)
        True
    """

    operator: lx.AbstractLinearOperator
    root: Float[Array, "M E"]
    right_root: Float[Array, "N E"] | None
    _dtype: str = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        operator: lx.AbstractLinearOperator,
        root: Float[Array, "M E"],
        right_root: Float[Array, "N E"] | None = None,
        *,
        tags: object | frozenset[object] = frozenset(),
    ) -> None:
        shape = (operator.out_size(), operator.in_size())
        right = root if right_root is None else right_root
        if (
            root.ndim != 2
            or right.ndim != 2
            or (root.shape[0], right.shape[0]) != shape
            or root.shape[1] != right.shape[1]
        ):
            raise ValueError(
                f"HadamardProduct with an operator of shape {shape} needs factors "
                f"({shape[0]}, E) and ({shape[1]}, E), got {root.shape} and "
                f"{right.shape}."
            )
        self.operator = operator
        self.root = root
        self.right_root = right_root
        self._dtype = str(
            jnp.result_type(_resolve_dtype(operator), root.dtype, right.dtype)
        )
        self.tags = _to_frozenset(tags)
        if right_root is None and not jnp.iscomplexobj(root):
            # Schur's product theorem, for a real R
            self.tags = self.tags | inherited_tags(operator)

    @property
    def right(self) -> Float[Array, "N E"]:
        """The factor S, which is R when no other was given."""
        return self.root if self.right_root is None else self.right_root

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " M"]:
        """Apply A ∘ R Sᵀ by E products with A.

        Args:
            vector: The vector x.

        Returns:
            ∑_e r_e ∘ A (s_e ∘ x).
        """
        # s_e ∘ x
        scaled = einsum(self.right, vector, "col e, col -> col e")
        # A (s_e ∘ x)
        products = jax.vmap(self.operator.mv, in_axes=1, out_axes=1)(scaled)
        # ∑_e r_e ∘ A (s_e ∘ x)
        return einsum(self.root, products, "row e, row e -> row")

    def low_rank_factor(self) -> Float[Array, "M N"]:
        """Dense low-rank factor B = R Sᵀ."""
        return einsum(self.root, self.right, "row e, col e -> row col")

    def low_rank_diagonal(self) -> Float[Array, " N"]:
        """Diagonal of the low-rank factor, B_nn = ∑_e R_ne S_ne."""
        return einsum(self.root, self.right, "n e, n e -> n")

    def as_matrix(self) -> Float[Array, "M N"]:
        """Dense A ∘ R Sᵀ, M × N."""
        # A ∘ R Sᵀ
        return self.operator.as_matrix() * self.low_rank_factor()

    def transpose(self) -> HadamardProduct:
        """(A ∘ R Sᵀ)ᵀ = Aᵀ ∘ S Rᵀ, still a `HadamardProduct`."""
        right_root = None if self.right_root is None else self.root
        return HadamardProduct(
            self.operator.T, self.right, right_root, tags=lx.transpose_tags(self.tags)
        )

    def in_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (N,) and dtype of the input vector."""
        return jax.ShapeDtypeStruct((self.operator.in_size(),), jnp.dtype(self._dtype))

    def out_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (M,) and dtype of the output vector."""
        return jax.ShapeDtypeStruct((self.operator.out_size(),), jnp.dtype(self._dtype))
