"""Permutation operator P, which reorders the entries of a vector."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int

from gaussx_linalg._operators._block_diag import _to_frozenset
from gaussx_linalg._tags import orthonormal_tag


class Permutation(lx.AbstractLinearOperator):
    """Reordering P of N entries, held as an index and never as a matrix.

        (P x)_n = x_i_n,   P_nm = 1[m = i_n],   P⁻¹ = Pᵀ

    i ∈ {0, …, N − 1}^N holds every position once. The matvec is one gather
    and the transpose one scatter, O(N) each. P carries ``orthonormal_tag``,
    so `gaussx_linalg.solve` applies Pᵀ, `gaussx_linalg.inv` returns it and
    `gaussx_linalg.logdet` is 0, without a factorisation.
    `gaussx_linalg.sandwich` forms P A Pᵀ, the matrix A with its rows and
    columns reordered.

    A repeated or missing position gives an operator that is not a
    permutation, and then a wrong ``solve``. The index may be traced, so this
    is **not** checked. The index is an integer array and gets no gradient.

    Args:
        index: The positions i, a permutation of 0, …, N − 1.
        dtype: Dtype of the vectors P acts on; the default float if ``None``.
        tags: Extra lineax tags, such as ``lineax.symmetric_tag`` for a swap.

    Raises:
        ValueError: If ``index`` is not a vector of integers.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> P = gaussx_linalg.Permutation(jnp.array([2, 0, 1]))
        >>> x = jnp.array([10.0, 20.0, 30.0])
        >>> P.mv(x).tolist()
        [30.0, 10.0, 20.0]
        >>> gaussx_linalg.solve(P, P.mv(x)).tolist()
        [10.0, 20.0, 30.0]
    """

    index: Int[Array, " N"]
    _dtype: str = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        index: Int[Array, " N"],
        *,
        dtype: object = None,
        tags: object | frozenset[object] = frozenset(),
    ) -> None:
        index = jnp.asarray(index)
        if index.ndim != 1 or not jnp.issubdtype(index.dtype, jnp.integer):
            raise ValueError(
                "Permutation needs a vector of integer positions, got shape "
                f"{index.shape} and dtype {index.dtype}."
            )
        self.index = index
        self._dtype = str(jnp.result_type(float if dtype is None else dtype))
        self.tags = _to_frozenset(tags) | {orthonormal_tag}

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        """Reorder a vector, (P x)_n = x_i_n.

        Args:
            vector: The vector x.

        Returns:
            P x.
        """
        # x_i_n
        return vector[self.index]

    def as_matrix(self) -> Float[Array, "N N"]:
        """Dense P, the identity with its rows reordered."""
        # P_nm = 1[m = i_n]
        return jnp.eye(self.index.shape[0], dtype=self._dtype)[self.index]

    def diagonal(self) -> Float[Array, " N"]:
        """Diagonal of P, 1 at the entries that stay in place.

        Returns:
            P_nn = 1[i_n = n].
        """
        positions = jnp.arange(self.index.shape[0], dtype=self.index.dtype)
        # 1[i_n = n]
        return (self.index == positions).astype(self._dtype)

    def with_dtype(self, dtype: object) -> Permutation:
        """The same permutation for vectors of another dtype.

        Args:
            dtype: The new dtype.

        Returns:
            P with ``dtype`` as its input and output dtype.
        """
        return Permutation(self.index, dtype=dtype, tags=self.tags)

    def transpose(self) -> Permutation:
        """Pᵀ = P⁻¹, the permutation that undoes P."""
        positions = jnp.arange(self.index.shape[0], dtype=self.index.dtype)
        # j_i_n = n
        inverse = jnp.zeros_like(self.index).at[self.index].set(positions)
        return Permutation(
            inverse, dtype=self._dtype, tags=lx.transpose_tags(self.tags)
        )

    def in_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (N,) and dtype of the input vector."""
        return jax.ShapeDtypeStruct(self.index.shape, jnp.dtype(self._dtype))

    def out_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (N,) and dtype of the output vector."""
        return self.in_structure()
