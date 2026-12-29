"""Operators placed under each other, H = [H_1; H_2; …], and the transpose.

H_i ∈ ℝ^{M_i × N} for i = 1, …, I, so H has M = ∑_i M_i rows.
"""

from __future__ import annotations

import functools as ft
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._operators._block_diag import _resolve_dtype, _to_frozenset


class VStack(lx.AbstractLinearOperator):
    """Operators under each other, H = [H_1; H_2; …; H_I].

        H x = [H_1 x; …; H_I x],   Hᵀ u = ∑_i H_iᵀ u_i

    The observation operator of several instruments that see one state x: each
    part keeps its own structure, and H costs the sum of the parts. With
    independent errors, Σ_ε = blockdiag(Σ_1, …, Σ_I) is a
    `gaussx_linalg.BlockDiag`.

    Operators side by side are the transpose of a stack:
    [A B] = ``VStack(A.T, B.T).T``.

    Args:
        *operators: The parts H_i, M_i × N, with the same number of columns.
        tags: Lineax tags for H.

    Raises:
        ValueError: If there is no part, or the parts differ in their number
            of columns.

    Examples:
        Two point observations and a mean of a state of three entries:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> points = lx.MatrixLinearOperator(jnp.eye(3)[:2])
        >>> mean = lx.MatrixLinearOperator(jnp.full((1, 3), 0.25))
        >>> H = gaussx_linalg.VStack(points, mean)
        >>> H.mv(jnp.array([1.0, 2.0, 5.0])).tolist()
        [1.0, 2.0, 2.0]
        >>> H.T.mv(jnp.array([0.0, 1.0, 4.0])).tolist()
        [1.0, 2.0, 1.0]
    """

    operators: tuple[lx.AbstractLinearOperator, ...]
    _dtype: str = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        *operators: lx.AbstractLinearOperator,
        tags: object | frozenset[object] = frozenset(),
    ) -> None:
        if not operators:
            raise ValueError("VStack needs at least one operator.")
        sizes = [operator.in_size() for operator in operators]
        if len(set(sizes)) != 1:
            raise ValueError(
                f"VStack needs operators with one number of columns, got {sizes}."
            )
        self.operators = operators
        self._dtype = _resolve_dtype(*operators)
        self.tags = _to_frozenset(tags)

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " M"]:
        """Apply every part to the same vector, H x = [H_1 x; …; H_I x].

        Args:
            vector: The vector x.

        Returns:
            The stacked products.
        """
        return jnp.concatenate([part.mv(vector) for part in self.operators])

    def as_matrix(self) -> Float[Array, "M N"]:
        """Dense H, the parts' matrices under each other."""
        return jnp.concatenate([part.as_matrix() for part in self.operators])

    def transpose(self) -> _VStackTranspose:
        """Hᵀ = [H_1ᵀ H_2ᵀ …], whose own transpose is a `VStack` again."""
        return _VStackTranspose(self)

    def in_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (N,) and dtype of the input vector."""
        size = self.operators[0].in_size()
        return jax.ShapeDtypeStruct((size,), jnp.dtype(self._dtype))

    def out_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (M,) and dtype of the output vector."""
        size = sum(part.out_size() for part in self.operators)
        return jax.ShapeDtypeStruct((size,), jnp.dtype(self._dtype))


class _VStackTranspose(lx.AbstractLinearOperator):
    """The transpose Hᵀ = [H_1ᵀ H_2ᵀ …] of a `VStack`.

    Args:
        stack: The stack H.
    """

    stack: VStack
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(self, stack: VStack) -> None:
        self.stack = stack
        self.tags = lx.transpose_tags(stack.tags)

    def mv(self, vector: Float[Array, " M"]) -> Float[Array, " N"]:
        """Add up the parts' contributions, Hᵀ u = ∑_i H_iᵀ u_i.

        Args:
            vector: The vector u, whose segments are the u_i.

        Returns:
            Hᵀ u.
        """
        parts = self.stack.operators
        bounds = itertools.accumulate(part.out_size() for part in parts)
        # u = [u_1; …; u_I]
        segments = jnp.split(vector, list(bounds)[:-1])
        # ∑_i H_iᵀ u_i
        return ft.reduce(
            jnp.add,
            (part.T.mv(u) for part, u in zip(parts, segments, strict=True)),
        )

    def as_matrix(self) -> Float[Array, "N M"]:
        """Dense Hᵀ."""
        return self.stack.as_matrix().T

    def transpose(self) -> VStack:
        """(Hᵀ)ᵀ = H."""
        return self.stack

    def in_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (M,) and dtype of the input vector."""
        return self.stack.out_structure()

    def out_structure(self) -> jax.ShapeDtypeStruct:
        """Shape (N,) and dtype of the output vector."""
        return self.stack.in_structure()
