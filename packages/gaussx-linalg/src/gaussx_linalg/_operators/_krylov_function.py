"""Lazy f(A) of a symmetric operator by Lanczos, applied to vectors.

A is a symmetric N × N operator with eigendecomposition A = Q diag(γ) Qᵀ and
f a real function defined on its spectrum, so f(A) = Q diag(f(γ)) Qᵀ. For a
vector v, m steps of Lanczos from v / ‖v‖ give an orthonormal basis V_m and
a tridiagonal T_m = V_mᵀ A V_m, and

    f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁,

with e₁ the first unit vector of length m and f(T_m) from a dense ``eigh``
of the m × m tridiagonal.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import matfree.decomp
import matfree.funm
from jaxtyping import Array, Float

from gaussx_linalg._einx import rearrange
from gaussx_linalg._operators._block_diag import _to_frozenset


_DEFAULT_ORDER = 50


class KrylovFunction(lx.AbstractLinearOperator):
    """f(A) of a symmetric A, applied to a vector by Lanczos.

        f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁,   A V_m ≈ V_m T_m

    What `gaussx_linalg.matrix_function` returns for a symmetric operator
    with no structure to use. Each `mv` costs m matvecs of A and O(N m²)
    for full reorthogonalisation; f(A) and A's eigenvectors are never
    formed. The approximation is exact for polynomials of degree below m,
    and its error is at most 2 ‖v‖₂ times the best uniform polynomial
    approximation of f of degree m − 1 on [γ_min, γ_max] (Musco, Musco and
    Sidford, 2018), so a smooth f (exp(−t γ) with moderate t ‖A‖) converges
    in tens of steps and one with a singularity near the spectrum (γ^(−ν)
    near 0) needs more. Gradients with respect to A's parameters and v flow
    through matfree's adjoint of the Lanczos iteration. `as_matrix` applies
    `mv` to the N unit vectors.

    Args:
        base: The symmetric operator A.
        fn: The function f, applied elementwise to eigenvalues; real-valued
            on the spectrum of A. Pass an `equinox.Module` when it carries
            traced parameters.
        lanczos_order: Lanczos order m, clamped to N; ``None`` gives
            min(N, 50), a default to raise for a rough f.
        tags: lineax tags. ``symmetric_tag`` is always added; add
            ``positive_semidefinite_tag`` when f ≥ 0 on the spectrum, which
            cannot be checked.

    Examples:
        exp(−A) of a symmetric matrix, against its eigendecomposition:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
        >>> A = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
        >>> F = gaussx_linalg.KrylovFunction(A, lambda g: jnp.exp(-g))
        >>> gamma, Q = jnp.linalg.eigh(matrix)
        >>> dense = Q @ jnp.diag(jnp.exp(-gamma)) @ Q.T
        >>> bool(jnp.allclose(F.as_matrix(), dense, atol=1e-5))
        True
    """

    base: lx.AbstractLinearOperator
    fn: Callable[[Array], Array]
    lanczos_order: int = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        base: lx.AbstractLinearOperator,
        fn: Callable[[Array], Array],
        *,
        lanczos_order: int | None = None,
        tags: object | frozenset[object] = frozenset(),
    ) -> None:
        size = base.in_size()
        order = _DEFAULT_ORDER if lanczos_order is None else lanczos_order
        if order < 1:
            raise ValueError(f"lanczos_order must be at least 1, got {order}.")
        self.base = base
        self.fn = fn
        self.lanczos_order = min(order, size)
        self.tags = _to_frozenset(tags) | {lx.symmetric_tag}

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        tridiag = matfree.decomp.tridiag_sym(
            self.lanczos_order, reortho="full", custom_vjp=True
        )
        # f(T_m) from a dense eigh of the m × m tridiagonal
        dense_fn = matfree.funm.dense_funm_sym_eigh(self.fn)
        apply = matfree.funm.funm_lanczos_sym(dense_fn, tridiag)

        def matvec(v: Array, operator: lx.AbstractLinearOperator) -> Array:
            return operator.mv(v)

        # f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁
        return apply(matvec, vector, self.base)

    def as_matrix(self) -> Float[Array, "N N"]:
        size = self.in_size()
        identity = jnp.eye(size, dtype=self.base.in_structure().dtype)
        # rows f(A) e_i, then transpose (f(A) is symmetric, so for clarity only)
        rows = jax.vmap(self.mv)(identity)
        return rearrange(rows, "i j -> j i")

    def transpose(self) -> KrylovFunction:
        # f(A)ᵀ = f(A) for a symmetric A
        return self

    def in_structure(self):
        return self.base.in_structure()

    def out_structure(self):
        return self.base.out_structure()


# ---------------------------------------------------------------------------
# lineax registrations
# ---------------------------------------------------------------------------

lx.is_symmetric.register(KrylovFunction)(lambda operator: True)
for _check, _tag in (
    (lx.is_positive_semidefinite, lx.positive_semidefinite_tag),
    (lx.is_negative_semidefinite, lx.negative_semidefinite_tag),
):
    _check.register(KrylovFunction)(lambda operator, tag=_tag: tag in operator.tags)
for _check in (
    lx.is_diagonal,
    lx.is_tridiagonal,
    lx.is_lower_triangular,
    lx.is_upper_triangular,
    lx.has_unit_diagonal,
):
    _check.register(KrylovFunction)(lambda operator: False)


__all__ = ["KrylovFunction"]
