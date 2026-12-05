"""Lazy f(A) of a symmetric operator by Lanczos, applied to vectors.

A is a symmetric N × N operator with eigendecomposition A = Q diag(γ) Qᵀ and
f a real function defined on its spectrum, so f(A) = Q diag(f(γ)) Qᵀ. For a
vector v, m steps of Lanczos from v / ‖v‖ give an orthonormal basis V_m and
a tridiagonal T_m = V_mᵀ A V_m, and

    f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁,

with e₁ the first unit vector of length m and f(T_m) from a dense ``eigh``
of the m × m projection. The Lanczos loop is gaussx's own
(`gaussx_linalg._primitives._lanczos`), not matfree's ``tridiag_sym``: when
v lies in an invariant subspace of A (a unit vector on a disconnected graph,
a column of a block-diagonal matrix) the residual is exactly zero, and
``tridiag_sym`` divides by it and returns NaN. The own loop restarts from a
fresh orthogonal vector instead, and that block of T_m decouples from e₁.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._operators._block_diag import _to_frozenset
from gaussx_linalg._primitives._lanczos import lanczos_projection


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
    near 0) needs more. A start vector in an invariant subspace of A (the
    Krylov space stops growing) gives the exact f(A) v. Gradients with
    respect to A's parameters flow through ordinary autodiff of the Lanczos
    loop, which stores the N × m basis at each of the m steps. The result is
    written as V_m f(T_m) V_mᵀ v with the basis built from a constant copy
    of v, so it is linear in v and its derivative with respect to v is the
    projected V_m f(T_m) V_mᵀ (f(A) itself at m = N), finite at v = 0.
    `as_matrix` applies `mv` to the N unit vectors.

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
        # V_m (N × m) with V_m e₁ = v / ‖v‖, and T_m = V_mᵀ A V_m. The basis is
        # built from a constant copy of v, so the result below is linear in v
        # and its derivative is finite at v = 0; the key only draws restart
        # vectors after a breakdown, so a fixed one is fine
        basis, projection, _ = lanczos_projection(
            self.base.mv, jax.lax.stop_gradient(vector), self.lanczos_order, jr.key(0)
        )
        # T_m = S diag(θ) Sᵀ
        ritz_values, small_vectors = jnp.linalg.eigh(projection)
        # V_mᵀ v = ‖v‖₂ e₁ (the other columns are orthogonal to v)
        projected = einsum(basis, vector, "n m, n -> m")
        # f(T_m) V_mᵀ v = S diag(f(θ)) Sᵀ V_mᵀ v
        weights = self.fn(ritz_values) * einsum(small_vectors, projected, "m k, m -> k")
        coefficients = einsum(small_vectors, weights, "m k, k -> m")
        # f(A) v ≈ V_m f(T_m) V_mᵀ v = ‖v‖₂ V_m f(T_m) e₁
        return einsum(basis, coefficients, "n m, m -> n")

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
