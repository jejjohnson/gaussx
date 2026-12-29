"""Lazy f(A) of an operator by Lanczos or Arnoldi, applied to vectors.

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

An A that is not symmetric has no real eigendecomposition to apply f
through. With f given on small dense matrices (``dense_fn``), the same loop
without the symmetry gives A V_m ≈ V_m H_m with H_m upper Hessenberg, and
f(A) v ≈ V_m f(H_m) V_mᵀ v (`gaussx_linalg._primitives._arnoldi`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._operators._block_diag import _to_frozenset
from gaussx_linalg._primitives._arnoldi import (
    arnoldi_function_apply,
    change_norm,
    shorter_depth,
)
from gaussx_linalg._primitives._lanczos import lanczos_projection


_DEFAULT_ORDER = 50


class KrylovFunction(lx.AbstractLinearOperator):
    """f(A) applied to a vector by Lanczos, or by Arnoldi with ``dense_fn``.

        f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁,   A V_m ≈ V_m T_m

    What `gaussx_linalg.matrix_function` returns for a symmetric operator
    with no structure to use. Each `mv` costs m matvecs of A and O(N m²)
    for full reorthogonalisation; f(A) and A's eigenvectors are never
    formed. The approximation is exact for polynomials of degree below m,
    and its error is at most 2 ‖v‖₂ times the best uniform polynomial
    approximation of f of degree m − 1 on [γ_min, γ_max] (Musco, Musco and
    Sidford, 2018), so a smooth f (exp(−t γ) with moderate t ‖A‖) converges
    in tens of steps and one with a singularity near the spectrum (γ^(−ν)
    near 0) needs more. exp(−t A) needs about √(t γ_max) steps, so smoothing
    a field by diffusion for a hundred times longer takes ten times the
    steps; `gaussx_linalg.matrix_function_with_info` says whether m was
    enough. A start vector in an invariant subspace of A (the
    Krylov space stops growing) gives the exact f(A) v. Gradients with
    respect to A's parameters, v and the array leaves of ``fn`` flow through
    ordinary autodiff of the Lanczos loop, which stores the N × m basis at
    each of the m steps, and through a Daleckii-Krein rule for f(T_m), which
    stays finite when Ritz values coincide. The result is written as
    V_m f(T_m) V_mᵀ v, the same value as ‖v‖₂ V_m f(T_m) e₁ but with no
    ‖v‖, so its derivative is finite at v = 0. A parameter of f, held by an
    `equinox.Module` or closed over by a lambda, is differentiated too.
    `as_matrix` applies `mv` to the N unit vectors.

    With ``dense_fn``, A need not be symmetric: `mv` runs m Arnoldi steps and
    applies ``dense_fn`` to the upper Hessenberg projection H_m. ``fn`` is
    then not used. The derivative with respect to A, v and what ``dense_fn``
    holds is computed from Krylov spaces of A and Aᵀ, so it is right after a
    breakdown and stores N m numbers; there is no second derivative.

    Args:
        base: The operator A, symmetric unless ``dense_fn`` is given. Real.
        fn: The function f, applied elementwise to eigenvalues; real-valued
            on the spectrum of A. Pass an `equinox.Module` when it carries
            traced parameters.
        lanczos_order: Lanczos order m, clamped to N; ``None`` gives
            min(N, 50), a default to raise for a rough f.
        dense_fn: f of a small square matrix, analytic on the spectrum of
            A, such as ``jax.scipy.linalg.expm``. ``None`` applies ``fn`` by
            Lanczos.
        tags: lineax tags. ``symmetric_tag`` is always added on the Lanczos
            route, and with ``dense_fn`` when A is symmetric; add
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

        exp of a rotation's generator, which is not symmetric:

        >>> from jax.scipy.linalg import expm
        >>> G = lx.MatrixLinearOperator(jnp.array([[0.0, -1.0], [1.0, 0.0]]))
        >>> R = gaussx_linalg.KrylovFunction(G, jnp.exp, dense_fn=expm)
        >>> [round(float(x), 4) for x in R.mv(jnp.array([1.0, 0.0]))]
        [0.5403, 0.8415]
    """

    base: lx.AbstractLinearOperator
    fn: Callable[[Array], Array]
    dense_fn: Callable[[Array], Array] | None
    lanczos_order: int = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        base: lx.AbstractLinearOperator,
        fn: Callable[[Array], Array],
        *,
        lanczos_order: int | None = None,
        dense_fn: Callable[[Array], Array] | None = None,
        tags: object | frozenset[object] = frozenset(),
    ) -> None:
        size = base.in_size()
        order = _DEFAULT_ORDER if lanczos_order is None else lanczos_order
        if order < 1:
            raise ValueError(f"lanczos_order must be at least 1, got {order}.")
        if dense_fn is not None and jnp.issubdtype(
            base.in_structure().dtype, jnp.complexfloating
        ):
            raise ValueError("dense_fn needs a real operator, got a complex one.")
        self.base = base
        self.fn = fn
        self.dense_fn = dense_fn
        self.lanczos_order = min(order, size)
        self.tags = _to_frozenset(tags)
        if dense_fn is None or lx.is_symmetric(base):
            self.tags = self.tags | {lx.symmetric_tag}

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        return self._apply(vector, with_change=False)[0]

    def mv_with_change(
        self, vector: Float[Array, " N"]
    ) -> tuple[Float[Array, " N"], Float[Array, ""]]:
        """f(A) v and how much the last s ≈ m / 5 steps changed it.

            ‖f(H_m) V_mᵀ v − [f(H_m−s) V_m−sᵀ v; 0]‖₂

        H_m−s is the leading block of the projection, so the earlier answer
        costs one more small decomposition and no product with A.

        Args:
            vector: The vector v.

        Returns:
            Tuple ``(value, change)``; the change is 0 at m = N, where the
            answer is exact, and carries no derivative.
        """
        # at m = N the Krylov space is everything
        return self._apply(vector, with_change=self.lanczos_order < self.in_size())

    def _apply(
        self, vector: Float[Array, " N"], *, with_change: bool
    ) -> tuple[Float[Array, " N"], Float[Array, ""]]:
        """f(A) v, and the change over the last steps when asked for.

        Args:
            vector: The vector v.
            with_change: Whether to measure the change.

        Returns:
            Tuple ``(value, change)``.
        """
        order = self.lanczos_order
        if self.dense_fn is not None:
            # f(A) v ≈ V_m f(H_m) V_mᵀ v
            return arnoldi_function_apply(
                self.base.mv, self.dense_fn, vector, order, with_change=with_change
            )
        # V_m (N × m) with V_m e₁ = v / ‖v‖, and T_m = V_mᵀ A V_m; the key only
        # draws restart vectors after a breakdown, so a fixed one is fine
        basis, projection, _ = lanczos_projection(
            self.base.mv, vector, order, jr.key(0)
        )
        # V_mᵀ v = ‖v‖₂ e₁ (the other columns are orthogonal to v)
        projected = einsum(basis, vector, "n m, n -> m")

        def small(matrix: Array, coordinates: Array) -> Array:
            # f with every traced value it closes over (or holds) made an
            # explicit argument, so the custom JVP below differentiates them
            # too (a lambda, since closure_convert hashes f and a Module of
            # tracers is not hashable)
            converted, consts = jax.closure_convert(lambda x: self.fn(x), coordinates)
            return _symmetric_function_apply(
                converted, matrix, tuple(consts), coordinates
            )

        # f(T_m) V_mᵀ v
        coefficients = small(projection, projected)
        # f(A) v ≈ V_m f(T_m) V_mᵀ v = ‖v‖₂ V_m f(T_m) e₁
        value = einsum(basis, coefficients, "n m, m -> n")
        change = jnp.zeros((), value.dtype)
        if with_change:
            count = shorter_depth(order)
            earlier = None
            if count > 0:
                leading = jax.lax.stop_gradient(projection[:count, :count])
                earlier = small(leading, jax.lax.stop_gradient(projected[:count]))
            change = change_norm(coefficients, earlier)
        return value, change

    def as_matrix(self) -> Float[Array, "N N"]:
        size = self.in_size()
        identity = jnp.eye(size, dtype=self.base.in_structure().dtype)
        # rows (f(A) e_i)ᵀ, then transpose
        rows = jax.vmap(self.mv)(identity)
        return rearrange(rows, "i j -> j i")

    def transpose(self) -> KrylovFunction:
        if lx.symmetric_tag in self.tags:
            # f(A)ᵀ = f(A) for a symmetric A
            return self
        # f(A)ᵀ = f(Aᵀ)
        return KrylovFunction(
            self.base.transpose(),
            self.fn,
            lanczos_order=self.lanczos_order,
            dense_fn=self.dense_fn,
            tags=lx.transpose_tags(self.tags),
        )

    def in_structure(self):
        return self.base.in_structure()

    def out_structure(self):
        return self.base.out_structure()


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _symmetric_function_apply(
    fn: Callable[..., Array],
    matrix: Float[Array, "m m"],
    consts: tuple[Array, ...],
    rhs: Float[Array, " m"],
) -> Float[Array, " m"]:
    """f(T) b for a small symmetric T, with f's traced values explicit.

        T = S diag(θ) Sᵀ,   f(T) b = S diag(f(θ)) Sᵀ b

    Args:
        fn: f from ``jax.closure_convert``, called as ``fn(θ, *consts)``.
        matrix: The symmetric T (m × m).
        consts: The traced values f closes over.
        rhs: The vector b (m,).

    Returns:
        f(T) b (m,).
    """
    # T = S diag(θ) Sᵀ
    values, vectors = jnp.linalg.eigh(matrix)
    # Sᵀ b
    coordinates = einsum(vectors, rhs, "m k, m -> k")
    # S diag(f(θ)) Sᵀ b
    return einsum(vectors, fn(values, *consts) * coordinates, "m k, k -> m")


@_symmetric_function_apply.defjvp
def _symmetric_function_apply_jvp(
    fn: Callable[..., Array], primals: tuple, tangents: tuple
) -> tuple[Array, Array]:
    """Daleckii-Krein: d f(T)[E] = S (Φ ∘ (Sᵀ E S)) Sᵀ, finite for repeated θ.

        Φ_ij = (f(θ_i) − f(θ_j)) / (θ_i − θ_j),   or f′(θ_i) when θ_i = θ_j

    Differentiating ``eigh`` instead divides by θ_i − θ_j and gives NaN when
    two Ritz values coincide, although f(T) is smooth there. The tangent is
    linear in (E, the tangent of f's leaves, the tangent of b), so reverse
    mode transposes it.

    Args:
        fn: f from ``jax.closure_convert``, called as ``fn(θ, *consts)``.
        primals: ``(matrix, consts, rhs)``.
        tangents: Their tangents.

    Returns:
        Tuple ``(f(T) b, its tangent)``.
    """
    matrix, consts, rhs = primals
    matrix_dot, consts_dot, rhs_dot = tangents
    # T = S diag(θ) Sᵀ
    values, vectors = jnp.linalg.eigh(matrix)

    def apply(leaves: tuple[Array, ...]) -> Array:
        return fn(values, *leaves)

    def at(points: Array) -> Array:
        return fn(points, *consts)

    # f(θ) and its change with f's own parameters
    fn_values, fn_values_dot = jax.jvp(apply, (consts,), (consts_dot,))
    # f′(θ), elementwise
    _, slopes = jax.jvp(at, (values,), (jnp.ones_like(values),))
    # θ_i − θ_j, and which pairs count as one eigenvalue: |θ_i − θ_j| at most
    # √ε · max(|θ_i|, |θ_j|), relative to the pair, so small distinct values
    # keep their divided difference
    gaps = einx.subtract("i, j -> i j", values, values)
    sizes = jnp.abs(values)
    scale = einx.maximum("i, j -> i j", sizes, sizes)
    root_eps = jnp.sqrt(jnp.asarray(jnp.finfo(values.dtype).eps, values.dtype))
    close = jnp.abs(gaps) <= root_eps * scale
    # Φ_ij, the divided differences of f, with f′ on (near-)coincident pairs
    rises = einx.subtract("i, j -> i j", fn_values, fn_values)
    mean_slopes = einx.add("i, j -> i j", slopes, slopes) / 2
    safe_gaps = jnp.where(close, jnp.ones_like(gaps), gaps)
    divided = jnp.where(close, mean_slopes, rises / safe_gaps)
    # c = Sᵀ b
    coordinates = einsum(vectors, rhs, "m k, m -> k")
    # Sᵀ E S
    rotated = einsum(vectors, matrix_dot, vectors, "a i, a b, b j -> i j")
    # (Φ ∘ Sᵀ E S) c + df(θ) ∘ c + f(θ) ∘ Sᵀ ḃ
    inner = (
        einsum(divided * rotated, coordinates, "i j, j -> i")
        + fn_values_dot * coordinates
        + fn_values * einsum(vectors, rhs_dot, "m k, m -> k")
    )
    primal = einsum(vectors, fn_values * coordinates, "m k, k -> m")
    return primal, einsum(vectors, inner, "m k, k -> m")


# ---------------------------------------------------------------------------
# lineax registrations
# ---------------------------------------------------------------------------

lx.is_symmetric.register(KrylovFunction)(
    lambda operator: lx.symmetric_tag in operator.tags
)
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
