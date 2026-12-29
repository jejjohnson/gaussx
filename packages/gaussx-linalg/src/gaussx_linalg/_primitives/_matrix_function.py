"""f(A) of an operator: by structure where A has one, else by a Krylov space.

A is a symmetric N × N operator with eigendecomposition A = Q diag(γ) Qᵀ and
f a real function defined on its spectrum, so

    f(A) = Q diag(f(γ)) Qᵀ.

A diagonal A gives diag(f(d)), a block-diagonal A gives f of each block, an
A with a factored eigenbasis (a Kronecker sum or product, a diagonalised
operator) gives a `SpectralFunction`, and any other symmetric A gives a
`KrylovFunction` that applies f(A) to vectors by Lanczos. An A that is not
symmetric needs f on small dense matrices, ``dense_fn``, and Arnoldi.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_linalg._operators._block_diag import BlockDiag, _to_frozenset
from gaussx_linalg._operators._diagonalised import DiagonalizedOperator
from gaussx_linalg._operators._factored_eigen import factored_eigen
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._kronecker_sum import KroneckerSum
from gaussx_linalg._operators._krylov_function import KrylovFunction
from gaussx_linalg._operators._spectral_function import SpectralFunction


_FACTORED = KroneckerSum | Kronecker | DiagonalizedOperator | SpectralFunction
_STRUCTURED = (
    lx.IdentityLinearOperator | lx.DiagonalLinearOperator | BlockDiag | _FACTORED
)


def matrix_function(
    fn: Callable[[Array], Array],
    operator: lx.AbstractLinearOperator,
    *,
    lanczos_order: int | None = None,
    dense_fn: Callable[[Array], Array] | None = None,
    tags: object | frozenset[object] = frozenset(),
) -> lx.AbstractLinearOperator:
    """Lazy f(A) of an operator, applied to vectors.

        f(A) = Q diag(f(γ)) Qᵀ,   A = Q diag(γ) Qᵀ

    Dispatches on the structure of A, in this order:

    1. a diagonal (or identity) A gives ``lx.DiagonalLinearOperator(f(d))``;
    2. a `gaussx_linalg.BlockDiag` gives the `BlockDiag` of f of each block;
    3. a symmetric A with a factored eigenbasis (a
       `gaussx_linalg.KroneckerSum`, a `gaussx_linalg.Kronecker` of square
       factors, a `gaussx_linalg.DiagonalizedOperator` or a
       `gaussx_linalg.SpectralFunction`) gives a `SpectralFunction`, whose
       factors are eigendecomposed one at a time;
    4. any other symmetric A gives a `gaussx_linalg.KrylovFunction`, which
       applies f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁ with m Lanczos steps and never
       forms f(A) or A's eigenvectors;
    5. with ``dense_fn``, an A that has none of the structures above, or that
       is not symmetric, gives a `gaussx_linalg.KrylovFunction` that applies
       V_m f(H_m) V_mᵀ v with m Arnoldi steps.

    A ``lx.TaggedLinearOperator`` around a structured operator is unwrapped
    first, and a ``symmetric_tag`` on it still counts for the operator and
    blocks inside. `gaussx_linalg.sqrt` with ``lanczos_order`` computes the same
    Lanczos approximation for f = √·.

    Args:
        fn: The function f, applied elementwise to eigenvalues; real-valued
            on the spectrum of A. Pass an `equinox.Module` when it carries
            traced parameters.
        operator: The symmetric operator A.
        lanczos_order: Lanczos order m on the Krylov route (step 4), clamped
            to N; ``None`` gives min(N, 50). Ignored on the structured
            routes, and passed to each block of a `BlockDiag`.
        dense_fn: The same f on a small square matrix, such as
            ``jax.scipy.linalg.expm`` for ``jnp.exp``; it must be analytic on
            the spectrum of A. Needed when A is not symmetric, whose
            eigenvalues do not determine f(A).
        tags: lineax tags of f(A), such as ``positive_semidefinite_tag`` when
            f ≥ 0 on the spectrum, which cannot be checked.

    Returns:
        The lazy operator f(A).

    Raises:
        ValueError: If A is not symmetric (``lx.is_symmetric`` is false), so
            it has no real eigendecomposition to apply f through, and
            ``dense_fn`` is not given.

    Examples:
        The heat kernel exp(−t L) of a path-graph Laplacian, applied to one
        unit vector without an ``eigh``:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> n = 8
        >>> main = jnp.r_[1.0, 2.0 * jnp.ones(n - 2), 1.0]
        >>> off = jnp.diag(jnp.ones(n - 1), 1)
        >>> L = jnp.diag(main) - off - off.T
        >>> laplacian = lx.MatrixLinearOperator(L, lx.symmetric_tag)
        >>> heat_kernel = lambda g: jnp.exp(-0.5 * g)
        >>> heat = gaussx_linalg.matrix_function(heat_kernel, laplacian)
        >>> type(heat).__name__
        'KrylovFunction'
        >>> gamma, Q = jnp.linalg.eigh(L)
        >>> dense = Q @ jnp.diag(jnp.exp(-0.5 * gamma)) @ Q.T
        >>> e0 = jnp.zeros(n).at[0].set(1.0)
        >>> bool(jnp.allclose(heat.mv(e0), dense[:, 0], atol=1e-5))
        True

        A diagonal operator stays diagonal:

        >>> D = lx.DiagonalLinearOperator(jnp.array([1.0, 4.0]))
        >>> root = gaussx_linalg.matrix_function(jnp.sqrt, D)
        >>> type(root).__name__, root.diagonal.tolist()
        ('DiagonalLinearOperator', [1.0, 2.0])
    """
    return _dispatch(
        fn,
        operator,
        lanczos_order,
        dense_fn,
        _to_frozenset(tags),
        lx.is_symmetric(operator),
    )


class MatrixFunctionInfo(NamedTuple):
    """How good a value of `matrix_function_with_info` is.

    Attributes:
        error: Estimated relative error ‖value − f(A) b‖ / ‖value‖: how much
            the last fifth of the Krylov steps changed the value. It is 0
            when the value came exactly from A's structure.
        converged: ``error`` ≤ ``rtol``. It speaks of the value. The gradient
            of a loss with cotangent w also needs f(Aᵀ) w; check that one by
            the same call on ``A.T`` and w.

    Examples:
        >>> import gaussx_linalg
        >>> gaussx_linalg.MatrixFunctionInfo._fields
        ('error', 'converged')
    """

    error: Float[Array, ""]
    converged: Bool[Array, ""]


def matrix_function_with_info(
    fn: Callable[[Array], Array],
    operator: lx.AbstractLinearOperator,
    vector: Float[Array, " N"],
    *,
    lanczos_order: int | None = None,
    dense_fn: Callable[[Array], Array] | None = None,
    rtol: float | None = None,
) -> tuple[Float[Array, " N"], MatrixFunctionInfo]:
    """f(A) b and an estimate of its error.

        y_J = ‖b‖ Q_J f(T_J) e₁,   error ≈ ‖y_J − y_J−s‖ / ‖y_J‖,   s ≈ J / 5

    The value is that of ``matrix_function(fn, operator).mv(vector)``. T_J−s
    is the leading block of T_J, so the answer s steps earlier takes one more
    small decomposition and no product with A.

    The error is an *estimate*, not a bound (Saad, 1992,
    https://doi.org/10.1137/0729014). It is the error at step J − s, so it is
    usually too large, and much too large for exp once its error falls fast.
    It is too small when nothing changes for a while: a
    spectrum with a far outlier, or a function that is nonzero only where no
    Ritz value has arrived yet.

    Args:
        fn: The function f, as in `matrix_function`.
        operator: The operator A.
        vector: The vector b.
        lanczos_order: Number of steps J, clamped to N; ``None`` gives
            min(N, 50).
        dense_fn: f of a small square matrix, for an A that is not symmetric.
        rtol: Largest error that counts as converged; ``None`` gives √ε of
            the dtype (1.5e-8 in float64, 3.5e-4 in float32).

    Returns:
        Tuple ``(value, info)`` holding f(A) b and a `MatrixFunctionInfo`,
        which carries no derivative.

    Raises:
        ValueError: As `matrix_function`.

    Examples:
        Diffusion along a line of 200 points: 50 steps are enough for a
        short time t = 1 and not for t = 10,000, which needs about
        √(t γ_max) = 200:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> main = 2.0 * jnp.ones(200).at[jnp.array([0, -1])].set(0.5)
        >>> off = -jnp.ones(199)
        >>> L = lx.TridiagonalLinearOperator(main, off, off)
        >>> L = lx.TaggedLinearOperator(L, lx.symmetric_tag)
        >>> b = jnp.sin(jnp.arange(200.0) ** 2)
        >>> for t in (1.0, 1e4):
        ...     smooth, info = gaussx_linalg.matrix_function_with_info(
        ...         lambda g: jnp.exp(-t * g), L, b
        ...     )
        ...     print(bool(info.converged))
        True
        False
    """
    lazy = matrix_function(fn, operator, lanczos_order=lanczos_order, dense_fn=dense_fn)
    value, change = _apply_with_change(lazy, vector)
    dtype = value.dtype
    tolerance = jnp.sqrt(jnp.finfo(dtype).eps) if rtol is None else rtol
    # ‖y_J‖, only as a scale
    size = jnp.linalg.norm(jax.lax.stop_gradient(value))
    smallest = jnp.finfo(dtype).tiny
    # 0 / 0 is 0: a zero vector, or an f that is zero on the spectrum
    error = change / jnp.maximum(size, smallest)
    return value, MatrixFunctionInfo(error, error <= tolerance)


def _apply_with_change(
    lazy: lx.AbstractLinearOperator, vector: Float[Array, " N"]
) -> tuple[Float[Array, " N"], Float[Array, ""]]:
    """f(A) b and the size of its change over the last Krylov steps.

    Args:
        lazy: What `matrix_function` returned for A.
        vector: The vector b.

    Returns:
        Tuple ``(value, change)``; the change is 0 on the exact routes.
    """
    if isinstance(lazy, KrylovFunction):
        return lazy.mv_with_change(vector)
    if isinstance(lazy, BlockDiag):
        values, changes, start = [], [], 0
        for block in lazy.operators:
            part = vector[start : start + block.in_size()]
            value, change = _apply_with_change(block, part)
            values.append(value)
            changes.append(change)
            start += block.in_size()
        # the blocks' changes are orthogonal
        return jnp.concatenate(values), jnp.linalg.norm(jnp.stack(changes))
    value = lazy.mv(vector)
    return value, jnp.zeros((), value.dtype)


def expm_multiply(
    operator: lx.AbstractLinearOperator,
    vector: Float[Array, " N"],
    *,
    t: float | Float[Array, ""] = 1.0,
    lanczos_order: int = 20,
    num_steps: int = 1,
) -> Float[Array, " N"]:
    """The matrix exponential times a vector, exp(t G) c.

        dc/dt = G c   ⇒   c(t) = exp(t G) c(0)

    One exact step of a linear model, with no limit on the step from
    stability: a tracer that is carried and mixed, the propagator of a linear
    inverse model. G need not be symmetric (advection makes it so).

    Algorithm:
        1. A diagonal G: exp(t g) ⊙ c. A `gaussx_linalg.BlockDiag`: block by
           block.
        2. A `gaussx_linalg.KroneckerSum`, a sum over two axes: exp(t G₁) ⊗
           exp(t G₂) applied to c, with one dense exponential per axis (each
           axis is formed as a matrix).
        3. Any other G: J Arnoldi steps, exp(t G) c ≈ Q exp(t H) Qᵀ c
           (Saad, 1992, https://doi.org/10.1137/0729014), exact at J = N.
           G is only applied to vectors.

    On the third route the error starts to fall after about ‖t G‖ steps. For a
    longer time either raise ``lanczos_order`` or split it,
    exp(t G) = exp(t G / S)ˢ, with ``num_steps``. To see the error, use
    `gaussx_linalg.matrix_function_with_info` with
    ``dense_fn=jax.scipy.linalg.expm`` on t G.

    Args:
        operator: The square operator G, real.
        vector: The vector c.
        t: The time t; it may be traced.
        lanczos_order: Number of Arnoldi steps J in each of the S parts,
            clamped to N.
        num_steps: Number of parts S that t is split into on the third route.

    Returns:
        The product exp(t G) c. Its first derivatives with respect to G, c
        and t work in forward and reverse mode, and are as good as the
        Krylov space: reverse mode also needs exp(t Gᵀ) w to have converged
        for the cotangent w.

    Raises:
        ValueError: If ``lanczos_order`` or ``num_steps`` is below 1.

    Examples:
        A current carries a tracer along a ring of cells and mixes it. The
        total amount is conserved:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> n = 40
        >>> upstream = jnp.roll(jnp.eye(n), 1, 0)
        >>> G = lx.MatrixLinearOperator(upstream - jnp.eye(n))
        >>> c = jnp.zeros(n).at[5].set(1.0)
        >>> later = gaussx_linalg.expm_multiply(G, c, t=2.0)
        >>> round(float(later.sum()), 4), round(float(later[5]), 4)
        (1.0, 0.1353)

        On a grid the model is a sum over its axes, and stays one:

        >>> G_x = lx.MatrixLinearOperator(0.5 * (upstream - jnp.eye(n)))
        >>> grid = gaussx_linalg.KroneckerSum(G_x, G)
        >>> spot = jnp.kron(c, c)
        >>> later = gaussx_linalg.expm_multiply(grid, spot, t=2.0)
        >>> round(float(later.sum()), 4)
        1.0
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}.")
    if isinstance(operator, lx.TaggedLinearOperator):
        operator = operator.operator
        return expm_multiply(
            operator, vector, t=t, lanczos_order=lanczos_order, num_steps=num_steps
        )
    if isinstance(operator, lx.IdentityLinearOperator | lx.DiagonalLinearOperator):
        # exp(t g) ⊙ c
        return jnp.exp(t * lx.diagonal(operator)) * vector
    if isinstance(operator, BlockDiag):
        parts, start = [], 0
        for block in operator.operators:
            part = vector[start : start + block.in_size()]
            parts.append(
                expm_multiply(
                    block,
                    part,
                    t=t,
                    lanczos_order=lanczos_order,
                    num_steps=num_steps,
                )
            )
            start += block.in_size()
        return jnp.concatenate(parts)
    if isinstance(operator, KroneckerSum):
        # exp(t (G₁ ⊕ G₂)) = exp(t G₁) ⊗ exp(t G₂)
        factors = [
            lx.MatrixLinearOperator(jax.scipy.linalg.expm(t * factor.as_matrix()))
            for factor in (operator.A, operator.B)
        ]
        return Kronecker(*factors).mv(vector)
    step = t / num_steps
    propagator = KrylovFunction(
        operator,
        jnp.exp,
        lanczos_order=lanczos_order,
        dense_fn=lambda matrix: jax.scipy.linalg.expm(step * matrix),
    )
    # exp(t G) = exp(t G / S)ˢ
    for _ in range(num_steps):
        vector = propagator.mv(vector)
    return vector


def _dispatch(
    fn: Callable[[Array], Array],
    operator: lx.AbstractLinearOperator,
    lanczos_order: int | None,
    dense_fn: Callable[[Array], Array] | None,
    tags: frozenset[object],
    symmetric: bool,
) -> lx.AbstractLinearOperator:
    """The dispatch of `matrix_function`, carrying what is known of symmetry.

    A ``symmetric_tag`` on a wrapper asserts the symmetry of what it wraps,
    so the assertion travels down with the unwrapped operator and its
    blocks instead of being read again from their own predicates.

    Args:
        fn: The function f.
        operator: The operator A.
        lanczos_order: Lanczos order of the Krylov route.
        dense_fn: f of a small square matrix, or ``None``.
        tags: lineax tags of f(A).
        symmetric: Whether A is known to be symmetric.

    Returns:
        The lazy operator f(A).
    """
    if isinstance(operator, lx.TaggedLinearOperator) and isinstance(
        operator.operator, _STRUCTURED
    ):
        inner = operator.operator
        symmetric = symmetric or lx.is_symmetric(inner)
        return _dispatch(fn, inner, lanczos_order, dense_fn, tags, symmetric)
    if isinstance(operator, lx.IdentityLinearOperator | lx.DiagonalLinearOperator):
        # f(diag(d)) = diag(f(d))
        result = lx.DiagonalLinearOperator(fn(lx.diagonal(operator)))
        return lx.TaggedLinearOperator(result, tags) if tags else result
    if isinstance(operator, BlockDiag):
        # f(A_1 ⊕ … ⊕ A_B) = f(A_1) ⊕ … ⊕ f(A_B), block by block; a
        # symmetric block-diagonal operator has symmetric blocks
        blocks = tuple(
            _dispatch(
                fn,
                block,
                lanczos_order,
                dense_fn,
                frozenset(),
                symmetric or lx.is_symmetric(block),
            )
            for block in operator.operators
        )
        return BlockDiag(*blocks, tags=tags)
    if not symmetric and dense_fn is None:
        raise ValueError(
            "matrix_function needs a symmetric operator (lx.is_symmetric), got "
            f"{type(operator).__name__}; tag a symmetric matrix with "
            "lx.symmetric_tag, or give dense_fn, the function of a small dense "
            "matrix, for one that is not symmetric."
        )
    if symmetric and isinstance(operator, _FACTORED):
        # A = W⁻¹ diag(γ) W, factor by factor
        eigen = factored_eigen(operator)
        if eigen is not None:
            # f(A) = W⁻¹ diag(f(γ)) W
            return SpectralFunction(operator, fn, tags=tags, _eigen=eigen)
    if symmetric and dense_fn is not None:
        tags = tags | {lx.symmetric_tag}
    # f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁, or V_m f(H_m) V_mᵀ v with dense_fn
    return KrylovFunction(
        operator, fn, lanczos_order=lanczos_order, dense_fn=dense_fn, tags=tags
    )
