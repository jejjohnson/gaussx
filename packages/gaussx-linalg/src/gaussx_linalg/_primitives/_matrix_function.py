"""f(A) of a symmetric operator: by structure where A has one, else by Lanczos.

A is a symmetric N × N operator with eigendecomposition A = Q diag(γ) Qᵀ and
f a real function defined on its spectrum, so

    f(A) = Q diag(f(γ)) Qᵀ.

A diagonal A gives diag(f(d)), a block-diagonal A gives f of each block, an
A with a factored eigenbasis (a Kronecker sum or product, a diagonalised
operator) gives a `SpectralFunction`, and any other symmetric A gives a
`KrylovFunction` that applies f(A) to vectors by Lanczos.
"""

from __future__ import annotations

from collections.abc import Callable

import lineax as lx
from jaxtyping import Array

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
    tags: object | frozenset[object] = frozenset(),
) -> lx.AbstractLinearOperator:
    """Lazy f(A) of a symmetric operator, applied to vectors.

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
       forms f(A) or A's eigenvectors.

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
        tags: lineax tags of f(A), such as ``positive_semidefinite_tag`` when
            f ≥ 0 on the spectrum, which cannot be checked.

    Returns:
        The lazy operator f(A).

    Raises:
        ValueError: If A is not symmetric (``lx.is_symmetric`` is false), so
            it has no real eigendecomposition to apply f through.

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
        fn, operator, lanczos_order, _to_frozenset(tags), lx.is_symmetric(operator)
    )


def _dispatch(
    fn: Callable[[Array], Array],
    operator: lx.AbstractLinearOperator,
    lanczos_order: int | None,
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
        return _dispatch(fn, inner, lanczos_order, tags, symmetric)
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
                frozenset(),
                symmetric or lx.is_symmetric(block),
            )
            for block in operator.operators
        )
        return BlockDiag(*blocks, tags=tags)
    if not symmetric:
        raise ValueError(
            "matrix_function needs a symmetric operator (lx.is_symmetric), got "
            f"{type(operator).__name__}; tag a symmetric matrix with "
            "lx.symmetric_tag."
        )
    if isinstance(operator, _FACTORED):
        # A = W⁻¹ diag(γ) W, factor by factor
        eigen = factored_eigen(operator)
        if eigen is not None:
            # f(A) = W⁻¹ diag(f(γ)) W
            return SpectralFunction(operator, fn, tags=tags, _eigen=eigen)
    # f(A) v ≈ ‖v‖₂ V_m f(T_m) e₁
    return KrylovFunction(operator, fn, lanczos_order=lanczos_order, tags=tags)
