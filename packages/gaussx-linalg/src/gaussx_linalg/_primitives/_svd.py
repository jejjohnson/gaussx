"""Structured singular value decomposition, dispatched on the operator type of A.

A is an M × N operator with the singular value decomposition
A = U diag(s) Vᵀ: K ≤ min(M, N) singular values s ≥ 0, left singular vectors
in the columns of the M × K matrix U and right singular vectors in the
columns of the N × K matrix V. Here U and V are singular vectors, not the
factors of a low-rank update. A Kronecker product is A = A_1 ⊗ … ⊗ A_D with
factors A_d, d = 1, …, D, and a block-diagonal operator is
blockdiag(A_1, …, A_D).
"""

from __future__ import annotations

import functools as ft
from typing import Literal, NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.linalg
import lineax as lx
from jaxtyping import Array, Bool, Float, Int

from gaussx_linalg._einx import einsum, rearrange
from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._primitives._lanczos import (
    lanczos_projection,
    oversampled_depths,
    pair_residuals,
    with_restarts,
)
from gaussx_sketch._randomized._svd import randomized_svd


class SVDInfo(NamedTuple):
    """How a partial SVD ended, from `svd_with_info`.

    Attributes:
        depth: Krylov depth m of the run that was returned; 0 when the
            triplets came exactly from A's structure.
        residual_norms: The larger of ‖A v_i − s_i u_i‖₂ and
            ‖Aᵀ u_i − s_i v_i‖₂ for each returned triplet, shape (K,).
        converged: Every residual is at most ``rtol`` · s_1; ``True`` when
            exact.

    Examples:
        >>> import gaussx_linalg
        >>> gaussx_linalg.SVDInfo._fields
        ('depth', 'residual_norms', 'converged')
    """

    depth: Int[Array, ""]
    residual_norms: Float[Array, " K"]
    converged: Bool[Array, ""]


class _Partial(NamedTuple):
    """The options of a partial SVD, passed through dispatch."""

    rtol: float | None = None
    oversample: int | None = None
    max_oversample: int | None = None


def svd(
    operator: lx.AbstractLinearOperator,
    *,
    rank: int | None = None,
    method: Literal["lanczos", "randomized"] = "lanczos",
    rtol: float | None = None,
    oversample: int | None = None,
    max_oversample: int | None = None,
    key: jax.Array | None = None,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]]:
    """Singular value decomposition of A, with structural dispatch.

        A = U diag(s) Vᵀ

    ``rank`` follows one rule shared with `gaussx_linalg.eig` and
    `gaussx_linalg.eigvals`: an operator with a structured SVD (diagonal,
    `gaussx_linalg.Kronecker`, `gaussx_linalg.BlockDiag`) is decomposed exactly and
    truncated to its K = ``rank`` largest singular values. Any other operator gets a
    partial (truncated) SVD without materialising A, by ``method``:

    - ``"lanczos"`` (default): the Krylov space of Golub-Kahan
      bidiagonalisation at depth m = K + ``oversample``, fully
      reorthogonalised. The extra depth is what makes the last of the K
      values converge (gh-1032). With ``max_oversample`` above
      ``oversample``, a run whose residuals fail the check is repeated with
      twice the extra depth; the restarts run in a ``while_loop``, so they
      support forward-mode differentiation only.
    - ``"randomized"``: `randomized_svd` with its defaults
      (``oversample=10``, ``n_power_iter=2``); call it directly to tune
      them. Use ``n_power_iter >= 2`` for slowly decaying spectra.

    Both target the **top** of the spectrum (the largest singular values).
    `svd_with_info` reports whether the Lanczos run converged.

    Algorithm:
        1. Check ``method`` and peel tags.
        2. Decompose a diagonal, Kronecker or block-diagonal A exactly from
           its entries, factors or blocks, sort the singular values in
           descending order and keep the top K when ``rank`` is given.
        3. Otherwise run a partial SVD of rank K by ``method`` when
           ``rank`` is given, else materialise A and run a dense SVD.

    Args:
        operator: The operator A.
        rank: Number K of singular values to compute. ``None`` computes
            all of them, which materialises an unstructured A.
        method: Partial-SVD algorithm, ``"lanczos"`` or ``"randomized"``.
            Only used when ``rank`` is given.
        rtol: Residual tolerance of the Lanczos path: when given, every
            triplet must reach ‖Aᵀ u_i − s_i v_i‖₂ ≤ ``rtol`` · s_1, or the
            call raises (under ``jit``, through `equinox.error_if`). ``None``
            checks nothing; restarts then test against √ε.
        oversample: Extra Krylov depth p of the first Lanczos run; ``None``
            gives max(K + 1, 20).
        max_oversample: Largest extra depth a restart tries; ``None`` or a
            value at most ``oversample`` means one run.
        key: PRNG key for the initial random vector (Lanczos) or the
            Gaussian test matrix (randomized) of a partial SVD. ``None``
            means ``PRNGKey(0)``.

    Returns:
        Tuple ``(U, s, Vt)`` holding the left singular vectors U (M × K),
        the singular values s (K) and the transposed right singular
        vectors Vᵀ (K × N).

    Raises:
        ValueError: If ``method`` is invalid, or ``"randomized"`` without
            ``rank``.

    Examples:
        A diagonal operator: singular values are |a_i|, sorted only when
        truncated:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.DiagonalLinearOperator(jnp.array([3.0, -1.0, 2.0]))
        >>> U, s, Vt = gaussx_linalg.svd(A)
        >>> [float(v) for v in s]
        [3.0, 1.0, 2.0]
        >>> U, s, Vt = gaussx_linalg.svd(A, rank=2)
        >>> U.shape, [float(v) for v in s], Vt.shape
        ((3, 2), [3.0, 2.0], (2, 3))

        A Kronecker product multiplies its factors' singular values:

        >>> A_1 = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0]))
        >>> A_2 = lx.DiagonalLinearOperator(jnp.array([4.0, 5.0]))
        >>> _, s, _ = gaussx_linalg.svd(gaussx_linalg.Kronecker(A_1, A_2))
        >>> [float(v) for v in s]
        [10.0, 8.0, 5.0, 4.0]

        The factors reconstruct a dense matrix:

        >>> matrix = jnp.array([[2.0, 1.0], [0.0, 3.0], [1.0, 1.0]])
        >>> U, s, Vt = gaussx_linalg.svd(lx.MatrixLinearOperator(matrix))
        >>> bool(jnp.allclose((U * s) @ Vt, matrix, atol=1e-5))
        True
    """
    options = _Partial(rtol, oversample, max_oversample)
    left, singular_values, right_t, info = _svd(operator, rank, method, key, options)
    if rtol is not None and info is not None:
        left, singular_values, right_t = eqx.error_if(
            (left, singular_values, right_t),
            ~info.converged,
            "svd: Lanczos did not reach rtol; raise oversample or max_oversample, "
            "or call svd_with_info to inspect the residuals.",
        )
    return left, singular_values, right_t


def svd_with_info(
    operator: lx.AbstractLinearOperator,
    *,
    rank: int,
    rtol: float | None = None,
    oversample: int | None = None,
    max_oversample: int | None = None,
    key: jax.Array | None = None,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"], SVDInfo]:
    """The K triplets of `svd`, and how the iteration ended; never raises.

        A v_i ≈ s_i u_i,   Aᵀ u_i ≈ s_i v_i

    Takes the same keywords as `svd` with ``method="lanczos"``; ``rtol``
    (default √ε of the dtype) sets ``SVDInfo.converged`` and the restart
    test, and an unconverged result is returned rather than raised. The
    error of a singular value is at most its residual, and usually about
    its square. Triplets taken exactly from A's structure report depth 0
    and zero residuals.

    Args:
        operator: The operator A, M × N.
        rank: Number K of singular values.
        rtol: Relative residual tolerance; ``None`` gives √ε.
        oversample: Extra Krylov depth of the first run; ``None`` gives
            max(K + 1, 20).
        max_oversample: Largest extra depth a restart tries; ``None`` means
            one run.
        key: PRNG key for the start vector, or ``None``.

    Returns:
        Tuple ``(U, s, Vt, info)`` holding the triplets as `svd` does and an
        `SVDInfo`.

    Examples:
        A slowly decaying spectrum needs more depth than the default:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A = lx.MatrixLinearOperator(jnp.diag(jnp.arange(1.0, 61.0)))
        >>> _, s, _, info = gaussx_linalg.svd_with_info(A, rank=3)
        >>> int(info.depth), bool(info.converged)
        (23, False)
        >>> _, s, _, info = gaussx_linalg.svd_with_info(A, rank=3, max_oversample=60)
        >>> [round(float(v), 3) for v in s], bool(info.converged)
        ([60.0, 59.0, 58.0], True)
    """
    options = _Partial(rtol, oversample, max_oversample)
    left, singular_values, right_t, info = _svd(operator, rank, "lanczos", key, options)
    assert info is not None  # a rank always gives an info
    return left, singular_values, right_t, info


def _svd(
    operator: lx.AbstractLinearOperator,
    rank: int | None,
    method: str,
    key: jax.Array | None,
    options: _Partial,
) -> tuple[
    Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"], SVDInfo | None
]:
    """`svd` dispatch, with an `SVDInfo` where the path reports one.

    Args:
        operator: The operator A.
        rank: Number K of singular values, or ``None`` for all of them.
        method: Partial-SVD algorithm, ``"lanczos"`` or ``"randomized"``.
        key: PRNG key for a partial SVD, or ``None``.
        options: The Lanczos depth and tolerance.

    Returns:
        Tuple ``(U, s, Vt, info)``.

    Raises:
        ValueError: If ``method`` is invalid, or ``"randomized"`` without
            ``rank``.
    """
    if method not in ("lanczos", "randomized"):
        raise ValueError(f"method must be 'lanczos' or 'randomized', got {method!r}.")
    if method == "randomized" and rank is None:
        raise ValueError("method='randomized' needs a rank.")
    if isinstance(operator, lx.TaggedLinearOperator):
        return _svd(operator.operator, rank, method, key, options)
    structured = _svd_structured(operator)
    if structured is not None:
        # Exact structured SVD first, then the top ``rank`` (gh-383).
        if rank is None:
            return *structured, None
        left, values, right_t = _sort_svd_descending(*structured)
        # U_K, s_K and V_Kᵀ, the top K = rank triplets
        left, values, right_t = left[:, :rank], values[:rank], right_t[:rank, :]
        return left, values, right_t, _exact_info(values)
    if rank is not None:
        if method == "randomized":
            return *randomized_svd(operator, rank, key=key), None
        return _svd_partial(operator, rank, key, options)
    return *_svd_dense(operator), None


def _exact_info(values: Float[Array, " K"]) -> SVDInfo:
    """The `SVDInfo` of K triplets that came exactly from A's structure."""
    return SVDInfo(jnp.zeros((), jnp.int32), jnp.zeros_like(values), jnp.asarray(True))


def _svd_structured(
    operator: lx.AbstractLinearOperator,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]] | None:
    """Exact SVD of a diagonal, Kronecker or block-diagonal operator.

    Args:
        operator: The operator A.

    Returns:
        Tuple ``(U, s, Vt)``, or ``None`` when A has no structured SVD.
    """
    if isinstance(operator, lx.DiagonalLinearOperator):
        return _svd_diagonal(operator)
    if isinstance(operator, Kronecker):
        return _svd_kronecker(operator)
    if isinstance(operator, BlockDiag):
        return _svd_block_diag(operator)
    return None


def _svd_diagonal(
    operator: lx.DiagonalLinearOperator,
) -> tuple[Float[Array, "n n"], Float[Array, " n"], Float[Array, "n n"]]:
    """SVD of a diagonal operator diag(a), in its original order.

        diag(a) = diag(sign(a)) diag(|a|) I

    Args:
        operator: Diagonal operator diag(a).

    Returns:
        Tuple ``(U, s, Vt)`` with U = diag(sign(a)), s = |a| and Vᵀ = I.
    """
    diagonal = lx.diagonal(operator)
    size = diagonal.shape[0]
    # s = |a|
    singular_values = jnp.abs(diagonal)
    # sign(a), with +1 for a = 0, in a's dtype (Python-float branches would
    # be default-float).
    signs = jnp.where(diagonal >= 0, 1, -1).astype(diagonal.dtype)
    # U = diag(sign(a))
    left_vectors = jnp.diag(signs)
    # Vᵀ = I
    right_vectors_t = jnp.eye(size, dtype=diagonal.dtype)
    return left_vectors, singular_values, right_vectors_t


def _svd_partial(
    operator: lx.AbstractLinearOperator,
    rank: int,
    key: jax.Array | None,
    options: _Partial,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"], SVDInfo]:
    """The top K singular triplets from an oversampled Krylov space.

        A Q = Û diag(ŝ) Zᵀ,   u_i = û_i,   s_i = ŝ_i,   v_i = Q z_i

    Q (N × m) spans the Krylov space of Aᵀ A at depth m > K, the right space
    of m steps of Golub-Kahan bidiagonalisation. Its Lanczos loop survives a
    breakdown, so a matrix of low rank is safe at any depth. The triplets
    come from an SVD of A Q and not from the eigenvalues of Aᵀ A, which
    would square the condition number.

    Algorithm:
        1. For a wide A work on Aᵀ, so that Q lies in the smaller space.
        2. Build Q with `lanczos_projection` on Aᵀ A, 2 m products.
        3. Take the thin SVD of the M × m matrix A Q, m products.
        4. Keep the top K and measure Aᵀ u_i − s_i v_i; the other residual,
           A v_i − s_i u_i, is zero by construction.
        5. Go deeper, up to ``max_oversample``, while a residual is too large.

    Args:
        operator: The operator A, used through matvecs only.
        rank: Number K of singular values, clamped to min(M, N).
        key: PRNG key for the start vector. ``None`` means ``PRNGKey(0)``.
        options: The Krylov depth and tolerance.

    Returns:
        Tuple ``(U, s, Vt, info)`` of the top K singular triplets, in
        descending order, and an `SVDInfo`.
    """
    if operator.in_size() > operator.out_size():
        left, singular_values, right_t, info = _svd_partial(
            operator.transpose(), rank, key, options
        )
        # jnp, not einx: einx cannot resolve an empty basis (K = 0 or M = 0).
        return right_t.T, singular_values, left.T, info
    if key is None:
        key = jr.PRNGKey(0)
    size = operator.in_size()
    dtype = operator.in_structure().dtype
    count = min(rank, size)
    transposed = operator.transpose()
    if count == 0:
        empty = jnp.zeros((0,), dtype)
        return (
            jnp.zeros((operator.out_size(), 0), dtype),
            empty,
            jnp.zeros((0, size), dtype),
            _exact_info(empty),
        )
    rtol = jnp.sqrt(jnp.finfo(dtype).eps) if options.rtol is None else options.rtol
    start_key, restart_key = jr.split(key)
    start_vector = jr.normal(start_key, (size,), dtype=dtype)
    # c ≈ ‖A‖, or 1 for A = 0. The run works on A / c: its norms, and those of
    # Aᵀ A, would under- or overflow for a tiny or huge A.
    probe = jnp.max(jnp.abs(jax.lax.stop_gradient(operator.mv(start_vector))))
    size_of_a = jnp.where(probe == 0, 1, probe)

    def forward(vector: Array) -> Array:
        return operator.mv(vector) / size_of_a

    def backward(vector: Array) -> Array:
        return transposed.mv(vector) / size_of_a

    def attempt(depth: int) -> tuple:
        # orthonormal basis Q of the Krylov space of Aᵀ A
        basis, _, _ = lanczos_projection(
            lambda v: backward(forward(v)), start_vector, depth, restart_key
        )
        # A Q = Û diag(ŝ) Zᵀ
        projected = jax.vmap(forward, in_axes=1, out_axes=1)(basis)
        left, values, small_t = _top_svd(projected, count)
        # V = Q Z, top K
        right = einsum(basis, small_t, "n m, k m -> n k")
        # Aᵀ U
        applied = jax.vmap(backward, in_axes=1, out_axes=1)(left)
        residual_norms = pair_residuals(applied, right, values)
        converged = jnp.all(residual_norms <= rtol * values[0])
        depth_used = jnp.asarray(depth, dtype=jnp.int32)
        return left, values, right, depth_used, residual_norms, converged

    depths = oversampled_depths(count, size, options.oversample, options.max_oversample)
    left, values, right, depth, residual_norms, converged = with_restarts(
        attempt, depths
    )
    values, residual_norms = size_of_a * values, size_of_a * residual_norms
    info = SVDInfo(depth, residual_norms, converged)
    return left, values, rearrange(right, "n k -> k n"), info


@ft.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _top_svd(
    matrix: Float[Array, "M m"], count: int
) -> tuple[Float[Array, "M K"], Float[Array, " K"], Float[Array, "K m"]]:
    """The top K triplets of a dense M × m matrix W, M ≥ m.

    JAX's derivative of the whole SVD divides by s_i² − s_j² for every pair,
    so two equal singular values beyond the top K (a covariance of low rank
    plus σ² I has N − K of them) make every gradient NaN. This one only forms
    the pairs that the top K triplets need.

    Args:
        matrix: The matrix W.
        count: Number K of triplets.

    Returns:
        Tuple ``(U_K, s_K, V_Kᵀ)``.
    """
    left, values, right_t = jnp.linalg.svd(matrix, full_matrices=False)
    return left[:, :count], values[:count], right_t[:count]


@_top_svd.defjvp
def _top_svd_jvp(count: int, primals: tuple, tangents: tuple) -> tuple:
    """Derivative of `_top_svd`, with dP = Uᵀ dW V and F_ij = 1 / (s_j² − s_i²).

        ds_j = dP_jj,   dV_j = ∑_i≠j V_i F_ij (s_i dP_ij + s_j dP_ji)
        dU_j = ∑_i≠j U_i F_ij (s_j dP_ij + s_i dP_ji) + (I − U Uᵀ) dW V_j / s_j

    F_ij is 0 for s_i = s_j, where the vectors are only fixed up to a
    rotation: a function that does not depend on that rotation is right.
    """
    (matrix,), (tangent,) = primals, tangents
    left, values, right_t = jnp.linalg.svd(matrix, full_matrices=False)
    top = values[:count]
    # dW V_K and dP_ij, dP_ji for j ≤ K
    moved = einsum(tangent, right_t[:count], "a b, k b -> a k")
    inner = einsum(left, moved, "a i, a k -> i k")
    moved_left = einsum(tangent, left[:, :count], "a b, a k -> b k")
    inner_t = einsum(right_t, moved_left, "i b, b k -> i k")
    # (s_j − s_i)(s_j + s_i), which keeps the digits of close values
    gaps = einx.subtract("k, i -> i k", top, values)
    gaps = gaps * einx.add("k, i -> i k", top, values)
    weights = jnp.where(gaps == 0, 0, 1 / jnp.where(gaps == 0, 1, gaps))
    scaled = einx.multiply("i k, k -> i k", inner, top)
    scaled = scaled + einx.multiply("i k, i -> i k", inner_t, values)
    left_step = einsum(left, weights * scaled, "a i, i k -> a k")
    scaled = einx.multiply("i k, i -> i k", inner, values)
    scaled = scaled + einx.multiply("i k, k -> i k", inner_t, top)
    right_step = einsum(right_t, weights * scaled, "i b, i k -> k b")
    # (I − U Uᵀ) dW V_K / s_K
    outside = moved - einsum(left, inner, "a i, i k -> a k")
    inverse = jnp.where(top == 0, 0, 1 / jnp.where(top == 0, 1, top))
    left_step = left_step + einx.multiply("a k, k -> a k", outside, inverse)
    primal = left[:, :count], top, right_t[:count]
    return primal, (left_step, jnp.diagonal(inner), right_step)


def _sort_svd_descending(
    U: Float[Array, "m k"],
    s: Float[Array, " k"],
    Vt: Float[Array, "k n"],
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]]:
    """Reorder an assembled SVD so the singular values descend.

    Args:
        U: Left singular vectors U, one per column.
        s: Singular values s.
        Vt: Right singular vectors Vᵀ, one per row.

    Returns:
        Tuple ``(U, s, Vt)`` with s in descending order and the vectors
        permuted to match.
    """
    # descending permutation of s
    order = jnp.argsort(-s)
    return U[:, order], s[order], Vt[order, :]


def _svd_kronecker(
    operator: Kronecker,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]]:
    """SVD of a Kronecker product from its factors' SVDs.

        A_1 ⊗ … ⊗ A_D = (U_1 ⊗ … ⊗ U_D) diag(s_1 ⊗ … ⊗ s_D) (V_1 ⊗ … ⊗ V_D)ᵀ

    Only the (small) factors are decomposed; the full operator is never
    materialised as an input to a decomposition. The returned dense U and
    Vᵀ are inherent to the SVD output format.

    Args:
        operator: Kronecker product of factors A_d.

    Returns:
        Tuple ``(U, s, Vt)``, sorted by descending singular value.
    """
    # A_d = U_d diag(s_d) V_dᵀ, per factor
    factor_svds = [svd(factor) for factor in operator.operators]
    # U_1 ⊗ … ⊗ U_D
    left_vectors = ft.reduce(jnp.kron, (u for u, _, _ in factor_svds))
    # s_1 ⊗ … ⊗ s_D
    singular_values = ft.reduce(jnp.kron, (sv for _, sv, _ in factor_svds))
    # V_1ᵀ ⊗ … ⊗ V_Dᵀ
    right_vectors_t = ft.reduce(jnp.kron, (vt for _, _, vt in factor_svds))
    return _sort_svd_descending(left_vectors, singular_values, right_vectors_t)


def _svd_block_diag(
    operator: BlockDiag,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]]:
    """SVD of a block-diagonal operator from its blocks' SVDs.

        blockdiag(A_1, …, A_D) = blockdiag(U_d) diag([s_1; …; s_D]) blockdiag(V_d)ᵀ

    Args:
        operator: Block-diagonal operator with blocks A_d.

    Returns:
        Tuple ``(U, s, Vt)``, sorted by descending singular value.
    """
    # A_d = U_d diag(s_d) V_dᵀ, per block
    block_svds = [svd(block) for block in operator.operators]
    # blockdiag(U_1, …, U_D)
    left_vectors = jax.scipy.linalg.block_diag(*(u for u, _, _ in block_svds))
    # [s_1; …; s_D]
    singular_values = jnp.concatenate([sv for _, sv, _ in block_svds])
    # blockdiag(V_1ᵀ, …, V_Dᵀ)
    right_vectors_t = jax.scipy.linalg.block_diag(*(vt for _, _, vt in block_svds))
    return _sort_svd_descending(left_vectors, singular_values, right_vectors_t)


def _svd_dense(
    operator: lx.AbstractLinearOperator,
) -> tuple[Float[Array, "m k"], Float[Array, " k"], Float[Array, "k n"]]:
    """Thin dense SVD of a materialised operator.

    Args:
        operator: The operator A, materialised here.

    Returns:
        Tuple ``(U, s, Vt)`` with K = min(M, N).
    """
    matrix = operator.as_matrix()
    # A = U diag(s) Vᵀ, thin
    left_vectors, singular_values, right_vectors_t = jnp.linalg.svd(
        matrix,
        full_matrices=False,  # type: ignore[arg-type]
    )
    return left_vectors, singular_values, right_vectors_t
