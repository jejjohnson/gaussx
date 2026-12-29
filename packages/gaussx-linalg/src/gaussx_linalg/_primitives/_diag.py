"""Structured diagonal diag(A), dispatched on the operator type of A.

A is a square N × N operator and diag(A) ∈ ℝᴺ the vector of its diagonal
entries A_ii. A Kronecker product is A = A_1 ⊗ … ⊗ A_D with square factors
A_d, d = 1, …, D, and a Kronecker sum is A_1 ⊕ A_2 = A_1 ⊗ I + I ⊗ A_2. A
diagonalised operator is A = W⁻¹ diag(γ) W for a forward transform W (an
FFT, say) and eigenvalues γ. A low-rank update is A = A₀ + U D Vᵀ, with base
A₀, N × k factors U and V and D = diag(d). A masked operator is A₀[m, m], the
rows and columns of A₀ that a mask m keeps. The stochastic estimator averages
z^(i) ⊙ A z^(i) over probes z^(i), i = 1, …, N_probe.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
import lineax as lx
import matfree.stochtrace
from jaxtyping import Array, Float

from gaussx_linalg._einx import einsum, rearrange, reduce
from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._block_tridiag import (
    BlockTriDiag,
    LowerBlockTriDiag,
    UpperBlockTriDiag,
)
from gaussx_linalg._operators._diagonalised import (
    DiagonalizedOperator,
    _fftn,
    _ifftn,
)
from gaussx_linalg._operators._hadamard_product import HadamardProduct
from gaussx_linalg._operators._interpolated import InterpolatedOperator
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._kronecker_sum import KroneckerSum
from gaussx_linalg._operators._low_rank_update import LowRankUpdate, _safe_query
from gaussx_linalg._operators._masked import MaskedOperator
from gaussx_linalg._operators._permutation import Permutation
from gaussx_linalg._operators._sparse import SparseOperator
from gaussx_linalg._operators._spectral_function import SpectralFunction
from gaussx_linalg._operators._sum_kronecker import SumOfKroneckers, _unwrap_tagged
from gaussx_linalg._operators._toeplitz import Toeplitz
from gaussx_linalg._primitives._cholesky import warn_dense_fallback
from gaussx_linalg._primitives._estimate import (
    EstimateInfo,
    check_probe_options,
    exact_info,
    probe_estimate,
    structurally_exact,
)
from gaussx_linalg._primitives._samplers import SamplerName, resolve_sampler, split_keys
from gaussx_linalg._primitives._submatrix import has_submatrix_rule, submatrix


def diag(
    operator: lx.AbstractLinearOperator,
    *,
    stochastic: bool = False,
    num_probes: int = 20,
    key: jax.Array | None = None,
    sampler: SamplerName = "signs",
) -> Float[Array, " n"]:
    """Diagonal diag(A) of an operator, with structural dispatch.

        diag(A)_i = A_ii,   i = 1, …, N

    With ``stochastic=True`` an operator that has no structural rule gets
    Hutchinson's diagonal estimate through matfree, which needs only
    matvecs and never materialises A:

        diag(A) ≈ (1 / N_probe) ∑_i z^(i) ⊙ A z^(i)

    Algorithm:
        1. Take the first structural rule that matches A: the identity and a
           diagonal read off their entries, a block-diagonal operator
           concatenates its blocks' diagonals, a Kronecker product takes
           diag(A_1) ⊗ … ⊗ diag(A_D), a low-rank update adds ∑_k U_ik d_k
           V_ik to diag(A₀), a Kronecker sum broadcasts its factors'
           diagonals, a masked operator A₀[m, m] keeps the entries diag(A₀)[m],
           Toeplitz and FFT-diagonalised operators have a constant
           diagonal, an interpolated operator W K Wᵀ reads the small block of
           K under each row of W, and a product with a diagonal factor
           multiplies the diagonals.
        2. Tagged, summed, scaled and negated operators recurse into their
           parts, splitting ``key`` so each part gets its own probes.
        3. Otherwise estimate the diagonal from probes when ``stochastic``,
           else materialise A and read its diagonal.

    Args:
        operator: The square operator A.
        stochastic: If ``True``, estimate the diagonal of any operator that
            has no structural rule from probes instead of materialising it.
        num_probes: Number of probes N_probe for the estimate.
        key: PRNG key for the probes. ``None`` means ``PRNGKey(0)``.
        sampler: Probe distribution for the estimate (``"signs"``,
            ``"normal"``, ``"sphere"``).

    Returns:
        The diagonal diag(A), exact or estimated.

    Examples:
        A Kronecker product of diagonals takes the product of the factors'
        diagonals:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> A_1 = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0]))
        >>> A_2 = lx.DiagonalLinearOperator(jnp.array([4.0, 5.0]))
        >>> A = gaussx_linalg.Kronecker(A_1, A_2)  # diag(4, 5, 8, 10)
        >>> [float(v) for v in gaussx_linalg.diag(A)]  # diag(A_1) ⊗ diag(A_2)
        [4.0, 5.0, 8.0, 10.0]

        A low-rank update adds the row sums of U ⊙ V weighted by d:

        >>> base = lx.DiagonalLinearOperator(jnp.array([1.0, 1.0, 1.0]))
        >>> U = jnp.array([[1.0], [2.0], [0.0]])
        >>> [float(v) for v in gaussx_linalg.diag(gaussx_linalg.LowRankUpdate(base, U))]
        [2.0, 5.0, 1.0]

        Sign probes recover a stored diagonal matrix exactly:

        >>> A = lx.MatrixLinearOperator(jnp.diag(jnp.array([3.0, 1.0, 2.0])))
        >>> estimate = gaussx_linalg.diag(
        ...     A, stochastic=True, num_probes=4, key=jr.key(0)
        ... )
        >>> [round(float(v), 4) for v in estimate]
        [3.0, 1.0, 2.0]
    """

    # Every recursive call forwards the estimator options, so a wrapped or
    # structured matrix-free operator is never materialised (gh-320).
    def recurse(
        part: lx.AbstractLinearOperator, part_key: jax.Array | None = key
    ) -> Array:
        return diag(
            part,
            stochastic=stochastic,
            num_probes=num_probes,
            key=part_key,
            sampler=sampler,
        )

    def recurse_each(parts) -> list[Array]:
        parts = tuple(parts)
        part_keys = split_keys(key, len(parts))
        return [
            recurse(part, part_key)
            for part, part_key in zip(parts, part_keys, strict=True)
        ]

    if isinstance(operator, lx.IdentityLinearOperator):
        # diag(I) = 1
        return jnp.ones(operator.in_size(), dtype=operator.in_structure().dtype)
    if isinstance(operator, lx.DiagonalLinearOperator | lx.TridiagonalLinearOperator):
        return lx.diagonal(operator)
    if isinstance(operator, BlockDiag):
        # diag(blockdiag(A_1, …, A_D)) = [diag(A_1); …; diag(A_D)]
        return jnp.concatenate(recurse_each(operator.operators))
    if isinstance(operator, Kronecker):
        # diag(A_1 ⊗ … ⊗ A_D) = diag(A_1) ⊗ … ⊗ diag(A_D)
        return ft.reduce(jnp.kron, recurse_each(operator.operators))
    if isinstance(operator, BlockTriDiag | LowerBlockTriDiag | UpperBlockTriDiag):
        return _diag_block_tridiag(operator)
    if isinstance(operator, LowRankUpdate):
        return _diag_low_rank(operator, recurse(operator.base))
    if isinstance(operator, KroneckerSum):
        return _diag_kronecker_sum(*recurse_each((operator.A, operator.B)))
    if isinstance(operator, MaskedOperator) and (
        # An estimate is better made on A itself: it sees only the kept columns.
        _exact_diagonal_leaf(operator) or (operator._is_principal and not stochastic)
    ):
        # diag(A₀[m, m]) = diag(A₀)[m]
        return _keep_rows(operator, recurse(operator.base))
    if isinstance(operator, SparseOperator | SpectralFunction | Permutation):
        return operator.diagonal()
    if isinstance(operator, HadamardProduct):
        # diag(A ∘ B) = diag(A) ∘ diag(B)
        return recurse(operator.operator) * operator.low_rank_diagonal()
    if isinstance(operator, InterpolatedOperator) and has_submatrix_rule(
        operator.base_operator
    ):
        return _diag_interpolated(operator)
    if isinstance(operator, Toeplitz):
        # A symmetric Toeplitz matrix has the constant diagonal c₀ (gh-373).
        return jnp.full(operator.in_size(), operator.column[0])
    if isinstance(operator, DiagonalizedOperator) and _is_fft_pair(operator):
        # W⁻¹ diag(γ) W has the constant diagonal mean(γ) for the FFT (gh-373).
        mean = jnp.mean(operator.eigenvalues)
        mean = jnp.real(mean) if operator.real_output else mean
        return jnp.full(operator.in_size(), mean)
    if isinstance(operator, SumOfKroneckers):
        # diag(∑_j A_j) = ∑_j diag(A_j)
        return ft.reduce(jnp.add, recurse_each(operator.operators))
    if isinstance(operator, lx.TaggedLinearOperator):
        return recurse(operator.operator)
    if isinstance(operator, lx.AddLinearOperator):
        first, second = recurse_each((operator.operator1, operator.operator2))
        # diag(A + B) = diag(A) + diag(B)
        return first + second
    if isinstance(operator, lx.MulLinearOperator):
        # diag(c A) = c diag(A)
        return operator.scalar * recurse(operator.operator)
    if isinstance(operator, lx.DivLinearOperator):
        # diag(A / c) = diag(A) / c
        return recurse(operator.operator) / operator.scalar
    if isinstance(operator, lx.NegLinearOperator):
        # diag(−A) = −diag(A)
        return -recurse(operator.operator)
    if isinstance(operator, lx.ComposedLinearOperator):
        product = _diag_product(operator, recurse)
        if product is not None:
            return product
    if stochastic:
        return _diag_stochastic(operator, num_probes, key, sampler)
    if isinstance(operator, DiagonalizedOperator):
        warn_dense_fallback(
            "diag(DiagonalizedOperator) with a non-FFT transform pair "
            "materialises the operator; diag(..., stochastic=True) estimates "
            "it from matvecs."
        )
    # diag(A), dense
    return jnp.diag(operator.as_matrix())


def diag_with_info(
    operator: lx.AbstractLinearOperator,
    *,
    stochastic: bool = False,
    num_probes: int = 20,
    rtol: float | None = None,
    max_probes: int | None = None,
    block_size: int = 10,
    key: jax.Array | None = None,
    sampler: SamplerName = "signs",
) -> tuple[Float[Array, " n"], EstimateInfo]:
    """diag(A) as `diag` computes it, with the standard error of an estimate.

        t⁽ᵖ⁾ = z⁽ᵖ⁾ ⊙ A z⁽ᵖ⁾,   ŝe_i = √( Σ_p (t_i⁽ᵖ⁾ − d̂_i)² / (P (P − 1)) )

    When `diag` would compute every part of A exactly (``stochastic=False``,
    or a structure whose every part has a closed-form diagonal), it returns
    that value with ``stderr = 0``. Otherwise it estimates the diagonal of
    the whole operator from probes of ``sampler`` and reports the standard
    error of their terms. A structured operator with a matrix-free part is
    therefore estimated as a whole here, where `diag` estimates that part
    alone; for an unstructured operator, the fixed-count mode draws the same
    probes as `diag` and returns its value. With ``rtol``, probes come in
    blocks of ``block_size`` until max_i ŝe_i ≤ rtol · max_i |d̂_i| or
    ``max_probes`` (default 100 · ``block_size``) is spent.

    Args:
        operator: The square operator A.
        stochastic: Estimate the diagonal of an operator with no structural
            rule, as in `diag`.
        num_probes: Probes P of the fixed-count mode, at least 2.
        rtol: Relative tolerance of the stopping mode, or ``None``.
            Reverse-mode gradients pass only through the fixed-count mode.
        max_probes: Probe budget of the stopping mode, spent in whole
            blocks of ``block_size``.
        block_size: Probes per block of the stopping mode, at least 2.
        key: PRNG key for the probes; ``None`` means ``PRNGKey(0)``.
        sampler: Probe distribution (``"signs"``, ``"normal"``,
            ``"sphere"``).

    Returns:
        Tuple ``(diagonal, info)`` holding diag(A) and an `EstimateInfo`.

    Raises:
        ValueError: If a probe count is below 2 or ``rtol`` is not positive.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> matrix = jnp.eye(30) * 3.0 + 0.1
        >>> A = lx.FunctionLinearOperator(
        ...     lambda v: matrix @ v, jax.ShapeDtypeStruct((30,), matrix.dtype)
        ... )
        >>> estimate, info = gaussx_linalg.diag_with_info(
        ...     A, stochastic=True, num_probes=50, key=jax.random.key(0)
        ... )
        >>> estimate.shape, info.stderr.shape, int(info.num_probes)
        ((30,), (30,), 50)
    """
    check_probe_options(num_probes, rtol, max_probes, block_size)
    if not stochastic or structurally_exact(operator, _exact_diagonal_leaf):
        value = diag(operator)
        return value, exact_info(value)
    if key is None:
        key = jax.random.PRNGKey(0)
    size = operator.in_size()
    dtype = operator.in_structure().dtype

    def draw(probe_key: jax.Array, count: int) -> Array:
        return resolve_sampler(sampler, size, count, dtype=dtype)(probe_key)

    def term(probe: Array) -> Array:
        # z ⊙ A z
        return probe * operator.mv(probe)

    return probe_estimate(
        term,
        draw,
        key,
        num_probes=num_probes,
        rtol=rtol,
        max_probes=max_probes,
        block_size=block_size,
    )


def _exact_diagonal_leaf(operator: lx.AbstractLinearOperator) -> bool:
    """Whether `diag` computes a non-composite operator without probes.

    Args:
        operator: A leaf of `diag`'s structural dispatch.

    Returns:
        ``True`` for a leaf with a closed-form diagonal.
    """
    closed_form = (
        lx.IdentityLinearOperator,
        lx.DiagonalLinearOperator,
        BlockTriDiag,
        LowerBlockTriDiag,
        UpperBlockTriDiag,
        SparseOperator,
        SpectralFunction,
        Toeplitz,
        Permutation,
    )
    if isinstance(operator, closed_form):
        return True
    if isinstance(operator, MaskedOperator):
        return operator._is_principal and structurally_exact(
            operator.base, _exact_diagonal_leaf
        )
    if isinstance(operator, HadamardProduct):
        return structurally_exact(operator.operator, _exact_diagonal_leaf)
    return isinstance(operator, DiagonalizedOperator) and _is_fft_pair(operator)


def _keep_rows(
    operator: MaskedOperator, base_diagonal: Float[Array, " N"]
) -> Float[Array, " n"]:
    """Entries of diag(A₀) at the rows a masked operator A₀[m, m] keeps.

        diag(A₀[m, m]) = diag(A₀)[m]

    Args:
        operator: The masked operator, with one mask m for rows and columns.
        base_diagonal: The diagonal diag(A₀) of its base.

    Returns:
        The diagonal of the masked operator.
    """
    # kept row indices; a static size, so this also runs with traced masks
    kept = jnp.where(operator.row_mask, size=operator.out_size())[0]
    return base_diagonal[kept]


def _is_fft_pair(operator: DiagonalizedOperator) -> bool:
    """Whether the transform pair W, W⁻¹ is gaussx's own FFT pair."""
    return operator.forward is _fftn and operator.inverse is _ifftn


def _diag_block_tridiag(
    operator: BlockTriDiag | LowerBlockTriDiag | UpperBlockTriDiag,
) -> Float[Array, " n"]:
    """Diagonal of a block-tridiagonal or block-bidiagonal operator.

        diag(A) = [diag(A_11); …; diag(A_BB)]

    Only the B diagonal blocks A_bb hold diagonal entries.

    Args:
        operator: Block-tridiagonal or block-bidiagonal operator.

    Returns:
        The diagonal, the diagonal blocks' diagonals stacked in order.
    """
    # diag(A_bb), per block
    block_diagonals = jax.vmap(jnp.diag)(operator.diagonal)
    # [diag(A_11); …; diag(A_BB)]
    return rearrange(block_diagonals, "block row -> (block row)")


def _diag_low_rank(
    operator: LowRankUpdate, base_diag: Float[Array, " n"]
) -> Float[Array, " n"]:
    """Diagonal of a low-rank update A₀ + U D Vᵀ.

        diag(A₀ + U D Vᵀ)_i = diag(A₀)_i + ∑_k U_ik d_k V_ik

    Args:
        operator: Low-rank update A₀ + U D Vᵀ.
        base_diag: The base diagonal diag(A₀).

    Returns:
        The diagonal of the update.
    """
    if operator.rank == 0:
        # einx rejects a zero-length axis.
        return base_diag
    # U_ik d_k V_ik
    weighted_products = operator.U * operator.d * operator.V
    # ∑_k U_ik d_k V_ik
    update = reduce(weighted_products, "row rank -> row", "sum")
    # diag(A₀) + ∑_k U_ik d_k V_ik
    return base_diag + update


def _diag_interpolated(operator: InterpolatedOperator) -> Float[Array, " n"]:
    """Diagonal of W K_ℐℐ Wᵀ from the P × P block of K_ℐℐ under each row.

        diag(A)_n = ∑_p ∑_q w_n,p K_ℐℐ[j_n,p, j_n,q] w_n,q

    Args:
        operator: Interpolated operator whose base has a `submatrix` rule.

    Returns:
        The diagonal, in O(N P²) memory.
    """

    def entry(indices: Array, weights: Array) -> Array:
        block = submatrix(operator.base_operator, indices, indices)
        return weights @ block @ weights

    return jax.vmap(entry)(operator.interp_indices, operator.interp_values)


def _diag_product(
    operator: lx.ComposedLinearOperator, recurse: Callable
) -> Float[Array, " n"] | None:
    """Diagonal of a product A B, when a factor makes it cheap.

        diag(diag(d) B) = d ⊙ diag(B),   diag(A B)_i = ∑_k A_ik B_ki

    Args:
        operator: The product A B.
        recurse: `diag` with the caller's options.

    Returns:
        The diagonal, or ``None`` when neither factor is diagonal and not
        both are stored matrices.
    """
    first, second = operator.operator1, operator.operator2
    if _safe_query(lx.is_diagonal, first) or _safe_query(lx.is_diagonal, second):
        return recurse(first) * recurse(second)
    stored = [_unwrap_tagged(part) for part in (first, second)]
    if all(isinstance(part, lx.MatrixLinearOperator) for part in stored):
        return einsum(
            stored[0].as_matrix(), stored[1].as_matrix(), "row k, k row -> row"
        )
    return None


def _diag_kronecker_sum(
    diag_a: Float[Array, " a"], diag_b: Float[Array, " b"]
) -> Float[Array, " n"]:
    """Diagonal of a Kronecker sum from its factors' diagonals.

        diag(A_1 ⊕ A_2) = diag(A_1) ⊗ 1 + 1 ⊗ diag(A_2)

    Args:
        diag_a: The first factor's diagonal diag(A_1).
        diag_b: The second factor's diagonal diag(A_2).

    Returns:
        The diagonal of A_1 ⊕ A_2.
    """
    # diag(A_1) ⊗ 1 + 1 ⊗ diag(A_2)
    return einx.add("left, right -> (left right)", diag_a, diag_b)


def _diag_stochastic(
    operator: lx.AbstractLinearOperator,
    num_probes: int,
    key: jax.Array | None,
    sampler: SamplerName,
) -> Float[Array, " n"]:
    """Hutchinson's diagonal estimate through matfree.

        diag(A) ≈ (1 / N_probe) ∑_i z^(i) ⊙ A z^(i)

    Args:
        operator: The square operator A, used through matvecs only.
        num_probes: Number of probes N_probe.
        key: PRNG key for the probes. ``None`` means ``PRNGKey(0)``.
        sampler: Probe distribution (``"signs"``, ``"normal"``,
            ``"sphere"``).

    Returns:
        The estimated diagonal.
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    size = operator.in_size()
    probe_fn = resolve_sampler(
        sampler, size, num_probes, dtype=operator.in_structure().dtype
    )
    # z^(i) ⊙ A z^(i)
    integrand = matfree.stochtrace.monte_carlo_diagonal()
    estimate = matfree.stochtrace.estimator_monte_carlo(integrand, probe_fn)
    # (1 / N_probe) ∑_i z^(i) ⊙ A z^(i)
    return estimate(operator.mv, key)


# Operators whose `diag` is exact and needs no matvecs of a matrix-free part:
# a stored matrix or diagonal, or a structural formula over small factors.
_CHEAP_DIAGONAL = (
    lx.IdentityLinearOperator,
    lx.DiagonalLinearOperator,
    lx.MatrixLinearOperator,
    lx.TridiagonalLinearOperator,
    Kronecker,
    BlockTriDiag,
    LowerBlockTriDiag,
    UpperBlockTriDiag,
    KroneckerSum,
    SparseOperator,
    SpectralFunction,
    SumOfKroneckers,
    Permutation,
)


def diagonal_is_exact(operator: lx.AbstractLinearOperator) -> bool:
    """Whether `matrix_free_diag` gives the operator's exact diagonal.

    Args:
        operator: Operator B, walked through tags, negations, scalings,
            sums, `BlockDiag`, the base of a `LowRankUpdate` and the base of
            a `MaskedOperator` with one mask for rows and columns.

    Returns:
        ``True`` when every leaf has a cheap exact diagonal.
    """
    if isinstance(operator, lx.TaggedLinearOperator | lx.NegLinearOperator):
        return diagonal_is_exact(operator.operator)
    if isinstance(operator, lx.MulLinearOperator | lx.DivLinearOperator):
        return diagonal_is_exact(operator.operator)
    if isinstance(operator, lx.AddLinearOperator):
        return diagonal_is_exact(operator.operator1) and diagonal_is_exact(
            operator.operator2
        )
    if isinstance(operator, BlockDiag):
        return all(diagonal_is_exact(op) for op in operator.operators)
    if isinstance(operator, LowRankUpdate):
        return diagonal_is_exact(operator.base)
    if isinstance(operator, MaskedOperator):
        return operator._is_principal and diagonal_is_exact(operator.base)
    if isinstance(operator, HadamardProduct):
        return diagonal_is_exact(operator.operator)
    if isinstance(operator, InterpolatedOperator):
        return has_submatrix_rule(operator.base_operator)
    return isinstance(operator, _CHEAP_DIAGONAL)


def matrix_free_diag(
    operator: lx.AbstractLinearOperator,
    *,
    estimate: bool,
    num_probes: int = 20,
    key: jax.Array | None = None,
) -> Float[Array, " n"]:
    """Diagonal diag(A) of an operator without materialising it (gh-361).

        diag(A)_i = A_ii = (A eᵢ)ᵢ

    Stored and structured parts (`MatrixLinearOperator`, `Kronecker`, ...)
    give their exact diagonal through `diag`, also inside sums, scalings,
    tags, `BlockDiag`, `LowRankUpdate` and a `MaskedOperator` that keeps the
    same rows and columns. A matrix-free part, such as a bare
    `FunctionLinearOperator`, is never formed: with ``estimate=True`` its
    diagonal is a Hutchinson estimate from N_probe matvecs, otherwise it is
    read off one matvec per unit vector eᵢ, exact in O(N) memory but N
    matvecs.

    Algorithm:
        1. Recurse through tags, sums, scalings, negations, block-diagonal
           operators, the base of a low-rank update and a masked base with a
           cheap diagonal.
        2. Read the exact diagonal of a stored or structured part with
           `diag`.
        3. Estimate or read a matrix-free part from matvecs.

    Args:
        operator: The square operator A.
        estimate: Estimate matrix-free diagonals instead of reading them.
        num_probes: Number of probes N_probe for the estimate.
        key: PRNG key for the estimate. ``None`` means ``PRNGKey(0)``.

    Returns:
        The diagonal diag(A).

    Examples:
        A matrix-free operator read one unit vector at a time:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from gaussx_linalg._primitives._diag import matrix_free_diag
        >>> matrix = jnp.array([[2.0, 1.0], [1.0, 3.0]])
        >>> structure = jax.ShapeDtypeStruct((2,), matrix.dtype)
        >>> A = lx.FunctionLinearOperator(lambda v: matrix @ v, structure)
        >>> [float(v) for v in matrix_free_diag(A, estimate=False)]
        [2.0, 3.0]
    """

    def recurse(part):
        return matrix_free_diag(part, estimate=estimate, num_probes=num_probes, key=key)

    if isinstance(operator, lx.TaggedLinearOperator):
        return recurse(operator.operator)
    if isinstance(operator, lx.AddLinearOperator):
        # diag(A + B) = diag(A) + diag(B)
        return recurse(operator.operator1) + recurse(operator.operator2)
    if isinstance(operator, lx.MulLinearOperator):
        # diag(c A) = c diag(A)
        return operator.scalar * recurse(operator.operator)
    if isinstance(operator, lx.DivLinearOperator):
        # diag(A / c) = diag(A) / c
        return recurse(operator.operator) / operator.scalar
    if isinstance(operator, lx.NegLinearOperator):
        # diag(−A) = −diag(A)
        return -recurse(operator.operator)
    if isinstance(operator, BlockDiag):
        # diag(blockdiag(A_1, …, A_D)) = [diag(A_1); …; diag(A_D)]
        return jnp.concatenate([recurse(block) for block in operator.operators])
    if isinstance(operator, LowRankUpdate):
        # diag(A₀) + ∑_k U_ik d_k V_ik
        return _diag_low_rank(operator, recurse(operator.base))
    if isinstance(operator, MaskedOperator) and diagonal_is_exact(operator):
        # diag(A₀[m, m]) = diag(A₀)[m]
        return _keep_rows(operator, recurse(operator.base))
    if isinstance(operator, HadamardProduct):
        # diag(A ∘ B) = diag(A) ∘ diag(B)
        return recurse(operator.operator) * operator.low_rank_diagonal()
    if isinstance(operator, _CHEAP_DIAGONAL) or (
        isinstance(operator, InterpolatedOperator) and diagonal_is_exact(operator)
    ):
        return diag(operator)
    if estimate:
        return _diag_stochastic(operator, num_probes, key, "signs")
    return _diag_by_unit_vectors(operator)


def _diag_by_unit_vectors(operator: lx.AbstractLinearOperator) -> Float[Array, " n"]:
    """Diagonal read off one matvec per unit vector: exact, O(N) memory.

        A_ii = (A eᵢ)ᵢ

    Args:
        operator: The square operator A, used through matvecs only.

    Returns:
        The exact diagonal diag(A), after N matvecs.
    """
    size = operator.in_size()
    dtype = operator.in_structure().dtype

    def entry(index):
        # eᵢ
        unit = jnp.zeros(size, dtype=dtype).at[index].set(1.0)
        # (A eᵢ)ᵢ
        return operator.mv(unit)[index]

    return jax.lax.map(entry, jnp.arange(size))
