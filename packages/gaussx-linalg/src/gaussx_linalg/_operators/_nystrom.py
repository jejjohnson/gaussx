"""Randomized Nyström approximation of a PSD operator A, as a `LowRankUpdate`.

The factors (U, γ̂) of Â = U diag(γ̂) Uᵀ come from `nystrom_factors`, which reaches
A through matvecs only; this module wraps them in the operator.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx

from gaussx_linalg._operators._low_rank_update import (
    LowRankUpdate,
    svd_low_rank_plus_diag,
)
from gaussx_sketch._randomized._nystrom import nystrom_factors


def randomized_nystrom(
    op: lx.AbstractLinearOperator,
    rank: int,
    *,
    oversample: int = 0,
    key: jax.Array | None = None,
) -> LowRankUpdate:
    """Randomized Nyström approximation Â = U diag(γ̂) Uᵀ of a PSD A.

        Â = (A Ω) (Ωᵀ A Ω)⁺ (A Ω)ᵀ,   0 ⪯ Â ⪯ A

    It costs one pass (ℓ = k + p matvecs) and, for the same ℓ, is more accurate than
    the Rayleigh-Ritz approximation Q Qᵀ A Q Qᵀ of `randomized_eigh`.

    The shift ν only stabilises the small Cholesky (it keeps float32 finite) and is
    subtracted again in step 4. With ``oversample > 0`` the top k eigenpairs of the
    rank-ℓ approximation are kept.

    The result is an orthonormal `LowRankUpdate` with a zero diagonal base, so the
    same factors on a σ² I base (`gaussx_linalg.svd_low_rank_plus_diag`) give Â + σ² I,
    whose `gaussx_linalg.solve`, `gaussx_linalg.logdet` and the rest dispatch through
    the Woodbury rules. Randomized methods target the **top** of the spectrum; A must be
    PSD (for symmetric indefinite A use `randomized_eigh`).

    Algorithm:
        1. Orthonormalise a Gaussian draw into Ω.
        2. Sketch Y = A Ω and set the shift ν = √N ε ‖Y‖₂.
        3. Shift Y_ν = Y + ν Ω, factor C Cᵀ = Ωᵀ Y_ν and solve B = Y_ν C⁻ᵀ.
        4. Take B = U diag(s) (…)ᵀ and keep γ̂ = max(s² − ν, 0) for the top k.

    Args:
        op: PSD operator A of size N × N; may be matrix-free (touched only through
            ``mv``, vmapped over the ℓ columns).
        rank: Number of eigenpairs k to return.
        oversample: Extra columns p; ℓ = k + p, capped at N.
        key: PRNG key for the Gaussian test matrix. ``None`` means
            ``jax.random.PRNGKey(0)``.

    Returns:
        ``LowRankUpdate(base=0, U=U, d=γ̂, V=U, orthonormal=True)``, tagged symmetric
        and PSD, with U of size N × k and γ̂ descending.

    Raises:
        ValueError: On a non-positive ``rank``, a negative ``oversample``, or a
            non-square operator.

    Examples:
        A rank-four PSD matrix is recovered:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> factor = jr.normal(jr.key(0), (50, 4))
        >>> matrix = einx.dot("row r, col r -> row col", factor, factor)
        >>> op = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        >>> approximation = gaussx_linalg.randomized_nystrom(
        ...     op, 4, oversample=2, key=jr.key(1)
        ... )
        >>> approximation.U.shape, approximation.d.shape
        ((50, 4), (4,))
        >>> bool(jnp.allclose(approximation.as_matrix(), matrix, atol=1e-3))
        True

        Add the noise and solve with the Woodbury identity:

        >>> noisy = gaussx_linalg.svd_low_rank_plus_diag(
        ...     jnp.full(50, 0.1),
        ...     approximation.U,
        ...     approximation.d,
        ...     approximation.U,
        ...     psd=True,
        ... )
        >>> gaussx_linalg.solve(noisy, jnp.ones(50)).shape
        (50,)

        A negative ``oversample`` is rejected:

        >>> gaussx_linalg.randomized_nystrom(op, 4, oversample=-1)
        Traceback (most recent call last):
        ...
        ValueError: oversample must be non-negative, got -1.

    References:
        Tropp, J. A., Yurtsever, A., Udell, M. & Cevher, V. (2017), Algorithm 3.
    """
    if rank >= 1 and oversample >= 0 and op.in_size() != op.out_size():
        raise ValueError(
            "randomized_nystrom needs a square operator, "
            f"got {op.out_size()}x{op.in_size()}."
        )
    # U and γ̂ of Â = U diag(γ̂) Uᵀ
    eigenvectors, eigenvalues = nystrom_factors(
        op, rank, oversample=oversample, key=key
    )
    # 0, the diagonal base
    zeros = jnp.zeros(op.in_size(), dtype=op.in_structure().dtype)
    # V is U (the same object), so the update is symmetric and PSD-tagged.
    return svd_low_rank_plus_diag(
        zeros, eigenvectors, eigenvalues, eigenvectors, psd=True
    )
