"""UDL factorisation Λ_x = U D Uᵀ of block-tridiagonal precision matrices.

U is unit upper block-bidiagonal and D block-diagonal: the banded analogue of
an L D Lᵀ decomposition, computed last block first. Unlike the Cholesky
factor from `gaussx_linalg.cholesky`, its blocks have a physical reading: for a
Gauss-Markov chain they are the transitions and model-error precisions of
the state-space model whose joint precision is Λ_x.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from gaussx_infer._einx import rearrange
from gaussx_linalg._linalg._udl import UDLDecomposition, _cho_inv


def udl_to_ssm_params(
    udl: UDLDecomposition,
) -> tuple[
    Float[Array, "Tm1 d d"],
    Float[Array, "T d d"],
    Float[Array, "T d d"],
]:
    """Read the equivalent Gauss-Markov chain off a `UDLDecomposition`.

        F_t = −U_tᵀ,   Σ_η,t = D_t⁻¹ (t ≥ 1),   Σ_x,0 = D_0⁻¹

    for the chain x₀ ~ 𝒩(μ_x,0, Σ_x,0), x_t+1 = F_t x_t + η_t+1 with
    η_t+1 ~ 𝒩(0, Σ_η,t+1), whose precision is Λ_x = U D Uᵀ: the factors
    are the state-space model. The returned covariances stack the two:
    ``Q[0]`` is Σ_x,0 and ``Q[t]`` for t ≥ 1 is Σ_η,t, the model error
    entering x_t (``Q[1:]`` is the `pyrox_gauss.MarkovGaussian` layout).

    Args:
        udl: Factorisation of the chain's precision Λ_x.

    Returns:
        Tuple ``(A, Q, chol_Q)``: the transitions F_t, the stacked
        covariances [Σ_x,0; Σ_η,1:T−1] and their lower Cholesky factors.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> import gaussx_infer
        >>> diag = jnp.broadcast_to(2.0 * jnp.eye(2), (4, 2, 2))
        >>> sub = jnp.broadcast_to(-0.5 * jnp.eye(2), (3, 2, 2))
        >>> udl = gaussx_linalg.udl_decomposition(gaussx_linalg.BlockTriDiag(diag, sub))
        >>> transitions, covariances, chols = gaussx_infer.udl_to_ssm_params(udl)
        >>> transitions.shape, covariances.shape
        ((3, 2, 2), (4, 2, 2))

        The chain round-trips through `udl_from_ssm_params`:

        >>> rebuilt = gaussx_infer.udl_from_ssm_params(
        ...     transitions, covariances[1:], covariances[0]
        ... )
        >>> bool(jnp.allclose(rebuilt.D_diag, udl.D_diag, atol=1e-5))
        True
    """
    # F_t = −U_tᵀ
    transitions = -udl.U_sub
    # [Σ_x,0; Σ_η,t] = D_t⁻¹
    covariances = jax.vmap(_cho_inv)(udl.chol_D)
    # L_Σ,t L_Σ,tᵀ = D_t⁻¹
    chols = jnp.linalg.cholesky(covariances)
    return transitions, covariances, chols


def udl_from_ssm_params(
    A: Float[Array, "Tm1 d d"],
    Q: Float[Array, "Tm1 d d"],
    P0: Float[Array, "d d"],
) -> UDLDecomposition:
    """Build the `UDLDecomposition` of a Gauss-Markov chain's precision.

        U_tᵀ = −F_t,   D_t = Σ_η,t⁻¹ (t ≥ 1),   D_0 = Σ_x,0⁻¹

    The inverse of `udl_to_ssm_params`: the factors are set directly, so
    the chain's block-tridiagonal precision Λ_x is available through
    `UDLDecomposition.as_block_tridiag` without ever factorising it.

    Args:
        A: Transitions F_t, with ``A[t]`` mapping x_t to x_t+1.
        Q: Model-error covariances, with ``Q[t]`` = Σ_η,t+1 driving x_t+1
            (the `pyrox_gauss.MarkovGaussian` layout).
        P0: Prior covariance Σ_x,0 of the initial state x₀.

    Raises:
        ValueError: If ``Q`` does not have one block per transition.

    Returns:
        The factorisation of the chain's precision Λ_x.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> transitions = jnp.broadcast_to(0.9 * jnp.eye(2), (3, 2, 2))
        >>> process_noise = jnp.broadcast_to(0.1 * jnp.eye(2), (3, 2, 2))
        >>> udl = gaussx_infer.udl_from_ssm_params(
        ...     transitions, process_noise, jnp.eye(2)
        ... )
        >>> udl.num_blocks, udl.block_size
        (4, 2)
        >>> bool(jnp.allclose(udl.U_sub, -transitions))
        True
    """
    if Q.shape[0] != A.shape[0]:
        msg = (
            f"udl_from_ssm_params: expected {A.shape[0]} transition-noise blocks "
            f"to match A, got {Q.shape[0]}."
        )
        raise ValueError(msg)
    # [Σ_x,0; Σ_η,1:T−1]
    Q = jnp.concatenate([rearrange(P0, "row col -> 1 row col"), Q])
    # L_Σ,t L_Σ,tᵀ = [Σ_x,0; Σ_η,t]
    chol_covariances = jnp.linalg.cholesky(Q)
    # D_t = [Σ_x,0; Σ_η,t]⁻¹
    factors = jax.vmap(_cho_inv)(chol_covariances)
    # L_D,t L_D,tᵀ = D_t
    chols = jnp.linalg.cholesky(factors)
    # U_tᵀ = −F_t
    return UDLDecomposition(U_sub=-A, D_diag=factors, chol_D=chols)
