"""UDL factorisation Λ_x = U D Uᵀ of block-tridiagonal precision matrices.

U is unit upper block-bidiagonal and D block-diagonal: the banded analogue of
an L D Lᵀ decomposition, computed last block first. Unlike the Cholesky
factor from `gaussx.cholesky`, its blocks have a physical reading: for a
Gauss-Markov chain they are the transitions and model-error precisions of
the state-space model whose joint precision is Λ_x.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float

from gaussx._einx import rearrange
from gaussx._linalg._udl import UDLDecomposition


def _cho_solve(chol: Float[Array, "d d"], rhs: Array) -> Array:
    """Solve A v = b from the lower Cholesky factor L_A of A.

    Args:
        chol: Lower Cholesky factor L_A, with L_A L_Aᵀ = A.
        rhs: Right-hand side b, a vector or a matrix.

    Returns:
        The solution v = A⁻¹ b.
    """
    # v = (L_A L_Aᵀ)⁻¹ b
    return jsl.cho_solve((chol, True), rhs)


def _cho_inv(chol: Float[Array, "d d"]) -> Float[Array, "d d"]:
    """Inverse A⁻¹ from the lower Cholesky factor L_A of A.

    Args:
        chol: Lower Cholesky factor L_A.

    Returns:
        The dense inverse A⁻¹.
    """
    identity = jnp.eye(chol.shape[0], dtype=chol.dtype)
    # A⁻¹ = (L_A L_Aᵀ)⁻¹ I
    return _cho_solve(chol, identity)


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
        >>> import gaussx
        >>> diag = jnp.broadcast_to(2.0 * jnp.eye(2), (4, 2, 2))
        >>> sub = jnp.broadcast_to(-0.5 * jnp.eye(2), (3, 2, 2))
        >>> udl = gaussx.udl_decomposition(gaussx.BlockTriDiag(diag, sub))
        >>> transitions, covariances, chols = gaussx.udl_to_ssm_params(udl)
        >>> transitions.shape, covariances.shape
        ((3, 2, 2), (4, 2, 2))

        The chain round-trips through `udl_from_ssm_params`:

        >>> rebuilt = gaussx.udl_from_ssm_params(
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
        >>> import gaussx
        >>> transitions = jnp.broadcast_to(0.9 * jnp.eye(2), (3, 2, 2))
        >>> process_noise = jnp.broadcast_to(0.1 * jnp.eye(2), (3, 2, 2))
        >>> udl = gaussx.udl_from_ssm_params(transitions, process_noise, jnp.eye(2))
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
