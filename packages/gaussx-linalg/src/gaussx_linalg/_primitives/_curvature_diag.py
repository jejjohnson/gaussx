"""Diagonals of curvature matrices: diag(Jᵀ J) and a stochastic diag(∇²).

J is a Jacobian and ∇² the Hessian of a scalar function, reached only through
Hessian-vector products.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from gaussx_linalg._einx import reduce


def ggn_diagonal(
    jacobian: Float[Array, "N d"],
) -> Float[Array, " d"]:
    """Diagonal of the generalized Gauss-Newton matrix J_hᵀ J_h.

        [diag(J_hᵀ J_h)]_d = ∑ₙ [J_h]²_n,d

    Always non-negative, so a precision update built on it stays PSD.

    Args:
        jacobian: Jacobian J_h with one row per observation.

    Returns:
        The diagonal of J_hᵀ J_h.

    Examples:
        >>> import jax.numpy as jnp
        >>> jacobian = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        >>> bool(jnp.allclose(ggn_diagonal(jacobian), jnp.array([10.0, 20.0])))
        True
    """
    # [J_h]²_n,d
    squared = jacobian**2
    # ∑ₙ [J_h]²_n,d
    return reduce(squared, "obs state -> state", "sum")


def hutchinson_hessian_diag(
    hvp_fn: Callable[[Float[Array, " d"]], Float[Array, " d"]],
    key: jax.Array,
    d: int,
    n_samples: int = 1,
    dtype: DTypeLike | None = None,
) -> Float[Array, " d"]:
    """Stochastic Hessian diagonal by Hutchinson with Rademacher probes.

        diag(∇²_x) = 𝔼[v ⊙ (∇²_x v)],   v_d = ±1 with equal probability

    Algorithm:
        1. Split ``key`` into one key per probe.
        2. Draw each probe v⁽ᵉ⁾ and form v⁽ᵉ⁾ ⊙ (∇²_x v⁽ᵉ⁾).
        3. Average over the probes.

    Args:
        hvp_fn: Hessian-vector product v ↦ ∇²_x v.
        key: PRNG key for the probes.
        d: Length D_x of the probes.
        n_samples: Number of probes N_ℰ.
        dtype: Floating-point dtype of the probes; ``None`` is the current JAX
            default.

    Returns:
        The estimated diagonal of ∇²_x.

    Examples:
        A single probe is already exact on a diagonal Hessian:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> diagonal = jnp.array([1.0, 2.0, 3.0])
        >>> estimate = hutchinson_hessian_diag(
        ...     lambda v: diagonal * v, jr.key(0), 3
        ... )
        >>> bool(jnp.allclose(estimate, diagonal))
        True

        Several probes average to the same diagonal:

        >>> estimate = hutchinson_hessian_diag(
        ...     lambda v: diagonal * v, jr.key(1), 3, n_samples=4
        ... )
        >>> estimate.shape
        (3,)
    """
    probe_dtype = jnp.dtype(jnp.asarray(0.0).dtype if dtype is None else dtype)

    def _single_probe(probe_key: jax.Array) -> Float[Array, " d"]:
        # v_d = ±1
        probe = jnp.where(
            jax.random.bernoulli(probe_key, shape=(d,)),
            jnp.array(1.0, dtype=probe_dtype),
            jnp.array(-1.0, dtype=probe_dtype),
        )
        # v ⊙ (∇²_x v)
        return probe * hvp_fn(probe)

    keys = jax.random.split(key, n_samples)
    estimates = jax.vmap(_single_probe)(keys)
    # jnp, not einx: einx cannot resolve an empty ensemble (N_ℰ = 0).
    # 𝔼[v ⊙ (∇²_x v)] ≈ (1 / N_ℰ) ∑ₑ v⁽ᵉ⁾ ⊙ (∇²_x v⁽ᵉ⁾)
    return jnp.mean(estimates, axis=0)
