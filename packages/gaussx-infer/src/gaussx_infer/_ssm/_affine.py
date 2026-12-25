"""Every state of a time-varying affine recursion, by a loop or a scan.

The recursion is x_t = F_t x_t−1 + c_t, optionally with a covariance
P_t = F_t P_t−1 F_tᵀ + C_t beside it. Step t is the affine map (F_t, c_t),
and composing affine maps is associative, so all the states also come from
one `jax.lax.associative_scan` (Särkkä & García-Fernández 2021). The rule
of composition is `gaussx_infer._ssm._scan_elements._affine_combine`, which
the parallel RTS smoother uses too.
"""

from __future__ import annotations

from typing import overload

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from gaussx_infer._ssm._kalman import _kalman_predict
from gaussx_infer._ssm._scan_elements import _affine_combine


def _affine_step(
    transition_t: Float[Array, "N N"],
    offset_t: Float[Array, " N"],
    noise_t: Float[Array, "N N"] | None,
    state: Float[Array, " N"],
    covariance: Float[Array, "N N"] | None,
) -> tuple[Float[Array, " N"], Float[Array, "N N"] | None]:
    """One step of the recursion.

        x_t = F_t x_t−1 + c_t,    P_t = F_t P_t−1 F_tᵀ + C_t

    Args:
        transition_t: Matrix F_t.
        offset_t: Offset c_t.
        noise_t: Covariance C_t, or ``None`` to carry no covariance.
        state: State x_t−1.
        covariance: Covariance P_t−1; ``None`` when ``noise_t`` is.

    Returns:
        Tuple of x_t and P_t, the second ``None`` when ``noise_t`` is.
    """
    if noise_t is None or covariance is None:
        # x_t = F_t x_t−1 + c_t
        return transition_t @ state + offset_t, None
    # F_t x_t−1 and P_t = F_t P_t−1 F_tᵀ + C_t
    propagated, next_covariance = _kalman_predict(
        state, covariance, transition_t, noise_t, transition_op=None
    )
    # x_t = F_t x_t−1 + c_t
    return propagated + offset_t, next_covariance


@overload
def affine_recursion(
    transition: Float[Array, "T N N"],
    offset: Float[Array, "T N"],
    init: Float[Array, " N"],
    *,
    noise: None = None,
    init_cov: None = None,
    reverse: bool = False,
    parallel: bool = False,
) -> Float[Array, "T N"]: ...


@overload
def affine_recursion(
    transition: Float[Array, "T N N"],
    offset: Float[Array, "T N"],
    init: Float[Array, " N"],
    *,
    noise: Float[Array, "T N N"],
    init_cov: Float[Array, "N N"] | None = None,
    reverse: bool = False,
    parallel: bool = False,
) -> tuple[Float[Array, "T N"], Float[Array, "T N N"]]: ...


def affine_recursion(
    transition: Float[Array, "T N N"],
    offset: Float[Array, "T N"],
    init: Float[Array, " N"],
    *,
    noise: Float[Array, "T N N"] | None = None,
    init_cov: Float[Array, "N N"] | None = None,
    reverse: bool = False,
    parallel: bool = False,
) -> Float[Array, "T N"] | tuple[Float[Array, "T N"], Float[Array, "T N N"]]:
    """All states of the affine recursion x_t = F_t x_t−1 + c_t.

        x_t = F_t x_t−1 + c_t,    P_t = F_t P_t−1 F_tᵀ + C_t,    t = 1, …, T

    The covariance P_t is carried only when ``noise`` is given: it is the
    covariance of x_t when step t also adds independent noise 𝒩(0, C_t).
    With ``reverse=True`` the recursion runs from the end,
    x_t = F_t x_t+1 + c_t, started from x_T+1 = ``init``.

    Algorithm:
        1. Sequential: one `jax.lax.scan`, O(T D_x²) work, or O(T D_x³)
           with a covariance.
        2. Parallel: fold x₀ into the first map, (0, F₁ x₀ + c₁), and
           compose all prefixes of the maps with
           (F_a, c_a) ⊗ (F_b, c_b) = (F_b F_a, F_b c_a + c_b), where a is
           the earlier map, in one `jax.lax.associative_scan`: O(T D_x³)
           work at O(log T) depth. The offset of prefix t is x_t.

    Note:
        The sequential path is the right default on a CPU. The parallel one
        is for an accelerator and a small state, up to a few tens. It forms
        products of many F_t, which overflow when the recursion is unstable
        over the window even where the states themselves stay finite. That
        shows as non-finite states; nothing is checked here.

    Args:
        transition: Matrices F_t, stacked over time.
        offset: Offsets c_t, stacked over time.
        init: State x₀ before the first step, or x_T+1 after the last one
            with ``reverse=True``.
        noise: Covariances C_t, stacked over time. ``None`` carries no
            covariance.
        init_cov: Covariance P₀ of ``init``; zero when ``None``. It needs
            ``noise``.
        reverse: Run from the last step to the first. The output keeps the
            order of the input: row t is x_t either way.
        parallel: Use the associative scan.

    Returns:
        The states x_t, stacked over time, or the tuple of the states and
        their covariances P_t when ``noise`` is given.

    Raises:
        ValueError: If ``init_cov`` is given without ``noise``.

    Examples:
        A running sum, forward and from the end:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> transition = jnp.ones((3, 1, 1))
        >>> offset = jnp.array([[1.0], [2.0], [3.0]])
        >>> states = gaussx_infer.affine_recursion(transition, offset, jnp.zeros(1))
        >>> states[:, 0].tolist()
        [1.0, 3.0, 6.0]
        >>> gaussx_infer.affine_recursion(
        ...     transition, offset, jnp.zeros(1), reverse=True, parallel=True
        ... )[:, 0].tolist()
        [6.0, 5.0, 3.0]

        With noise the covariance comes too, here of a random walk:

        >>> states, covs = gaussx_infer.affine_recursion(
        ...     transition, offset, jnp.zeros(1), noise=jnp.ones((3, 1, 1))
        ... )
        >>> covs[:, 0, 0].tolist()
        [1.0, 2.0, 3.0]
    """
    if noise is None and init_cov is not None:
        raise ValueError("init_cov needs noise: without it no covariance is carried.")
    # One floating dtype for all of them, which the carry and the folded first
    # map must share; the Python float turns integers into the default float.
    given = [x for x in (transition, offset, init, noise, init_cov) if x is not None]
    dtype = jnp.result_type(*given, float)
    transition, offset, init = (
        jnp.asarray(x, dtype) for x in (transition, offset, init)
    )
    if noise is not None:
        noise = jnp.asarray(noise, dtype)
        init_cov = (
            jnp.zeros(noise.shape[1:], dtype)
            if init_cov is None
            else jnp.asarray(init_cov, dtype)
        )

    if reverse:
        # x_t = F_t x_t+1 + c_t is the forward recursion on the flipped steps
        transition, offset = transition[::-1], offset[::-1]
        noise = None if noise is None else noise[::-1]

    if parallel and offset.shape[0] > 0:
        # (x₁, P₁), into which x₀ and P₀ are folded
        first_state, first_covariance = _affine_step(
            transition[0],
            offset[0],
            None if noise is None else noise[0],
            init,
            init_cov,
        )
        elements = (
            transition.at[0].set(0.0),
            offset.at[0].set(first_state),
            None if noise is None else noise.at[0].set(first_covariance),
        )
        _, states, covariances = jax.lax.associative_scan(_affine_combine, elements)
    else:

        def step(carry, inputs):
            new_carry = _affine_step(*inputs, *carry)
            return new_carry, new_carry

        _, (states, covariances) = jax.lax.scan(
            step, (init, init_cov), (transition, offset, noise)
        )

    if reverse:
        states = states[::-1]
        covariances = None if covariances is None else covariances[::-1]
    return states if covariances is None else (states, covariances)
