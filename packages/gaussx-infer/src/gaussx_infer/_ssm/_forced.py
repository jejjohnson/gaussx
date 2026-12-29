"""The response of an SDE kernel's drift to a known input.

A kernel is the output of dx(t) = F_c x(t) dt + L_c db(t). Beside the unknown
noise, the same drift can be driven by an input u(t) that was measured:

    dx/dt = F_c x(t) + B u(t),    x(t_1) = 0.

By linearity the forced process is this response plus the zero-mean process
of the kernel, so H x(t) is the mean of the GP (Álvarez, Luengo and Lawrence
2009, latent force models, with the force known).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum, rearrange
from gaussx_infer._ssm._affine import affine_recursion
from gaussx_infer._ssm._sde_kernel import SDEKernel


def sde_forced_response(
    kernel: SDEKernel,
    forcing_times: Float[Array, " T"],
    forcing: Float[Array, "T U"] | Float[Array, " T"],
    times: Float[Array, " M"],
    *,
    input_matrix: Float[Array, "d U"] | None = None,
    parallel: bool = False,
) -> Float[Array, "M d"]:
    """State of a kernel's SDE driven by a known input, at any times.

        dx/dt = F_c x(t) + B u(t),    x(t_1) = 0,
        u(t) = u_k  for  t_k ≤ t < t_k+1

    The input is held constant from each of its times to the next, and the
    last value is held after the last time. Before the first time the state
    is zero. H x(t) is the mean of the GP that this input drives.

    Algorithm:
        1. One matrix exponential per step gives the exact pair (F_k, Γ_k),
           exp([[F_c, B], [0, 0]] Δt_k) = [[F_k, Γ_k], [0, I]]. It needs no
           inverse of F_c, so an integrator works too.
        2. `gaussx_infer.affine_recursion` runs x_k+1 = F_k x_k + Γ_k u_k.
        3. Each query time takes one more step from the last forcing time
           before it.

    Cost O((T + M) (D_x + D_u)³).

    Args:
        kernel: Kernel that gives the drift F_c.
        forcing_times: Times t_1:T of the input, strictly increasing.
        forcing: Input u_1:T, one row per time, or a vector for one input.
        times: Query times, in any order.
        input_matrix: Matrix B that carries the input into the state.
            ``None`` uses the kernel's L_c, so the input enters where the
            white noise does; its columns must then match those of the
            input.
        parallel: Run the recursion as an associative scan.

    Returns:
        The states x(t), one row per query time.

    Raises:
        ValueError: If ``forcing`` does not hold one row per forcing time, or
            its number of inputs does not match the matrix B.

    Examples:
        A constant wind on a current with a memory of 2 days: the current
        approaches 2 as 2 (1 − exp(−t/2)).

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> kernel = gaussx_infer.MaternSDE(
        ...     variance=jnp.asarray(1.0), lengthscale=jnp.asarray(2.0), order=0
        ... )
        >>> days = jnp.arange(4.0)
        >>> states = gaussx_infer.sde_forced_response(
        ...     kernel, days, jnp.ones(4), jnp.array([-1.0, 2.0, 40.0])
        ... )
        >>> [round(float(x), 3) for x in states[:, 0]]
        [0.0, 1.264, 2.0]
    """
    params = kernel.sde_params()
    drift = params.F
    gain = params.L if input_matrix is None else jnp.asarray(input_matrix)
    forcing_times, forcing = jnp.asarray(forcing_times), jnp.asarray(forcing)
    if forcing.ndim == 1:
        forcing = rearrange(forcing, "time -> time 1")
    expected = (forcing_times.shape[0], gain.shape[1])
    if forcing.shape != expected:
        raise ValueError(
            f"forcing must have one row per forcing time and one column per "
            f"column of the input matrix, shape {expected}, got {forcing.shape}."
        )
    times = jnp.asarray(times)
    state_size, n_inputs = gain.shape
    # b = max |B|. The exponential sees B/b, so the units of the input do not
    # set how far it has to scale down.
    size = jnp.max(jnp.abs(jax.lax.stop_gradient(gain)))
    size = jnp.where(size > 0, size, 1.0)
    gain, forcing = gain / size, forcing * size
    # M = [[F_c, B/b], [0, 0]]
    generator = jnp.pad(jnp.concatenate([drift, gain], axis=1), ((0, n_inputs), (0, 0)))

    def step(
        dt: Float[Array, ""], held: Float[Array, " U"]
    ) -> tuple[Float[Array, "d d"], Float[Array, " d"]]:
        # [[F_k, Γ_k], [0, I]] = exp(M Δt)
        block = jsl.expm(generator * dt)
        # F_k,  Γ_k u_k = (Γ_k/b) (b u_k)
        return block[:state_size, :state_size], block[:state_size, state_size:] @ held

    # x_1 = 0, and x_k+1 = F_k x_k + Γ_k u_k
    start = jnp.zeros(state_size, dtype=jnp.result_type(generator, forcing))
    transitions, offsets = jax.vmap(step)(jnp.diff(forcing_times), forcing[:-1])
    later = affine_recursion(transitions, offsets, start, parallel=parallel)
    states = jnp.concatenate([jnp.zeros_like(start, shape=(1, state_size)), later])

    # The last forcing time at or before each query time
    last = jnp.searchsorted(forcing_times, times, side="right") - 1
    before = last < 0
    last = jnp.maximum(last, 0)
    elapsed = jnp.where(before, 0.0, times - forcing_times[last])
    transitions, offsets = jax.vmap(step)(elapsed, forcing[last])
    # x(t) = F(t − t_k) x_k + Γ(t − t_k) u_k; zero where t < t_1, as x_1 = 0
    return (
        einsum(transitions, states[last], "query state col, query col -> query state")
        + offsets
    )
