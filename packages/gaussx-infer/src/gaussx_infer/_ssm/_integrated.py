"""A linear SDE with running integrals of its output beside its state.

An observation that averages the process over a window [a, b] is not a
linear function of the state at any one time. It becomes one when the state
also carries the integral of the output: with z(a) = 0, the average is
z(b) / (b − a) (Rubenzahl, Hattori, Särkkä et al., arXiv 2601.02527). For
dx(t) = F_c x(t) dt + L_c db(t) with output f(t) = H x(t), one integral per
sensor gives the state x̃ = (x, z_1, …, z_S) with dz_s = H x dt.

The integral grows without bound, so the augmented SDE has no stationary
distribution and its noise cannot come from Σ_x,∞ − F Σ_x,∞ Fᵀ.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum, rearrange, repeat
from gaussx_infer._ssm._composition import SumSDE
from gaussx_infer._ssm._discretise import discretize_mfd
from gaussx_infer._ssm._matern import MaternSDE
from gaussx_infer._ssm._sde_kernel import (
    SDEKernel,
    SDEParams,
    _diffusion_covariance,
)
from gaussx_linalg._linalg._symmetrize import symmetrize


# Steps of up to this many decay times 1/λ use the matrix exponential, longer
# ones the closed form. The closed form subtracts terms of order one, so its
# noise loses digits as the step shrinks: at Δt = 0.1/λ the Matérn-5/2 one is
# wrong by 4e-7 in float64 and has no digit left in float32. The exponential
# loses them as the step grows, and raises in the end. Against a 60-digit
# reference the two errors cross near 2/λ for all three orders, at 7e-15 or
# less in float64 and 3e-6 or less in float32.
_MATERN_LONG_STEP = 2.0


def _one_integral(
    params: SDEParams,
    dt: Float[Array, ""],
) -> tuple[Float[Array, "D1 D1"], Float[Array, "D1 D1"]]:
    """Discretise the SDE with one integral state, by matrix fractions.

        F̃_c = [[F_c, 0], [H, 0]],    B̃_c = blockdiag(L_c Q_c L_cᵀ, 0)

    Args:
        params: Parameters of the base SDE.
        dt: Step Δt.

    Returns:
        Tuple of F̃_t = exp(F̃_c Δt) and its model-noise covariance.
    """
    # F̃_c = [[F_c, 0], [H, 0]]
    drift = jnp.pad(jnp.concatenate([params.F, params.H]), ((0, 0), (0, 1)))
    # B̃_c = blockdiag(B_c, 0)
    diffusion = jnp.pad(_diffusion_covariance(params), (0, 1))
    return discretize_mfd(drift, diffusion, dt)


def _matern_long_step(
    kernel: MaternSDE,
    dt: Float[Array, ""],
) -> tuple[Float[Array, "D1 D1"], Float[Array, "D1 D1"]]:
    """Closed form of `_one_integral` for a Matérn SDE with rate λ = 1.

        E = exp(F_c Δt) = exp(−Δt) (I + N Δt + N² Δt²/2),    N = F_c + I
        M = ∫_0^Δt exp(F_c τ) dτ = F_c⁻¹ (E − I)
        J = ∫_0^Δt (Δt − τ) exp(F_c τ) dτ = F_c⁻¹ (M − Δt I)

    Every eigenvalue of F_c is −1, so N is nilpotent, N³ = 0, and
    F_c⁻¹ = −(I + N + N²). With x in its stationary distribution, the state
    after the step and the increment of the integral have the covariance

        S = [[Σ_x,∞, M Σ_x,∞ Hᵀ], [·, 2 H J Σ_x,∞ Hᵀ]],

    and the noise is what the state before the step does not explain,
    S − [E; H M] Σ_x,∞ [E; H M]ᵀ.

    Args:
        kernel: A Matérn kernel of order at most 2 with λ = 1.
        dt: Step Δt, in units of 1/λ.

    Returns:
        Tuple of the transition and the model-noise covariance.
    """
    params = kernel.sde_params()
    identity = jnp.eye(kernel.state_dim, dtype=params.F.dtype)
    # N = F_c + I
    nilpotent = params.F + identity
    # N²
    nilpotent_squared = nilpotent @ nilpotent
    # F_c⁻¹ = −(I + N + N²)
    drift_inverse = -(identity + nilpotent + nilpotent_squared)
    # E = exp(−Δt) (I + N Δt + N² Δt²/2)
    decay = jnp.exp(-dt)
    transition = (
        decay * identity
        + decay * dt * nilpotent
        + 0.5 * decay * dt * dt * nilpotent_squared
    )
    # M = F_c⁻¹ (E − I)
    integral = drift_inverse @ (transition - identity)
    # J = F_c⁻¹ (M − Δt I)
    double_integral = drift_inverse @ (integral - dt * identity)

    # Σ_x,∞
    stationary = kernel.initial_covariance()
    # Σ_x,∞ Hᵀ
    output_covariance = einsum(stationary, params.H, "state col, out col -> state out")
    # [E; H M]
    propagator = jnp.concatenate([transition, params.H @ integral])
    # M Σ_x,∞ Hᵀ
    cross_covariance = integral @ output_covariance
    # 2 H J Σ_x,∞ Hᵀ
    integral_variance = 2.0 * params.H @ double_integral @ output_covariance
    # S
    joint = jnp.block(
        [
            [stationary, cross_covariance],
            [rearrange(cross_covariance, "state out -> out state"), integral_variance],
        ]
    )
    # [E; H M] Σ_x,∞ [E; H M]ᵀ
    explained = einsum(
        propagator @ stationary, propagator, "row state, col state -> row col"
    )
    # [[E, 0], [H M, 1]]
    augmented = jnp.pad(propagator, ((0, 0), (0, 1))).at[-1, -1].set(1.0)
    return augmented, symmetrize(joint - explained)


def _matern_one_integral(
    kernel: MaternSDE,
    dt: Float[Array, ""],
) -> tuple[Float[Array, "D1 D1"], Float[Array, "D1 D1"]]:
    """Discretise a Matérn SDE with one integral state, for a step of any length.

    In the time unit 1/λ and the state unit D = σ_k diag(1, λ, λ², …) the
    SDE has no parameters left. The integral has the unit σ_k/λ, so with
    D̃ = diag(1, λ, …, λ^p, 1/λ)

        F̃_t = D̃ F̃(λΔt) D̃⁻¹,    Σ̃_η,t = σ_k² D̃ Σ̃_η(λΔt) D̃.

    The matrix exponential then sees λΔt alone, never a large λ^p or a
    step that is long only in the caller's unit of time.

    Args:
        kernel: The Matérn kernel, of order p.
        dt: Step Δt.

    Returns:
        Tuple of the transition and the model-noise covariance.
    """
    order = kernel.order
    dtype = jnp.result_type(kernel.variance, kernel.lengthscale, dt)
    # √(2p + 1), so λ = √(2p + 1) / ℓ
    root = jnp.asarray(math.sqrt(2.0 * order + 1.0), dtype=dtype)
    rate = root / kernel.lengthscale
    unit_kernel = MaternSDE(
        variance=jnp.ones((), dtype=dtype), lengthscale=root, order=order
    )

    # λΔt
    scaled_step = rate * dt
    is_long = scaled_step > _MATERN_LONG_STEP
    # Each branch gets a step it can handle, so the branch not taken is
    # finite and so is its gradient.
    short = _one_integral(
        unit_kernel.sde_params(), jnp.where(is_long, _MATERN_LONG_STEP, scaled_step)
    )
    long = _matern_long_step(
        unit_kernel, jnp.where(is_long, scaled_step, _MATERN_LONG_STEP)
    )
    transition = jnp.where(is_long, long[0], short[0])
    noise = jnp.where(is_long, long[1], short[1])

    # D̃ = diag(1, λ, …, λ^p, 1/λ)
    units = jnp.stack([rate**power for power in (*range(order + 1), -1)])
    # D̃_i / D̃_j
    ratio = einsum(units, 1.0 / units, "row, col -> row col")
    # σ_k² D̃_i D̃_j
    scale = kernel.variance * einsum(units, units, "row, col -> row col")
    return transition * ratio, noise * scale


def _sum_one_integral(
    kernel: SumSDE,
    dt: Float[Array, ""],
) -> tuple[Float[Array, "D1 D1"], Float[Array, "D1 D1"]]:
    """Discretise a sum with one integral state, component by component.

        z = ∑_i z^(i),    g_t = [g_t^(1), …, g_t^(n)]

    The components are independent, so their states stack, the noise of the
    integral is the sum of theirs, and its covariance with each state is that
    component's own. Each component keeps its own route, so a long gap is no
    harder for a sum of Matérn kernels than for one.

    Args:
        kernel: The sum.
        dt: Step Δt.

    Returns:
        Tuple of the transition and the model-noise covariance.
    """
    steps = [_single_integral(component, dt) for component in kernel.kernels]
    # F_t = blockdiag_i(F_t^(i)),  g_t = [g_t^(1), …, g_t^(n)]
    state_transition = jsl.block_diag(*(f[:-1, :-1] for f, _ in steps))
    integral_row = jnp.hstack([f[-1:, :-1] for f, _ in steps])
    transition = jnp.pad(
        jnp.concatenate([state_transition, integral_row]), ((0, 0), (0, 1))
    )
    # Cov(η_x) = blockdiag_i,  Cov(η_z, η_x) = [·^(1), …],  Var(η_z) = ∑_i
    state_noise = jsl.block_diag(*(q[:-1, :-1] for _, q in steps))
    cross_noise = jnp.hstack([q[-1:, :-1] for _, q in steps])
    integral_noise = sum(q[-1:, -1:] for _, q in steps)
    noise = jnp.block([[state_noise, cross_noise.T], [cross_noise, integral_noise]])
    return transition.at[-1, -1].set(1.0), noise


def _single_integral(
    kernel: SDEKernel,
    dt: Float[Array, ""],
) -> tuple[Float[Array, "D1 D1"], Float[Array, "D1 D1"]]:
    """Discretise an SDE with one integral state, by the route that fits it.

    Args:
        kernel: The base SDE, with one output.
        dt: Step Δt.

    Returns:
        Tuple of the transition and the model-noise covariance.

    Raises:
        ValueError: If the SDE has more than one output.
    """
    if isinstance(kernel, MaternSDE):
        return _matern_one_integral(kernel, dt)
    if isinstance(kernel, SumSDE):
        return _sum_one_integral(kernel, dt)
    params = kernel.sde_params()
    if params.H.shape[0] != 1:
        raise ValueError(
            "augment_with_integrals needs an SDE with one output, got "
            f"{params.H.shape[0]}."
        )
    return _one_integral(params, dt)


class IntegratedSDE(eqx.Module):
    """A linear SDE with one running integral of its output per sensor.

        dx = F_c x dt + L_c db,    dz_s = H x dt,    s = 1, …, S

    The state is x̃ = (x, z_1, …, z_S). If z_s is reset to zero at the start
    a of a window, the average of f = H x over [a, b] is the linear
    observation z_s(b) / (b − a), so a Kalman filter can use it exactly.
    Averages whose windows overlap need one integral each.

    The integrals differ only in when they are reset, so over a step they
    all get the same noise and Σ_η,t has rank at most D_x + 1. When two of
    them are equal the predicted covariance is singular too: smooth with
    `gaussx_infer.bryson_frazier_smoother`, not `gaussx_infer.rts_smoother`.
    That smoother loses accuracy when the prior is far wider than the
    posterior, so give a `gaussx_infer.IntegratedWienerSDE` base a ``P_0`` on
    the scale of the data rather than its diffuse default.

    This is not a `gaussx_infer.SDEKernel`: that class describes a process
    f, and most of its uses start from a stationary covariance, which an
    integral does not have.

    Attributes:
        base: The SDE of the process f; any `gaussx_infer.SDEKernel` with
            one output.
        n_integrals: Number of integral states S.

    Examples:
        The average of a Matérn-1/2 process over [0, 1] has variance
        2 (b − 1 + e^−b) / b² with b = 1:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> base = gaussx_infer.MaternSDE(
        ...     variance=jnp.asarray(1.0), lengthscale=jnp.asarray(1.0), order=0
        ... )
        >>> sde = gaussx_infer.augment_with_integrals(base)
        >>> transition, noise = sde.discretise(jnp.asarray(1.0))
        >>> cov = transition @ sde.initial_covariance() @ transition.T + noise
        >>> bool(jnp.allclose(cov[1, 1], 2.0 * jnp.exp(-1.0), atol=1e-5))
        True
    """

    base: SDEKernel
    n_integrals: int = eqx.field(static=True, default=1)

    def __check_init__(self) -> None:
        """Reject a non-positive number of integrals."""
        if self.n_integrals < 1:
            raise ValueError(f"n_integrals must be at least 1, got {self.n_integrals}.")

    @property
    def state_dim(self) -> int:
        """State length D_x + S."""
        return self.base.state_dim + self.n_integrals

    def initial_covariance(self) -> Float[Array, "E E"]:
        """Covariance of x̃ at the first time point, with every integral zero.

            Σ̃_x,0 = blockdiag(Σ_x,0, 0)

        Returns:
            The base SDE's initial covariance, padded with zeros.
        """
        return jnp.pad(self.base.initial_covariance(), (0, self.n_integrals))

    def discretise(
        self,
        dt: Float[Array, ""],
    ) -> tuple[Float[Array, "E E"], Float[Array, "E E"]]:
        """Discretise the augmented SDE over one step Δt.

            F̃_t = [[F_t, 0], [1 g_t, I]],    g_t = H ∫_0^Δt exp(F_c τ) dτ

        Algorithm:
            1. Discretise the SDE with a single integral: with
               `gaussx_infer.discretize_mfd`, or for a Matérn base in the
               time unit 1/λ and with a closed form for long steps. A sum
               is done component by component.
            2. Repeat the row of the integral, and the row and column of
               its noise, for every sensor.

        Args:
            dt: Time step Δt ≥ 0.

        Returns:
            Tuple of the transition F̃_t and the model-noise covariance.

        Raises:
            ValueError: If the base SDE has more than one output.
            equinox.EquinoxRuntimeError: If Δt < 0, or if the base has a
                component that is not a Matérn SDE and the step is too long for
                `gaussx_infer.discretize_mfd`.
        """
        state_size = self.base.state_dim
        transition, noise = _single_integral(self.base, dt)

        # Row of the single-integral result that each augmented state copies.
        source = jnp.minimum(jnp.arange(self.state_dim), state_size)
        # g_t, once per sensor
        integral_rows = repeat(
            transition[-1, :state_size],
            "state -> sensor state",
            sensor=self.n_integrals,
        )
        augmented = jnp.eye(self.state_dim, dtype=transition.dtype)
        augmented = augmented.at[:state_size, :state_size].set(
            transition[:state_size, :state_size]
        )
        augmented = augmented.at[state_size:, :state_size].set(integral_rows)
        return augmented, noise[source][:, source]

    def discretise_sequence(
        self,
        dt: Float[Array, " T"],
    ) -> tuple[Float[Array, "T E E"], Float[Array, "T E E"]]:
        """Discretise the augmented SDE over a stack of steps Δt_1:T.

        Args:
            dt: Time steps Δt_1:T.

        Returns:
            Tuple stacking the transitions and model-noise covariances over
            time.
        """
        return jax.vmap(self.discretise)(dt)


def augment_with_integrals(kernel: SDEKernel, n_integrals: int = 1) -> IntegratedSDE:
    """Add running integrals of its output to a linear SDE.

        dx = F_c x dt + L_c db,    dz_s = H x dt,    s = 1, …, S

    Use it for observations that are averages over a window: daily means,
    8-day composites, an exposure. See `gaussx_infer.IntegratedSDE` for how
    an average becomes a linear observation.

    Args:
        kernel: The SDE of the process, with one output.
        n_integrals: Number of integrals S, one per sensor whose windows
            can overlap another's.

    Returns:
        The augmented SDE, with state (x, z_1, …, z_S).

    Raises:
        ValueError: If ``n_integrals`` is less than one.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> kernel = gaussx_infer.MaternSDE(
        ...     variance=jnp.asarray(1.0), lengthscale=jnp.asarray(6.0), order=1
        ... )
        >>> sde = gaussx_infer.augment_with_integrals(kernel, n_integrals=2)
        >>> transitions, noises = sde.discretise_sequence(jnp.array([0.5, 1.0, 8.0]))
        >>> transitions.shape, noises.shape
        ((3, 4, 4), (3, 4, 4))
    """
    return IntegratedSDE(base=kernel, n_integrals=n_integrals)
