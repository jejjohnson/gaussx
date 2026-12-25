"""RBF (squared exponential) kernel k(τ) as a linear SDE, by a rational spectrum.

The spectrum of an RBF is a Gaussian in the frequency ω, not a ratio of
polynomials in ω², so no finite state reproduces the kernel. Cutting the
series of the exponential in the denominator gives one that does, for a
slightly larger kernel (Hartikainen & Särkkä, 2010).
"""

from __future__ import annotations

import functools
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from gaussx_infer._ssm._discretise import discretize_mfd
from gaussx_infer._ssm._sde_kernel import SDEKernel, SDEParams, _diffusion_covariance


class RBFSDE(SDEKernel):
    """State-space form of the RBF kernel, with a rational spectrum of order P.

        k(τ) = σ_k² exp(−τ² / (2ℓ²))
        S(ω) = σ_k² √(2π) ℓ exp(−ω²ℓ²/2)
             ≈ σ_k² √(2π) ℓ / E_P(ω²ℓ²/2),    E_P(x) = ∑_{n=0}^{P} xⁿ / n!

    (Hartikainen & Särkkä, 2010). E_P(x) ≤ eˣ for x ≥ 0, so the approximate
    spectrum is never below the exact one and the prior variance is a little
    too large. The excess k̃(0)/k(0) − 1 depends on P alone:

        P       1      2      3      4      6       8
        excess  77%    14%    4.5%   1.7%   0.30%   0.060%

    The state x(t) = [f, ℓ f^(1), …, ℓ^(P−1) f^(P−1)] holds f and its first
    P − 1 derivatives in units of ℓ, so D_x = P and a sample path has P − 1
    derivatives. F_c is a companion matrix, whose eigenvalues are the roots
    of E_P(−s²/2) with negative real part, divided by ℓ. Σ_x,∞ becomes
    ill-conditioned with P (about 1e2 at P = 4, 2e4 at 6 and 7e6 at 8):
    prefer P ≤ 4 in float32 and P ≤ 6 in float64.

    Attributes:
        variance: Variance σ_k² of the exact kernel.
        lengthscale: Lengthscale ℓ.
        order: Order P ≥ 1 of the polynomial, and the state length.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> kernel = gaussx_infer.RBFSDE(
        ...     variance=jnp.asarray(2.0), lengthscale=jnp.asarray(0.5), order=6
        ... )
        >>> kernel.state_dim, kernel.sde_params().F.shape
        (6, (6, 6))

        The SDE is close to the kernel, and never has too little variance:

        >>> lags = jnp.array([0.0, 0.5, 1.0])
        >>> exact = 2.0 * jnp.exp(-(lags**2) / (2 * 0.5**2))
        >>> got = gaussx_infer.sde_autocovariance(kernel, lags)
        >>> bool(jnp.allclose(got, exact, atol=1e-2)), bool(got[0] > 2.0)
        (True, True)

    References:
        Hartikainen, J. & Särkkä, S. (2010). Kalman filtering and smoothing
        solutions to temporal Gaussian process regression models. MLSP.
    """

    variance: Float[Array, ""]
    lengthscale: Float[Array, ""]
    order: int = eqx.field(static=True, default=4)

    def __check_init__(self):
        if self.order < 1:
            msg = f"RBFSDE needs order >= 1; got {self.order}"
            raise ValueError(msg)

    @property
    def state_dim(self) -> int:
        """State length D_x = P."""
        return self.order

    def sde_params(self) -> SDEParams:
        """Continuous-time parameters (F_c, L_c, H, Q_c, Σ_x,∞).

            F_c = F̄ / ℓ,  L_c = [0, …, 0, 1]ᵀ,  H = [1, 0, …, 0]
            Q_c = σ_k² q̄ / ℓ,  Σ_x,∞ = σ_k² Σ̄_∞

        with F̄, q̄ and Σ̄_∞ those of σ_k = ℓ = 1, which depend on P alone.

        Returns:
            The `SDEParams` of the P-state SDE.
        """
        # ``float`` promotes integer hyperparameters and leaves float32 alone.
        dtype = jnp.result_type(self.variance, self.lengthscale, float)
        unit_drift, unit_density, unit_covariance = _unit_rational_rbf(self.order)
        identity = jnp.eye(self.order, dtype=dtype)
        return SDEParams(
            # F_c = F̄ / ℓ
            F=jnp.asarray(unit_drift, dtype=dtype) / self.lengthscale,
            # L_c = [0, …, 0, 1]ᵀ
            L=identity[:, -1:],
            # H = [1, 0, …, 0]
            H=identity[:1],
            # Q_c = σ_k² q̄ / ℓ
            Q_c=jnp.asarray([[unit_density]], dtype=dtype)
            * (self.variance / self.lengthscale),
            # Σ_x,∞ = σ_k² Σ̄_∞
            P_inf=self.variance * jnp.asarray(unit_covariance, dtype=dtype),
        )

    def discretise(
        self,
        dt: Float[Array, ""],
    ) -> tuple[Float[Array, "d d"], Float[Array, "d d"]]:
        """Discretise by matrix fractions up to Δt = ℓ, and from Σ_x,∞ beyond.

            F_t = exp(F_c Δt)
            Σ_η,t = ∫_0^Δt exp(F_c s) B_c exp(F_cᵀ s) ds    if Δt ≤ ℓ
                  = Σ_x,∞ − F_t Σ_x,∞ F_tᵀ                   otherwise

        The two are equal. The path is smooth, so over a step Δt ≪ ℓ the
        noise that reaches f is of order (Δt/ℓ)^(2P−1), far below the
        rounding error of the difference. `gaussx_infer.discretize_mfd` does
        not subtract, but its matrix exponential overflows over a long gap.

        Args:
            dt: Time step Δt ≥ 0.

        Returns:
            Tuple ``(A, Q)`` holding the transition F_t and the
            model-noise covariance Σ_η,t.
        """
        params = self.sde_params()
        long_step = dt > self.lengthscale
        # The branch not taken sees a clamped step, so gradients stay finite.
        _, short_noise = discretize_mfd(
            params.F,
            _diffusion_covariance(params),
            jnp.where(long_step, self.lengthscale, dt),
        )
        transition, long_noise = super().discretise(dt)
        return transition, jnp.where(long_step, long_noise, short_noise)


@functools.cache
def _unit_rational_rbf(order: int) -> tuple[np.ndarray, float, np.ndarray]:
    """The SDE of the rational RBF for σ_k = ℓ = 1, in NumPy float64.

    Spectral factorisation of E_P(ω²/2) = c_P |a(iω)|², where a(s) is monic
    with all its roots in the left half plane, so f = b / a(d/dt).

    Args:
        order: Order P of the polynomial.

    Returns:
        The companion drift F̄ of a(s), the spectral density q̄ = √(2π) / c_P
        and the stationary covariance Σ̄_∞.
    """
    # E_P(ω²/2) = Σ_n c_n (ω²)ⁿ, c_n = 1 / (2ⁿ n!)
    coefficients = np.array([1.0 / (2.0**n * math.factorial(n)) for n in range(order)])
    leading = 1.0 / (2.0**order * math.factorial(order))
    # the roots ω² of E_P
    squared_frequencies = np.roots(np.append(coefficients, leading)[::-1])
    # s = iω, so s² = −ω²; keep the root with Re s < 0 of each pair ±s
    stable_roots = -np.sqrt(-squared_frequencies + 0j)
    # a(s) = Π_p (s − s_p) = s^P + a_{P−1} s^{P−1} + … + a_0
    monic = np.poly(stable_roots).real
    # F̄ = companion(a), with −[a_0, …, a_{P−1}] in the last row
    drift = np.diag(np.ones(order - 1), 1)
    drift[-1] = -monic[:0:-1]
    # q̄ = √(2π) / c_P
    density = math.sqrt(2.0 * math.pi) / leading
    # F̄ Σ̄ + Σ̄ F̄ᵀ = −q̄ L Lᵀ, as (F̄ ⊕ F̄) vec(Σ̄) = −q̄ vec(L Lᵀ)
    identity = np.eye(order)
    kronecker_sum = np.kron(drift, identity) + np.kron(identity, drift)
    forcing = np.zeros(order**2)
    forcing[-1] = -density
    covariance = np.linalg.solve(kronecker_sum, forcing).reshape(order, order)
    return drift, density, 0.5 * (covariance + covariance.T)
