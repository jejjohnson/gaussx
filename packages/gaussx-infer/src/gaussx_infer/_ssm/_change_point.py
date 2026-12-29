"""An SDE kernel whose settings switch at given dates.

Regime j has its own kernel, with transition F^(j)(Δt) and model-noise
covariance Σ_η^(j)(Δt), and holds between the dates c_j−1 and c_j. The state
is continuous at a date; its drift and its noise change there. A step that
crosses dates composes the parts that lie in each regime.
"""

from __future__ import annotations

from typing import NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_infer._ssm._sde_kernel import SDEKernel
from gaussx_linalg._linalg._linalg import cov_transform
from gaussx_linalg._linalg._symmetrize import symmetrize


def _congruence(
    transition: Float[Array, "d d"],
    covariance: Float[Array, "d d"],
) -> Float[Array, "d d"]:
    """F Σ Fᵀ."""
    operator = lx.MatrixLinearOperator(covariance, lx.symmetric_tag)
    return cov_transform(transition, operator).as_matrix()


class ChangePointSDE(SDEKernel):
    """One SDE kernel before a date and another after it.

        F_c(t) = F_c^(j),  L_c(t) = L_c^(j),  Q_c(t) = Q_c^(j),
        c_j−1 ≤ t < c_j,    c_0 = −∞,  c_J = ∞

    The state x(t) runs through the dates without a jump, so f and the
    derivatives that the state holds are continuous there. The process
    starts in the initial law of the first regime, and after a date its
    variance relaxes to that of the new one. Every regime needs a state of
    the same length and meaning, such as Matérn kernels of one ``order``
    with different variances and lengthscales.

    The dates are ordinary parameters and can be fitted. The likelihood has a
    kink where a date passes a reading, so start from a few values.

    There is no single drift matrix and a step is not a function of its
    length alone, so `sde_params` and `discretise` raise. Use
    `discretise_times`, `initial_covariance_at` and `measurement_row`.

    Attributes:
        kernels: Kernels of the J regimes, in order of time.
        change_points: Dates c_1 ≤ … ≤ c_J−1 between them.

    Examples:
        A record that is smooth until day 2 and rough after it:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> smooth = gaussx_infer.MaternSDE(
        ...     variance=jnp.asarray(1.0), lengthscale=jnp.asarray(5.0), order=1
        ... )
        >>> rough = gaussx_infer.MaternSDE(
        ...     variance=jnp.asarray(1.0), lengthscale=jnp.asarray(0.5), order=1
        ... )
        >>> kernel = gaussx_infer.ChangePointSDE(
        ...     kernels=(smooth, rough), change_points=jnp.array([2.0])
        ... )
        >>> transitions, noises = kernel.discretise_times(jnp.arange(5.0))
        >>> transitions.shape, noises.shape
        ((5, 2, 2), (5, 2, 2))

        The noise of the first component is larger once the rough one holds:

        >>> [round(float(q), 2) for q in noises[:, 0, 0]]
        [0.0, 0.03, 0.03, 0.97, 0.97]
    """

    kernels: tuple[SDEKernel, ...]
    change_points: Float[Array, " J-1"]

    def __check_init__(self) -> None:
        """Check that the regimes and the dates match.

        Raises:
            ValueError: If there is no kernel, if ``change_points`` does not
                hold one date fewer than there are kernels, or if the kernels
                differ in state length.
        """
        if not self.kernels:
            raise ValueError("ChangePointSDE needs at least one kernel.")
        expected = (len(self.kernels) - 1,)
        if jnp.shape(self.change_points) != expected:
            raise ValueError(
                f"{len(self.kernels)} kernels need change_points of shape "
                f"{expected}, got {jnp.shape(self.change_points)}."
            )
        sizes = [k.state_dim for k in self.kernels]
        if len(set(sizes)) > 1:
            raise ValueError(
                f"The kernels of a ChangePointSDE share one state, so they need "
                f"the same state_dim, got {sizes}."
            )

    @property
    def state_dim(self) -> int:
        """State length D_x, shared by the regimes."""
        return self.kernels[0].state_dim

    @property
    def stationary(self) -> bool:
        """``False``: the covariance depends on both times."""
        return False

    def sde_params(self) -> NoReturn:
        """Not available: each regime has its own parameters.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "ChangePointSDE has no single set of SDE parameters: the drift and "
            "the noise switch at its dates. Use measurement_row() for H, and "
            "kernels[j].sde_params() for one regime."
        )

    def discretise(self, dt: Float[Array, ""]) -> NoReturn:
        """Not available: the step depends on when it occurs.

        Args:
            dt: Time step Δt.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "ChangePointSDE cannot discretise a step from its length alone, "
            "because the dynamics depend on the date. Use discretise_times(times)."
        )

    def measurement_row(self) -> Float[Array, "1 d"]:
        """Measurement row H of the first regime, which all of them share.

        Returns:
            Measurement row H.
        """
        return self.kernels[0].measurement_row()

    def initial_covariance(self) -> Float[Array, "d d"]:
        """Σ_x,0 of the first regime, for a record that starts inside it.

        Returns:
            Initial state covariance Σ_x,0.
        """
        return self.kernels[0].initial_covariance()

    def initial_covariance_at(self, time: Float[Array, ""]) -> Float[Array, "d d"]:
        """Σ_x,0 of the first regime, carried forward to ``time``.

            Σ_x,0(t₁) = F(s, t₁) Σ_x,0^(1) F(s, t₁)ᵀ + Σ_η(s, t₁),
            s = min(t₁, c_1)

        A first regime without a stationary law starts from its own Σ_x,0 at
        the first time of the record, so that time must lie inside the regime:
        after c_1, the variance it gained before the date is unknown.

        Args:
            time: The first time t₁ of the record.

        Returns:
            Initial state covariance Σ_x,0 at t₁.

        Raises:
            RuntimeError: If ``time`` is after the first date and the first
                regime is not stationary.
        """
        initial = self.initial_covariance()
        if len(self.kernels) == 1:
            return initial
        if not self.kernels[0].stationary:
            time = eqx.error_if(
                jnp.asarray(time),
                time > self.change_points[0],
                "ChangePointSDE: with a first regime that is not stationary, "
                "the record must start before the first date.",
            )
        # s = min(t₁, c_1)
        start = jnp.minimum(time, self.change_points[0])
        transition, noise = self._step(start, jnp.asarray(time))
        return symmetrize(_congruence(transition, initial) + noise)

    def discretise_times(
        self,
        times: Float[Array, " N"],
    ) -> tuple[Float[Array, "N d d"], Float[Array, "N d d"]]:
        """Discretise between consecutive times, split at the dates.

        The part of the step from s to t inside regime j has the length

            Δ_j = clip(c_j, s, t) − clip(c_j−1, s, t),

        and the parts compose in order of time:

            F ← F^(j)(Δ_j) F,
            Σ_η ← F^(j)(Δ_j) Σ_η F^(j)(Δ_j)ᵀ + Σ_η^(j)(Δ_j)

        Args:
            times: Times t_1:T in non-decreasing order.

        Returns:
            Tuple ``(A_seq, Q_seq)`` stacking F_t and Σ_η,t over time, one
            per time; the first step has length zero.
        """
        times = jnp.asarray(times)
        previous = jnp.concatenate([times[:1], times[:-1]])
        return jax.vmap(self._step)(previous, times)

    def _step(
        self, start: Float[Array, ""], end: Float[Array, ""]
    ) -> tuple[Float[Array, "d d"], Float[Array, "d d"]]:
        """F and Σ_η of the step from ``start`` to ``end``."""
        dates = eqx.error_if(
            self.change_points,
            jnp.any(jnp.diff(self.change_points) < 0),
            "ChangePointSDE needs change_points in non-decreasing order.",
        )
        # Δ_j = k_j − k_j−1 with k_j = clip(c_j, s, t), k_0 = s and k_J = t. The
        # lengths always sum to t − s, and so do their derivatives where
        # dates coincide or meet a reading.
        inner = jnp.clip(dates, start, end)
        knots = jnp.hstack([start, inner, end])
        lengths = jnp.diff(knots)
        transition, noise = self.kernels[0].discretise(lengths[0])
        for kernel, length in zip(self.kernels[1:], lengths[1:], strict=True):
            part_transition, part_noise = kernel.discretise(length)
            # Σ_η ← F^(j) Σ_η F^(j)ᵀ + Σ_η^(j)
            noise = symmetrize(_congruence(part_transition, noise) + part_noise)
            # F ← F^(j) F
            transition = part_transition @ transition
        return transition, noise
