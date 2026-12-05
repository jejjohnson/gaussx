"""A Gaussian prior z ~ 𝒩(μ, L Lᵀ) held as a mean and a scale operator.

The scale L is a square, non-singular N × N lineax operator, so that the
covariance is Σ = L Lᵀ. The whitened control is ω = L⁻¹ (z − μ), with
ω ~ 𝒩(0, I) under the prior; the control-variable transform of variational
data assimilation is z = μ + L ω (Bannister, 2017).
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float, PRNGKeyArray

from gaussx_linalg._primitives._logdet import logdet
from gaussx_linalg._primitives._solve import solve


# log 2π as a weakly typed Python float, so it takes the dtype of the array
# it meets (see `gaussx_infer._gaussians._gaussian`).
_LOG_2PI = math.log(2.0 * math.pi)


class GaussianPrior(eqx.Module):
    """Gaussian prior z ~ 𝒩(μ, L Lᵀ), with the maps to and from the whitened ω.

        z = μ + L ω,   ω = L⁻¹ (z − μ),   Σ = L Lᵀ

        log 𝒩(z; μ, Σ) = −½ ‖ω‖² − log ∣det L∣ − (N / 2) log 2π

    The field is the scale L, not the covariance, so `unwhiten` is one
    product and `whiten` one solve, each through L's own structure: a
    diagonal divides, a Kronecker product works per factor, a low-rank
    update applies the Woodbury identity, and a triangular factor
    substitutes. L need not be triangular, only square and non-singular;
    ``log ∣det L∣`` is `gaussx_linalg.logdet` of the scale, which does not use a
    triangular tag and falls back to a dense log-determinant, O(N³). No
    NumPyro is needed; the NumPyro distribution classes live in pyrox-gauss.

    The control is a flat vector of length N. For a Kronecker scale A ⊗ B it
    is the coefficient array flattened row-major, matching the ordering of
    `gaussx_linalg.Kronecker`.

    Attributes:
        loc: Mean μ. Defaults to zeros of the scale's size and dtype when
            omitted, as in ``GaussianPrior(scale=L)``.
        scale: Square, non-singular scale operator L with L Lᵀ = Σ.

    Raises:
        ValueError: If ``scale`` is not square or its size differs from the
            length of ``loc``.

    Examples:
        A diagonal prior whitens by dividing by its standard deviations:

        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> import gaussx_infer
        >>> prior = gaussx_infer.GaussianPrior.diagonal(
        ...     jnp.zeros(3), jnp.array([1.0, 0.1, 10.0])
        ... )
        >>> z = prior.unwhiten(jnp.array([1.0, 2.0, 3.0]))
        >>> [round(float(v), 4) for v in z]
        [1.0, 0.2, 30.0]
        >>> [round(float(v), 4) for v in prior.whiten(z)]
        [1.0, 2.0, 3.0]

        A Kronecker scale keeps its structure in every map:

        >>> import lineax as lx
        >>> L_t = lx.MatrixLinearOperator(
        ...     jnp.array([[1.0, 0.0], [0.5, 2.0]]), lx.lower_triangular_tag
        ... )
        >>> L_s = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0, 4.0]))
        >>> prior = gaussx_infer.GaussianPrior(
        ...     jnp.zeros(6), gaussx_linalg.Kronecker(L_t, L_s)
        ... )
        >>> round(float(prior.log_prob(jnp.zeros(6))), 4)
        -11.752
    """

    loc: Float[Array, " N"]
    scale: lx.AbstractLinearOperator

    def __init__(
        self,
        loc: Float[Array, " N"] | None = None,
        scale: lx.AbstractLinearOperator | None = None,
    ) -> None:
        if scale is None:
            raise TypeError("GaussianPrior needs a scale operator.")
        if loc is None:
            structure = scale.in_structure()
            loc = jnp.zeros(structure.shape, structure.dtype)
        self.loc = loc
        self.scale = scale

    def __check_init__(self) -> None:
        size = self.scale.in_size()
        if self.scale.out_size() != size:
            raise ValueError(
                "GaussianPrior needs a square scale operator; got "
                f"{self.scale.out_size()} × {size}."
            )
        if self.loc.shape != (size,):
            raise ValueError(
                f"loc has shape {self.loc.shape}, but the scale is {size} × {size}."
            )

    @classmethod
    def diagonal(
        cls, loc: Float[Array, " N"], std: Float[Array, " N"]
    ) -> GaussianPrior:
        """Independent prior z_i ~ 𝒩(μ_i, σ_i²), with the scale L = diag(σ).

            L = diag(σ),   Σ = diag(σ²)

        Args:
            loc: Mean μ.
            std: Standard deviations σ, all non-zero.

        Returns:
            The prior with a `lineax.DiagonalLinearOperator` scale.

        Examples:
            >>> import jax.numpy as jnp
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(jnp.zeros(2), jnp.ones(2))
            >>> type(prior.scale).__name__
            'DiagonalLinearOperator'
        """
        return cls(loc, lx.DiagonalLinearOperator(std))

    def unwhiten(self, white: Float[Array, " N"]) -> Float[Array, " N"]:
        """Map a whitened control to the physical value: z = μ + L ω.

            z = μ + L ω

        Args:
            white: Whitened control ω.

        Returns:
            The value z.

        Examples:
            >>> import jax.numpy as jnp
            >>> import gaussx_linalg
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(
            ...     jnp.ones(2), jnp.full(2, 2.0)
            ... )
            >>> [round(float(v), 4) for v in prior.unwhiten(jnp.ones(2))]
            [3.0, 3.0]
        """
        # z = μ + L ω
        return self.loc + self.scale.mv(white)

    def whiten(self, value: Float[Array, " N"]) -> Float[Array, " N"]:
        """Map a physical value to its whitened control: ω = L⁻¹ (z − μ).

            ω = L⁻¹ (z − μ)

        The solve dispatches on the structure of L through `gaussx_linalg.solve`.

        Args:
            value: Value z.

        Returns:
            The whitened control ω.

        Examples:
            >>> import jax.numpy as jnp
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(
            ...     jnp.ones(2), jnp.full(2, 2.0)
            ... )
            >>> [round(float(v), 4) for v in prior.whiten(jnp.full(2, 3.0))]
            [1.0, 1.0]
        """
        # ω = L⁻¹ (z − μ)
        return solve(self.scale, value - self.loc)

    def log_prob(self, value: Float[Array, " N"]) -> Float[Array, ""]:
        """Log-density of the prior at a value.

            log 𝒩(z; μ, L Lᵀ) = −½ ‖ω‖² − log ∣det L∣ − (N / 2) log 2π

        with ω = L⁻¹ (z − μ).

        Args:
            value: Value z.

        Returns:
            The scalar log 𝒩(z; μ, L Lᵀ).

        Examples:
            >>> import jax.numpy as jnp
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(jnp.zeros(1), jnp.ones(1))
            >>> round(float(prior.log_prob(jnp.zeros(1))), 4)  # −½ log 2π
            -0.9189
        """
        # ω = L⁻¹ (z − μ)
        white = self.whiten(value)
        size = self.loc.shape[-1]
        # −½ ‖ω‖² − log ∣det L∣ − (N / 2) log 2π
        return -0.5 * (white @ white) - logdet(self.scale) - 0.5 * size * _LOG_2PI

    def sample(
        self, key: PRNGKeyArray, shape: tuple[int, ...] = ()
    ) -> Float[Array, "*shape N"]:
        """Draw z = μ + L ω with ω ~ 𝒩(0, I).

            z = μ + L ω,   ω ~ 𝒩(0, I)

        Args:
            key: PRNG key.
            shape: Batch shape of the draws.

        Returns:
            The draws, of shape ``(*shape, N)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(jnp.zeros(3), jnp.ones(3))
            >>> prior.sample(jr.key(0), (5, 2)).shape
            (5, 2, 3)
        """
        # ω ~ 𝒩(0, I), one trailing row of N per draw
        white = jr.normal(key, (*shape, self.loc.shape[-1]), dtype=self.loc.dtype)
        draw = self.unwhiten
        for _ in shape:
            draw = jax.vmap(draw)
        # z = μ + L ω
        return draw(white)

    @property
    def covariance(self) -> lx.AbstractLinearOperator:
        """The covariance Σ = L Lᵀ, as a lazy operator tagged symmetric and PSD.

            Σ = L Lᵀ

        Returns:
            The composed operator L Lᵀ.

        Examples:
            >>> import jax.numpy as jnp
            >>> import gaussx_infer
            >>> prior = gaussx_infer.GaussianPrior.diagonal(
            ...     jnp.zeros(2), jnp.full(2, 3.0)
            ... )
            >>> [round(float(v), 4) for v in jnp.diag(prior.covariance.as_matrix())]
            [9.0, 9.0]
        """
        # Σ = L Lᵀ
        return lx.TaggedLinearOperator(
            self.scale @ self.scale.T,
            (lx.symmetric_tag, lx.positive_semidefinite_tag),
        )
