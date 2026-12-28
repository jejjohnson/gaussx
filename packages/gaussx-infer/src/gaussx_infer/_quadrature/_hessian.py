"""Hessian terms of a second-order Taylor propagation, without the Hessian."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import matfree.stochtrace
from jaxtyping import Array, Float

from gaussx_infer._quadrature._types import GaussianState
from gaussx_linalg._linalg._safe_cholesky import safe_cholesky
from gaussx_linalg._primitives._diag import diag
from gaussx_sketch import nystrom_factors


def _curvature(
    fn: Callable[[Float[Array, " N"]], Float[Array, " M"]],
    mean: Float[Array, " N"],
    left: Float[Array, " N"],
    right: Float[Array, " N"],
) -> Float[Array, " M"]:
    """Curvature of every output along two directions: uᵀ H_g,m v.

    Two nested forward derivatives, so the Hessian is never stored.

    Args:
        fn: Nonlinear map g, differentiable twice in forward mode.
        mean: Expansion point μ_x.
        left: First direction u.
        right: Second direction v.

    Returns:
        The M numbers uᵀ H_g,m v.
    """

    def slope(x: Float[Array, " N"]) -> Float[Array, " M"]:
        # J_g(x) u
        return jax.jvp(fn, (x,), (left,))[1]

    return jax.jvp(slope, (mean,), (right,))[1]


def _paired_traces(products: Float[Array, "M K K"]) -> Float[Array, "M M"]:
    """Half the trace of every pair of products: ½ tr(B_m B_n).

    One matrix product of size M × K², where a loop over the pairs would hold
    M² matrices of size K × K under ``vmap``.

    Args:
        products: One square matrix B_m = H_g,m Σ_x per output.

    Returns:
        The matrix of ½ tr(B_m B_n).
    """
    # jnp, not einx: einx cannot resolve an empty input or output.
    return 0.5 * jnp.tensordot(products, products, axes=((1, 2), (2, 1)))


def second_order_mean(
    fn: Callable[[Float[Array, " N"]], Float[Array, " M"]],
    state: GaussianState,
) -> Float[Array, " M"]:
    """Exact second-order Taylor mean, from N curvatures and no Hessian.

        μ_y,m = g_m(μ_x) + ½ ∑ᵢ eᵢᵀ H_g,m Σ_x eᵢ

    Args:
        fn: Nonlinear map g, differentiable twice in forward mode.
        state: Input Gaussian 𝒩(μ_x, Σ_x).

    Returns:
        The output mean μ_y, from arrays no larger than N × max(M, N).
    """
    mean = state.mean
    covariance = state.cov.as_matrix()
    basis = jnp.eye(mean.size, dtype=mean.dtype)
    # eᵢᵀ H_g,m Σ_x eᵢ, one row per i (Σ_x is symmetric)
    curvatures = jax.vmap(lambda e, column: _curvature(fn, mean, e, column))(
        basis, covariance
    )
    # μ_y,m = g_m(μ_x) + ½ tr(H_g,m Σ_x)
    # (jnp, not einx, for an empty input or output)
    return fn(mean) + 0.5 * curvatures.sum(0)


class LowRankHessian(eqx.Module):
    """Second-order covariance correction in the main directions of Σ_x.

        Σ_x ≈ V K Vᵀ,    K = Vᵀ Σ_x V
        ½ tr(H_g,m Σ_x H_g,n Σ_x) ≈ ½ tr(A_m K A_n K),    A_m = Vᵀ H_g,m V

    V holds k orthonormal directions found by a randomized Nyström sketch of
    Σ_x. Only the k × k compressed Hessians A_m are formed, by nested forward
    derivatives, so the D_y × D_x × D_x Hessian is not. The answer is exact when
    Σ_x has rank k or less, and otherwise as good as V: a smooth field needs a
    few dozen directions, however fine its grid. A rough field or white noise
    has no main directions, and the correction comes out too small there.

    Pass it as ``TaylorIntegrator(order=2, hessian=LowRankHessian(rank=20))``.
    The map must allow forward-mode derivatives (no `jax.custom_vjp`).
    Gradients hold V fixed.

    Algorithm:
        1. Sketch Σ_x and keep its k leading directions V.
        2. Take A_m = Vᵀ H_g,m V from k² curvatures of g.
        3. Form B_m = A_m K and return ½ tr(B_m B_n).

    Attributes:
        rank: Number of directions k, capped at D_x. Default ``20``.
        key: PRNG key of the sketch. If ``None``, uses ``jax.random.key(0)``.

    Examples:
        Two hidden numbers drive ten inputs, so two directions are enough:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> root = jr.normal(jr.key(0), (10, 2))
        >>> covariance = lx.MatrixLinearOperator(
        ...     root @ root.T, lx.positive_semidefinite_tag
        ... )
        >>> state = gaussx_infer.GaussianState(jnp.zeros(10), covariance)
        >>> low_rank = gaussx_infer.TaylorIntegrator(order=2, hessian=LowRankHessian(2))
        >>> exact = gaussx_infer.TaylorIntegrator(order=2)
        >>> a = low_rank.integrate(jnp.cos, state).state.cov.as_matrix()
        >>> b = exact.integrate(jnp.cos, state).state.cov.as_matrix()
        >>> bool(jnp.allclose(a, b, rtol=1e-3, atol=1e-3))
        True
    """

    rank: int = eqx.field(static=True, default=20)
    key: jax.Array | None = None

    def __check_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be a positive integer, got {self.rank}.")

    def covariance_correction(
        self,
        fn: Callable[[Float[Array, " N"]], Float[Array, " M"]],
        state: GaussianState,
    ) -> Float[Array, "M M"]:
        """The correction ½ tr(H_g,m Σ_x H_g,n Σ_x) in k directions.

        Args:
            fn: Nonlinear map g.
            state: Input Gaussian 𝒩(μ_x, Σ_x).

        Returns:
            The PSD matrix added to J_g Σ_x J_gᵀ.
        """
        covariance = state.cov.as_matrix()
        key = jax.random.key(0) if self.key is None else self.key
        # Extra columns only sharpen the leading directions; they cost ten
        # products with Σ_x and no derivative of g.
        vectors, _ = nystrom_factors(
            lx.MatrixLinearOperator(covariance, lx.positive_semidefinite_tag),
            self.rank,
            oversample=10,
            key=key,
        )
        # Vᵀ, held fixed: the derivative of an SVD is NaN at repeated or zero
        # singular values, which every Σ_x of rank below k has.
        directions = jax.lax.stop_gradient(vectors).T
        # A_m = Vᵀ H_g,m V, with the output axis first
        compressed = jax.vmap(
            lambda left: jax.vmap(
                lambda right: _curvature(fn, state.mean, left, right), out_axes=1
            )(directions),
            out_axes=1,
        )(directions)
        # K = Vᵀ Σ_x V
        projected = directions @ covariance @ directions.T
        return _paired_traces(compressed @ projected)


class ProbedHessian(eqx.Module):
    """Second-order covariance correction from random probes (Hutchinson).

        Σ_x = L Lᵀ,    a, b ~ random signs
        q_m = (L a)ᵀ H_g,m (L b)
        ½ tr(H_g,m Σ_x H_g,n Σ_x) = ½ 𝔼[q_m q_n]

    Each probe costs one curvature of g, and the estimate is unbiased whatever
    Σ_x is, a rough field included. Its error falls only as one over the square
    root of the number of probes, and the result has rank N_probe at most: with
    100 probes expect errors of tens of percent of the correction. Prefer
    `gaussx_infer.LowRankHessian` for a smooth field.

    Pass it as ``TaylorIntegrator(order=2, hessian=ProbedHessian(1000))``. The
    map must allow forward-mode derivatives (no `jax.custom_vjp`).

    Attributes:
        num_probes: Number of probe pairs N_probe. Default ``100``.
        key: PRNG key. If ``None``, uses ``jax.random.key(0)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(3))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(3), covariance)
        >>> rule = gaussx_infer.TaylorIntegrator(order=2, hessian=ProbedHessian(10))
        >>> rule.integrate(jnp.cos, state).state.cov.as_matrix().shape
        (3, 3)
    """

    num_probes: int = eqx.field(static=True, default=100)
    key: jax.Array | None = None

    def __check_init__(self) -> None:
        if self.num_probes < 1:
            raise ValueError(
                f"num_probes must be a positive integer, got {self.num_probes}."
            )

    def covariance_correction(
        self,
        fn: Callable[[Float[Array, " N"]], Float[Array, " M"]],
        state: GaussianState,
    ) -> Float[Array, "M M"]:
        """The estimate of ½ tr(H_g,m Σ_x H_g,n Σ_x) from the probes.

        Args:
            fn: Nonlinear map g.
            state: Input Gaussian 𝒩(μ_x, Σ_x).

        Returns:
            The PSD matrix added to J_g Σ_x J_gᵀ.
        """
        mean = state.mean
        key = jax.random.key(0) if self.key is None else self.key
        # β = 10 N ε max Σ_ii, at round-off level: it keeps the derivative of L
        # finite where Σ_x is singular
        size, dtype = mean.size, mean.dtype
        scale = jax.lax.stop_gradient(jnp.max(diag(state.cov)))
        jitter = 10 * size * jnp.finfo(dtype).eps * scale
        shifted = state.cov.as_matrix() + jitter * jnp.eye(size, dtype=dtype)
        # L Lᵀ = Σ_x + β I
        root = safe_cholesky(
            lx.MatrixLinearOperator(shifted, lx.positive_semidefinite_tag)
        )

        def pair(
            _: None, probe: tuple[Float[Array, " N"], Float[Array, " N"]]
        ) -> Float[Array, "M M"]:
            left, right = probe
            # q_m = (L a)ᵀ H_g,m (L b)
            form = _curvature(fn, mean, root @ left, root @ right)
            return jnp.outer(form, form)

        sampler = matfree.stochtrace.sampler_signs((mean, mean), num=self.num_probes)
        estimate = matfree.stochtrace.estimator_monte_carlo(pair, sampler)
        return 0.5 * estimate(None, key)
