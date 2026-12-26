"""Combining the predictions of GP experts that have each seen a part of the data.

J experts, each a GP conditioned on its own part of the readings, give a mean
μ_j and a variance v_j of the same latent function at every test input, with
one zero-mean prior 𝒩(0, σ_f²) for all of them. `combine_experts` needs nothing
else, and assumes that the parts are independent given the function value.
`nested_experts` also takes the covariances of the means, and needs no such
assumption.
"""

from __future__ import annotations

from typing import Literal

import einx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum, rearrange, reduce
from gaussx_linalg._linalg._schur import conditional_variance
from gaussx_linalg._primitives._solve import solve


def combine_experts(
    means: Float[Array, "J Nt"],
    variances: Float[Array, "J Nt"],
    prior_variance: Float[Array, "#Nt"] | Float[Array, ""] | float,
    *,
    rule: Literal[
        "product", "average", "committee", "robust_committee"
    ] = "robust_committee",
) -> tuple[Float[Array, " Nt"], Float[Array, " Nt"]]:
    """Combine the predictions of J experts by adding their precisions.

        1 / v = ∑_j β_j / v_j + (1 − ∑_j β_j) / σ_f²
        μ = v ∑_j β_j μ_j / v_j

    The rules differ in the votes β_j and in the prior term:

    | ``rule`` | β_j | Prior term | An input that no expert knows |
    |---|---|---|---|
    | ``"product"`` | 1 | left out | too sure: σ_f² / J |
    | ``"average"`` | 1 / J | zero | the prior |
    | ``"committee"`` | 1 | kept | the prior |
    | ``"robust_committee"`` | ½ log(σ_f² / v_j) | kept | the prior |

    The last three are the generalised product of experts, the Bayesian
    committee machine and the robust Bayesian committee machine. A committee
    counts the prior once, and the robust one also takes the vote away from an
    expert that has learned nothing at an input. Both assume that the experts'
    readings are independent given the function value. They never are quite, so
    ``v`` can come out below the variance given all the readings;
    `nested_experts` can't.

    Args:
        means: Mean μ_j of each expert at each test input, with the prior mean
            taken off.
        variances: Variance v_j of the latent function (without the noise) of
            each expert at each test input, above zero and at most
            ``prior_variance``.
        prior_variance: Prior variance σ_f² at the test inputs, the same for
            all experts.
        rule: Which rule to use.

    Returns:
        The combined mean and variance, one per test input.

    Raises:
        ValueError: If ``rule`` is not one of the four.

    Examples:
        Five experts that know nothing. The product is far too sure, and the
        committee gives back the prior:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> means, variances = jnp.zeros((5, 1)), jnp.full((5, 1), 4.0)
        >>> _, v = gaussx_infer.combine_experts(means, variances, 4.0, rule="product")
        >>> round(float(v[0]), 3)
        0.8
        >>> _, v = gaussx_infer.combine_experts(means, variances, 4.0, rule="committee")
        >>> round(float(v[0]), 3)
        4.0

    References:
        Tresp (2000), A Bayesian committee machine, Neural Computation 12.
        Cao and Fleet (2014), Generalized product of experts for automatic and
        principled fusion of Gaussian process predictions, arXiv:1410.7827.
        Deisenroth and Ng (2015), Distributed Gaussian processes, ICML.
    """
    prior = jnp.broadcast_to(
        jnp.asarray(prior_variance, dtype=variances.dtype), variances.shape[1:]
    )
    if rule in ("product", "committee"):
        votes = jnp.ones_like(variances)
    elif rule == "average":
        votes = jnp.full_like(variances, 1 / variances.shape[0])
    elif rule == "robust_committee":
        # round-off can leave a variance just above the prior: no vote then
        # a difference of logarithms, since the ratio can overflow in float32
        gain = einx.subtract("nt, j nt -> j nt", jnp.log(prior), jnp.log(variances))
        votes = 0.5 * jnp.maximum(gain, 0.0)
    else:
        raise ValueError(
            "rule must be 'product', 'average', 'committee' or "
            f"'robust_committee', got {rule!r}"
        )
    precisions = votes / variances
    precision = reduce(precisions, "j nt -> nt", "sum")
    if rule in ("committee", "robust_committee"):
        precision = precision + (1 - reduce(votes, "j nt -> nt", "sum")) / prior
    # shares of the precision first: precision times mean can overflow in float32
    shares = einx.divide("j nt, nt -> j nt", precisions, precision)
    return einsum(shares, means, "j nt, j nt -> nt"), 1 / precision


def nested_experts(
    means: Float[Array, "J Nt"],
    covariances: Float[Array, "Nt J J"],
    cross_covariances: Float[Array, "J Nt"],
    prior_variance: Float[Array, "#Nt"] | Float[Array, ""] | float,
) -> tuple[Float[Array, " Nt"], Float[Array, " Nt"]]:
    """Combine J experts by conditioning on their means (nested kriging).

        μ = cᵀ M⁻¹ m
        v = σ_f² − cᵀ M⁻¹ c

    at each test input, where m = (μ_1, …, μ_J) are the experts' means,
    M = Cov[m] and c = Cov[m, f]. The means are weighted sums of the readings,
    μ_j = w_jᵀ y_j, so they are jointly Gaussian with f and

        M_jk = w_jᵀ Cov[y_j, y_k] w_k,   c_j = w_jᵀ Cov[y_j, f].

    This is the exact posterior of f given the J numbers m. ``v`` is never
    below the variance given all the readings and never above that of the best
    expert, and the experts may share readings.

    Algorithm:
        1. Scale M to a unit diagonal. An expert with M_jj below ε² σ_f², with
           ε the machine precision, has learned nothing at this input and
           leaves the system.
        2. Solve for M⁻¹ c with one Cholesky factorisation per test input.

    Args:
        means: Mean μ_j of each expert at each test input, with the prior mean
            taken off.
        covariances: Covariance M of the experts' means at each test input,
            positive definite but for experts that have learned nothing. It is
            singular, and the result NaN, where two experts give the same mean:
            the same readings, or one shared noise-free reading at the input.
        cross_covariances: Covariance c of the experts' means with the latent
            function at each test input. For an expert that is a GP posterior
            under the same prior this is the diagonal of M.
        prior_variance: Prior variance σ_f² at the test inputs.

    Returns:
        The combined mean and variance, one per test input.

    Examples:
        Two noise-free readings of f with correlation 0.5 to it and 0.25 to
        each other, one per expert:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> w, y = 0.5, jnp.array([1.0, 2.0])
        >>> covariance = w**2 * jnp.array([[1.0, 0.25], [0.25, 1.0]])
        >>> mean, variance = gaussx_infer.nested_experts(
        ...     w * y[:, None], covariance[None], jnp.full((2, 1), w * 0.5), 1.0
        ... )
        >>> round(float(mean[0]), 3), round(float(variance[0]), 3)
        (1.2, 0.6)

    References:
        Rullière, Durrande, Bachoc and Chevalier (2018), Nested Kriging
        predictions for datasets with a large number of observations,
        Statistics and Computing 28.
    """

    prior = jnp.broadcast_to(
        jnp.asarray(prior_variance, dtype=means.dtype), means.shape[1:]
    )
    # below this an expert moves the answer by less than round-off, and the
    # products inside M can underflow
    floor = jnp.finfo(means.dtype).eps ** 2 * prior

    def solve_votes(
        M: Float[Array, "J J"], c: Float[Array, " J"], floor: Float[Array, ""]
    ) -> Float[Array, " J"]:
        diagonal = jnp.diag(M)
        known = diagonal > floor
        scale = jnp.where(known, 1 / jnp.sqrt(jnp.where(known, diagonal, 1.0)), 0.0)
        scaled = einx.multiply("j, j k, k -> j k", scale, M, scale)
        scaled = scaled + jnp.diag(jnp.where(known, 0.0, 1.0).astype(M.dtype))
        operator = lx.MatrixLinearOperator(scaled, lx.positive_semidefinite_tag)
        return scale * solve(operator, scale * c)

    votes = jax.vmap(solve_votes, in_axes=(0, 1, 0))(
        covariances, cross_covariances, floor
    )
    mean = einsum(votes, means, "nt j, j nt -> nt")
    cross = rearrange(cross_covariances, "j nt -> nt j")
    return mean, conditional_variance(prior, cross, votes)
