"""What a linear-Gaussian retrieval learns from its data (Rodgers 2000).

The retrieval observes a state x ∈ ℝⁿ through y = K x + ε, with Jacobian K of
size m × n, noise ε ~ 𝒩(0, S_ε) and prior x ~ 𝒩(x_a, S_a). Ŝ is the posterior
covariance, A the averaging kernel and F = Kᵀ S_ε⁻¹ K the Fisher information.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg
import lineax as lx
from jaxtyping import Array, Bool, Float

from gaussx_infer._einx import einsum
from gaussx_linalg._linalg._linalg import solve_columns
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._operators._sparse import SparseOperator
from gaussx_linalg._primitives._cholesky import cholesky, warn_dense_fallback
from gaussx_linalg._primitives._logdet import logdet


class InformationDiagnostics(eqx.Module):
    """Output of `information_diagnostics`.

    Attributes:
        averaging_kernel: A = Ŝ Kᵀ S_ε⁻¹ K, of size n × n.
        dofs: Degrees of freedom for signal, d_s = tr A.
        information_content: Shannon information content H, in nats.
        posterior_cov: The posterior covariance Ŝ, of size n × n.
        retrieval_noise_cov: S_m = A Ŝ, the measurement-noise part of the
            retrieval error, of size n × n.
    """

    averaging_kernel: Float[Array, "n n"]
    dofs: Float[Array, ""]
    information_content: Float[Array, ""]
    posterior_cov: Float[Array, "n n"]
    retrieval_noise_cov: Float[Array, "n n"]


def information_diagnostics(
    jacobian: Float[Array, "m n"],
    noise_cov: lx.AbstractLinearOperator,
    prior_cov: lx.AbstractLinearOperator,
) -> InformationDiagnostics:
    """Averaging kernel, DOFS and information content of a linear retrieval.

        Ŝ⁻¹ = Kᵀ S_ε⁻¹ K + S_a⁻¹
        A = Ŝ Kᵀ S_ε⁻¹ K
        d_s = tr A
        H = ½ (ln det S_a + ln det Ŝ⁻¹)
        S_m = A Ŝ

    H is the mutual information between the state and the measurement, and
    0 ≤ d_s ≤ min(n, m). See Rodgers (2000), *Inverse Methods for Atmospheric
    Sounding: Theory and Practice*, World Scientific, doi:10.1142/3171,
    chapters 2 and 3.

    Algorithm:
        1. Whiten with structured factors, K̃ = L_ε⁻¹ K and L_a⁻¹, where
           L_ε L_εᵀ = S_ε and L_a L_aᵀ = S_a, so neither covariance is
           materialised beyond the n × n outputs.
        2. Factor the stacked [K̃; L_a⁻¹] = [Q_K; Q_a] T by QR, so
           Ŝ⁻¹ = Tᵀ T without forming K̃ᵀ K̃, which would round away the prior
           when K̃ is large.
        3. Read the diagnostics off the factors: Ŝ = T⁻¹ T⁻ᵀ,
           A = T⁻¹ Q_Kᵀ K̃, since K̃ T⁻¹ = Q_K, and
           ln det Ŝ⁻¹ = 2 ∑ᵢ ln |T_ii|.

    A `gaussx_linalg.SparseOperator` covariance is materialised, with a warning: its
    Cholesky factor solves against the whole covariance and offers no whitening
    by its root.

    Args:
        jacobian: The Jacobian K of the forward model at the retrieval.
        noise_cov: The measurement-noise covariance S_ε, m × m.
        prior_cov: The prior covariance S_a, n × n.

    Returns:
        The five diagnostics, as dense arrays.

    Examples:
        One unit measurement of one state with a unit prior carries half a
        degree of freedom and ½ ln 2 nats:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_linalg
        >>> import gaussx_infer
        >>> identity = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> diagnostics = gaussx_infer.information_diagnostics(
        ...     jnp.ones((1, 1)), identity, identity
        ... )
        >>> round(float(diagnostics.dofs), 4)
        0.5
        >>> round(float(diagnostics.information_content), 4)
        0.3466
        >>> round(float(diagnostics.retrieval_noise_cov[0, 0]), 4)
        0.25
    """
    n_state = jacobian.shape[1]
    identity = jnp.eye(n_state, dtype=jacobian.dtype)
    # K̃ = L_ε⁻¹ K
    whitened_jacobian = solve_columns(_whitening_root(noise_cov), jacobian)
    # L_a⁻¹
    prior_root_inverse = solve_columns(_whitening_root(prior_cov), identity)
    # [K̃; L_a⁻¹] = [Q_K; Q_a] T, so Ŝ⁻¹ = Tᵀ T
    orthogonal, triangular = jnp.linalg.qr(
        jnp.vstack([whitened_jacobian, prior_root_inverse])
    )
    # T⁻¹
    triangular_inverse = jax.scipy.linalg.solve_triangular(
        triangular, identity, lower=False
    )
    # Ŝ = T⁻¹ T⁻ᵀ
    posterior_cov = symmetrize(
        einsum(triangular_inverse, triangular_inverse, "i k, j k -> i j")
    )
    # K̃ T⁻¹ = Q_K, the observation rows of Q; multiplying K̃ by T⁻¹ would cancel
    gain_factor = orthogonal[: jacobian.shape[0]]
    # A = Ŝ K̃ᵀ K̃ = T⁻¹ Q_Kᵀ K̃
    averaging_kernel = einsum(
        triangular_inverse, gain_factor, whitened_jacobian, "i k, m k, m j -> i j"
    )
    # S_m = A Ŝ
    retrieval_noise_cov = symmetrize(
        einsum(averaging_kernel, posterior_cov, "i k, k j -> i j")
    )
    # ln det Ŝ⁻¹ = 2 ∑ᵢ ln |T_ii|
    logdet_precision = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(triangular))))
    return InformationDiagnostics(
        averaging_kernel=averaging_kernel,
        # d_s = tr A
        dofs=jnp.trace(averaging_kernel),
        # H = ½ (ln det S_a + ln det Ŝ⁻¹)
        information_content=0.5 * (logdet(prior_cov) + logdet_precision),
        posterior_cov=posterior_cov,
        retrieval_noise_cov=retrieval_noise_cov,
    )


class CramerRaoBound(eqx.Module):
    """Output of `cramer_rao_bound`.

    Attributes:
        fisher_information: F = Kᵀ S_ε⁻¹ K, of size n × n.
        std: The smallest standard deviation an unbiased estimate of each
            parameter can have, ∞ where the data do not see the parameter.
        observed: Whether the data see each parameter.
    """

    fisher_information: Float[Array, "n n"]
    std: Float[Array, " n"]
    observed: Bool[Array, " n"]


def cramer_rao_bound(
    jacobian: Float[Array, "m n"],
    noise_cov: lx.AbstractLinearOperator,
    *,
    rtol: float = 1e-10,
    null_share: float = 1e-8,
) -> CramerRaoBound:
    """The spread each parameter could reach from the data alone, with no prior.

        F = Kᵀ S_ε⁻¹ K
        stdₐ = √[F⁻¹]ₐₐ

    It is the counterpart of `information_diagnostics` without S_a: where the
    posterior spread is much smaller than ``std``, the prior set the parameter.
    See Rodgers (2000), *Inverse Methods for Atmospheric Sounding: Theory and
    Practice*, World Scientific, doi:10.1142/3171, chapter 2.

    F may be singular. A parameter that the data do not see has ``std`` = ∞, and
    the others get the bound from the pseudo-inverse. F carries the parameters'
    units, so its null space is found on the correlation form, which does not:
    rescaling one parameter rescales its own bound and changes no other.

    Algorithm:
        1. Whiten with a structured factor, K̃ = L_ε⁻¹ K, where L_ε L_εᵀ = S_ε.
        2. Scale to C = D F D with Dₐₐ = Fₐₐ^{−1/2}, or 0 where Fₐₐ = 0, and
           eigendecompose C = W diag(μ) Wᵀ.
        3. Keep the eigenvalues μₖ > ``rtol`` μ_max; then
           stdₐ = Dₐₐ (∑ₖ Wₐₖ² / μₖ)^{1/2} over the kept k.
        4. Parameter a is unseen where Fₐₐ = 0, or where the dropped
           eigenvectors hold more than ``null_share`` of it, ∑ₖ Wₐₖ² over the
           dropped k.

    A `gaussx_linalg.SparseOperator` covariance is materialised, with a warning.

    Args:
        jacobian: The Jacobian K of the forward model at the fit.
        noise_cov: The measurement-noise covariance S_ε, m × m.
        rtol: The share of the largest eigenvalue of C below which a direction
            counts as unseen. Never less than n machine epsilons of the dtype,
            the rounding of C.
        null_share: The share of a parameter in unseen directions, between 0 and
            1, above which the parameter is unseen.

    Returns:
        F, the bound and which parameters are seen, as dense arrays.

    Examples:
        Two measurements of the first parameter, of noise 1, and none of the
        second:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> bound = gaussx_infer.cramer_rao_bound(
        ...     jnp.array([[1.0, 0.0], [1.0, 0.0]]),
        ...     lx.DiagonalLinearOperator(jnp.ones(2)),
        ... )
        >>> [round(float(std), 4) for std in bound.std]
        [0.7071, inf]
        >>> bound.observed.tolist()
        [True, False]
    """
    # K̃ = L_ε⁻¹ K
    whitened_jacobian = solve_columns(_whitening_root(noise_cov), jacobian)
    # F = K̃ᵀ K̃
    fisher_information = symmetrize(
        einsum(whitened_jacobian, whitened_jacobian, "m i, m j -> i j")
    )
    # Dₐₐ = Fₐₐ^{−1/2}, and 0 where Fₐₐ = 0
    diagonal = jnp.diag(fisher_information)
    has_signal = diagonal > 0
    scale = jnp.where(
        has_signal, 1.0 / jnp.sqrt(jnp.where(has_signal, diagonal, 1.0)), 0.0
    )
    # C = D F D = W diag(μ) Wᵀ
    correlation = scale[:, None] * fisher_information * scale[None, :]
    eigenvalues, eigenvectors = jnp.linalg.eigh(correlation)
    # μₖ > r μ_max, with r no less than the rounding of C
    rounding = jacobian.shape[1] * jnp.finfo(correlation.dtype).eps
    is_informative = eigenvalues > jnp.maximum(rtol, rounding) * eigenvalues[-1]
    # Wₐₖ²
    shares = eigenvectors**2
    # ∑ₖ Wₐₖ² / μₖ over the informative k
    inverse = jnp.where(
        is_informative, 1.0 / jnp.where(is_informative, eigenvalues, 1.0), 0.0
    )
    scaled_variance = einsum(shares, inverse, "a k, k -> a")
    # ∑ₖ Wₐₖ² over the others
    unseen_share = einsum(shares, jnp.where(is_informative, 0.0, 1.0), "a k, k -> a")
    observed = has_signal & (unseen_share <= null_share)
    return CramerRaoBound(
        fisher_information=fisher_information,
        # stdₐ = Dₐₐ (∑ₖ Wₐₖ² / μₖ)^{1/2}
        std=jnp.where(observed, scale * jnp.sqrt(scaled_variance), jnp.inf),
        observed=observed,
    )


def _whitening_root(
    covariance: lx.AbstractLinearOperator,
) -> lx.AbstractLinearOperator:
    """A lower factor L of a covariance S = L Lᵀ, to whiten with L⁻¹.

    Args:
        covariance: The covariance S.

    Returns:
        L as a lineax operator, structured where S is. A `gaussx_linalg.SparseOperator`
        is materialised, since its factor does not solve against its root.
    """
    if isinstance(covariance, SparseOperator):
        warn_dense_fallback(
            "A SparseOperator covariance is materialised to whiten with its "
            "Cholesky root; pass a diagonal, Kronecker or "
            "block-diagonal covariance to keep its structure."
        )
        covariance = lx.MatrixLinearOperator(
            covariance.as_matrix(), lx.positive_semidefinite_tag
        )
    return cholesky(covariance)
