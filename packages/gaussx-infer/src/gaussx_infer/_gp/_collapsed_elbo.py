"""Collapsed bounds on the evidence of sparse GP regression (Titsias).

X stacks the N training inputs and X_ℐ the N_ℐ inducing inputs of the
inducing set ℐ, so K_XX is the N × N prior kernel matrix, K_Xℐ the N × N_ℐ
cross-covariance (K_ℐX = K_Xℐᵀ), K_ℐℐ = L_ℐℐ L_ℐℐᵀ the inducing kernel
matrix and Q_XX = K_Xℐ K_ℐℐ⁻¹ K_ℐX the Nyström matrix; Σ_ε = diag(σ_ε²) is
the noise covariance, with one variance for all observations or one for each.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import lineax as lx
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Float

from gaussx_infer._einx import einsum, rearrange
from gaussx_infer._gaussians._gaussian import _LOG_2PI
from gaussx_linalg._linalg._linalg import solve_columns
from gaussx_linalg._primitives._cholesky import cholesky
from gaussx_linalg._primitives._logdet import cholesky_logdet


def collapsed_elbo(
    y: Float[Array, " N"],
    K_xx_diag: Float[Array, " N"],
    K_xz: Float[Array, "N M"],
    K_zz: Float[Array, "M M"] | lx.AbstractLinearOperator,
    noise_var: float | Float[Array, ""] | Float[Array, " N"],
    *,
    jitter: float = 1e-6,
) -> Float[Array, ""]:
    """Collapsed ELBO (Titsias bound) for sparse GP regression.

        ELBO = log 𝒩(y; 0, Q_XX + Σ_ε) − tr(Σ_ε⁻¹ (K_XX − Q_XX)) / 2

    The optimal q(f_ℐ) is integrated out analytically. With
    A = L_ℐℐ⁻¹ K_ℐX Σ_ε^(−1/2), so that Σ_ε^(−1/2) Q_XX Σ_ε^(−1/2) = Aᵀ A, the
    matrix determinant lemma and Woodbury's identity reduce everything to the
    N_ℐ × N_ℐ matrix B = I + A Aᵀ = L_B L_Bᵀ, at O(N N_ℐ² + N_ℐ³) cost. With
    r = Σ_ε^(−1/2) y:

        log det(Q_XX + Σ_ε) = Σₙ log σ²_ε,n + log det B
        yᵀ (Q_XX + Σ_ε)⁻¹ y = ‖r‖² − ‖L_B⁻¹ A r‖²
        tr(Σ_ε⁻¹ Q_XX) = ‖A‖_F²

    K_ℐℐ is factorised with `gaussx_linalg.cholesky`, so its triangular solves are
    structured; B is the only dense factorisation.

    Algorithm:
        1. Add the jitter to K_ℐℐ (dense and diagonal inputs only), factorise
           K_ℐℐ = L_ℐℐ L_ℐℐᵀ and whiten A = L_ℐℐ⁻¹ K_ℐX Σ_ε^(−1/2).
        2. Form B = I + A Aᵀ and factorise B = L_B L_Bᵀ.
        3. Take log det(Q_XX + Σ_ε) from the noise and L_B.
        4. Take the quadratic form from one triangular solve with L_B.
        5. Subtract half the trace gap tr(Σ_ε⁻¹ (K_XX − Q_XX)).

    Args:
        y: Observations y.
        K_xx_diag: Prior variances diag(K_XX) at the training inputs.
        K_xz: Cross-covariance K_Xℐ between the training inputs and the
            inducing inputs.
        K_zz: Inducing kernel matrix K_ℐℐ, as a dense array or a PSD
            operator. A `Kronecker` / `BlockDiag` operator is factorised
            per factor.
        noise_var: Observation noise variance σ_ε²: a scalar, or one variance
            per observation.
        jitter: Diagonal jitter added to ``K_zz`` before the Cholesky
            factorisation, for a dense array, `lineax.MatrixLinearOperator`
            or `lineax.DiagonalLinearOperator`. It is **not** added to other
            structured operators (it would destroy their structure):
            include any jitter in the operator itself, e.g. per factor.

    Returns:
        The scalar ELBO.

    Examples:
        With the inducing inputs at the training inputs, Q_XX = K_XX, the
        trace penalty vanishes and the bound is the exact log marginal
        likelihood:

        >>> import jax.numpy as jnp
        >>> import jax.scipy.stats as jss
        >>> import gaussx_infer
        >>> K = jnp.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 1.0]])
        >>> y = jnp.array([0.3, -0.2, 0.5])
        >>> elbo = gaussx_infer.collapsed_elbo(y, jnp.diag(K), K, K, 0.1, jitter=0.0)
        >>> exact = jss.multivariate_normal.logpdf(
        ...     y, jnp.zeros(3), K + 0.1 * jnp.eye(3)
        ... )
        >>> bool(jnp.allclose(elbo, exact, atol=1e-4))
        True

        Fewer inducing inputs give a lower bound:

        >>> sparse = gaussx_infer.collapsed_elbo(
        ...     y, jnp.diag(K), K[:, :1], K[:1, :1], 0.1
        ... )
        >>> bool(sparse < elbo)
        True

    See Also:
        `collapsed_upper_bound`: The bound from above, which says how far the
        ELBO can still be from the evidence.
        `cg_evidence_bounds`: Tighter bounds, at a few products with K_XX.
        `variational_elbo_gaussian`: The uncollapsed (SVGP; Hensman et al.,
        2013) bound, which keeps q(f_ℐ) explicit.

    References:
        Titsias, M. (2009). Variational learning of inducing variables in
        sparse Gaussian processes. *AISTATS*.
    """
    scaled = _scale_by_noise(y, K_xx_diag, K_xz, K_zz, noise_var, jitter)
    # B = I + A Aᵀ = L_B L_Bᵀ
    b_factor = _capacitance_factor(scaled.gram)
    # log det(Q_XX + Σ_ε) = Σₙ log σ²_ε,n + log det B
    logdet = scaled.noise_logdet + cholesky_logdet(b_factor)
    # L_B⁻¹ A r
    b_whitened_obs = solve_triangular(b_factor, scaled.projected_obs, lower=True)
    # yᵀ (Q_XX + Σ_ε)⁻¹ y = ‖r‖² − ‖L_B⁻¹ A r‖²
    mahalanobis = scaled.obs_norm - jnp.sum(b_whitened_obs**2)
    # log det(Q_XX + Σ_ε) + yᵀ (Q_XX + Σ_ε)⁻¹ y + N log 2π
    gaussian_terms = logdet + mahalanobis + y.shape[0] * _LOG_2PI
    # ELBO = log 𝒩(y; 0, Q_XX + Σ_ε) − tr(Σ_ε⁻¹ (K_XX − Q_XX)) / 2
    return -0.5 * (gaussian_terms + scaled.trace_gap)


def collapsed_upper_bound(
    y: Float[Array, " N"],
    K_xx_diag: Float[Array, " N"],
    K_xz: Float[Array, "N M"],
    K_zz: Float[Array, "M M"] | lx.AbstractLinearOperator,
    noise_var: float | Float[Array, ""] | Float[Array, " N"],
    *,
    jitter: float = 1e-6,
) -> Float[Array, ""]:
    """Upper bound on the evidence of GP regression, from inducing inputs.

    With t = tr(Σ_ε⁻¹ (K_XX − Q_XX)), the variance the inducing inputs miss in
    units of the noise:

        U = −½ log det(Q_XX + Σ_ε) − ½ yᵀ (Q_XX + (1 + t) Σ_ε)⁻¹ y − ½ N log 2π

    `collapsed_elbo` ≤ log p(y) ≤ U, so a small distance between the two
    proves that the inducing inputs are enough for these hyperparameters,
    without the O(N³) evidence. It holds because K_XX ⪰ Q_XX bounds the
    log-determinant, and because K_XX − Q_XX ⪯ t Σ_ε bounds the quadratic
    form: a positive semidefinite matrix is at most its trace. With equal
    noise it is the bound of Titsias (2014).

    Algorithm:
        1. Form A, B and t as in `collapsed_elbo`.
        2. Take log det(Q_XX + Σ_ε) from B = I + A Aᵀ.
        3. Take the quadratic form from C = I + A Aᵀ / (1 + t) = L_C L_Cᵀ.

    Args:
        y: Observations y.
        K_xx_diag: Prior variances diag(K_XX) at the training inputs.
        K_xz: Cross-covariance K_Xℐ between the training inputs and the
            inducing inputs.
        K_zz: Inducing kernel matrix K_ℐℐ, as a dense array or a PSD operator.
        noise_var: Observation noise variance σ_ε²: a scalar, or one variance
            per observation.
        jitter: Diagonal jitter added to ``K_zz``, as in `collapsed_elbo`.

    Returns:
        The scalar upper bound.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> K = jnp.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 1.0]])
        >>> y = jnp.array([0.3, -0.2, 0.5])
        >>> args = (y, jnp.diag(K), K[:, :1], K[:1, :1], 0.1)
        >>> lower = gaussx_infer.collapsed_elbo(*args)
        >>> upper = gaussx_infer.collapsed_upper_bound(*args)
        >>> bool(lower < upper)
        True

    See Also:
        `collapsed_elbo`: The lower bound, which is the one to maximise.

    References:
        Titsias, M. (2014). Variational inference for Gaussian and
        determinantal point processes. *NIPS Workshop on Advances in
        Variational Inference*.
    """
    scaled = _scale_by_noise(y, K_xx_diag, K_xz, K_zz, noise_var, jitter)
    # B = I + A Aᵀ = L_B L_Bᵀ
    b_factor = _capacitance_factor(scaled.gram)
    # log det(Q_XX + Σ_ε) = Σₙ log σ²_ε,n + log det B
    logdet = scaled.noise_logdet + cholesky_logdet(b_factor)
    # 1 + t; t ≥ 0, so a negative value is rounding
    inflation = 1.0 + jnp.maximum(scaled.trace_gap, 0.0)
    # C = I + A Aᵀ / (1 + t) = L_C L_Cᵀ
    c_factor = _capacitance_factor(scaled.gram / inflation)
    # L_C⁻¹ A r
    c_whitened_obs = solve_triangular(c_factor, scaled.projected_obs, lower=True)
    # ‖L_C⁻¹ A r‖² / (1 + t)
    explained_norm = jnp.sum(c_whitened_obs**2) / inflation
    # yᵀ (Q_XX + (1 + t) Σ_ε)⁻¹ y = (‖r‖² − ‖L_C⁻¹ A r‖² / (1 + t)) / (1 + t)
    mahalanobis = (scaled.obs_norm - explained_norm) / inflation
    # U
    return -0.5 * (logdet + mahalanobis + y.shape[0] * _LOG_2PI)


def collapsed_elbo_from_statistics(
    Y: Float[Array, "N P"],
    psi0: Float[Array, ""],
    psi1: Float[Array, "N M"],
    psi2: Float[Array, "M M"],
    K_zz: Float[Array, "M M"] | lx.AbstractLinearOperator,
    noise_var: float | Float[Array, ""],
    *,
    jitter: float = 1e-6,
) -> Float[Array, ""]:
    """Collapsed ELBO from the kernel's expectations over uncertain inputs.

    When the input of observation n is only known as a law q(xₙ), the bound
    needs the kernel through three expectations:

        Ψ₀ = Σₙ E[k(xₙ, xₙ)],  Ψ₁ = E[K_Xℐ],  Ψ₂ = Σₙ E[k(ℐ, xₙ) k(xₙ, ℐ)]

    The P outputs share the kernel and the noise. With the scalar noise
    variance σ_ε², G = L_ℐℐ⁻¹ Ψ₂ L_ℐℐ⁻ᵀ / σ_ε², B = I + G = L_B L_Bᵀ and
    C = L_B⁻¹ L_ℐℐ⁻¹ Ψ₁ᵀ Y / σ_ε²:

        ELBO = −½ N P log(2π σ_ε²) − ½ P log det B
               − ½ ‖Y‖_F² / σ_ε² + ½ ‖C‖_F² − ½ P (Ψ₀ / σ_ε² − tr G)

    It is the likelihood part of the Bayesian GP-LVM; subtract
    KL(q(X) ‖ p(X)) for the full bound. Inputs that are known give
    Ψ₀ = tr K_XX, Ψ₁ = K_Xℐ, Ψ₂ = K_ℐX K_Xℐ, and the sum of `collapsed_elbo`
    over the outputs. The observations enter through Ψ₁ alone, so the cost
    is O(N N_ℐ P + N_ℐ³) once the expectations are there.

    Use it in float64. Whitening an already summed Ψ₂ magnifies its rounding
    by up to 1 / λ_min(K_ℐℐ), and in float32 with close inducing inputs B is
    then no longer positive definite: the result is NaN unless the jitter is
    raised to about 1e-3. `collapsed_elbo` whitens K_ℐX first and has no such
    limit.

    Algorithm:
        1. Factorise K_ℐℐ = L_ℐℐ L_ℐℐᵀ (with the jitter), and whiten Ψ₂ on
           both sides to G.
        2. Factorise B = I + G = L_B L_Bᵀ.
        3. Whiten Ψ₁ᵀ Y with L_ℐℐ, then with L_B, to C.
        4. Add the log-determinant, the quadratic form and the trace gap.

    Args:
        Y: Observations Y, one column per output.
        psi0: Ψ₀, the expected prior variances, summed over the observations.
        psi1: Ψ₁, the expected cross-covariance with the inducing inputs.
        psi2: Ψ₂, the expected products of cross-covariances, summed over the
            observations.
        K_zz: Inducing kernel matrix K_ℐℐ, as a dense array or a PSD operator.
        noise_var: Observation noise variance σ_ε², one for all observations:
            Ψ₂ is a sum over the observations, so it can't be weighted here.
        jitter: Diagonal jitter added to ``K_zz``, to the inputs `collapsed_elbo`
            adds it to. Float32 needs a larger one, see above.

    Returns:
        The scalar ELBO, summed over the outputs.

    Raises:
        ValueError: If ``noise_var`` is not a scalar.

    Examples:
        With known inputs it equals `collapsed_elbo`:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> K = jnp.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 1.0]])
        >>> Y = jnp.array([[0.3], [-0.2], [0.5]])
        >>> K_xz, K_zz = K[:, :2], K[:2, :2]
        >>> bound = gaussx_infer.collapsed_elbo_from_statistics(
        ...     Y, jnp.trace(K), K_xz, K_xz.T @ K_xz, K_zz, 0.1
        ... )
        >>> elbo = gaussx_infer.collapsed_elbo(Y[:, 0], jnp.diag(K), K_xz, K_zz, 0.1)
        >>> bool(jnp.allclose(bound, elbo, atol=1e-4))
        True

    References:
        Titsias, M. & Lawrence, N. (2010). Bayesian Gaussian process latent
        variable model. *AISTATS*.
    """
    if jnp.ndim(noise_var) != 0:
        raise ValueError(
            "collapsed_elbo_from_statistics takes one noise variance for all "
            f"observations, got shape {jnp.shape(noise_var)}."
        )
    num_samples, num_outputs = Y.shape
    num_values = num_samples * num_outputs
    # K_ℐℐ = L_ℐℐ L_ℐℐᵀ
    inducing_factor = cholesky(_jittered(K_zz, jitter))

    # --- whiten the statistics ---
    # L_ℐℐ⁻¹ Ψ₂
    half_whitened = solve_columns(inducing_factor, psi2)
    # Ψ₂ L_ℐℐ⁻ᵀ
    half_whitened_t = rearrange(half_whitened, "row col -> col row")
    # G = L_ℐℐ⁻¹ Ψ₂ L_ℐℐ⁻ᵀ / σ_ε²
    scaled_gram = solve_columns(inducing_factor, half_whitened_t) / noise_var
    # Ψ₁ᵀ Y
    projected_obs = einsum(psi1, Y, "sample inducing, sample out -> inducing out")
    # L_ℐℐ⁻¹ Ψ₁ᵀ Y / σ_ε²
    whitened_obs = solve_columns(inducing_factor, projected_obs) / noise_var

    # --- the bound ---
    # B = I + G = L_B L_Bᵀ
    b_factor = _capacitance_factor(scaled_gram)
    # N P log(2π σ_ε²) + P log det B
    noise_logdet = num_values * (jnp.log(noise_var) + _LOG_2PI)
    logdet = noise_logdet + num_outputs * cholesky_logdet(b_factor)
    # C = L_B⁻¹ L_ℐℐ⁻¹ Ψ₁ᵀ Y / σ_ε²
    b_whitened_obs = solve_triangular(b_factor, whitened_obs, lower=True)
    # ‖Y‖_F² / σ_ε² − ‖C‖_F²
    mahalanobis = jnp.sum(Y**2) / noise_var - jnp.sum(b_whitened_obs**2)
    # P (Ψ₀ / σ_ε² − tr G)
    trace_gap = num_outputs * (psi0 / noise_var - jnp.trace(scaled_gram))
    # ELBO
    return -0.5 * (logdet + mahalanobis + trace_gap)


class _ScaledProblem(NamedTuple):
    """A sparse regression in units of its noise, reduced to N_ℐ dimensions.

    Attributes:
        gram: A Aᵀ, with A = L_ℐℐ⁻¹ K_ℐX Σ_ε^(−1/2).
        projected_obs: A r, with r = Σ_ε^(−1/2) y.
        obs_norm: ‖r‖² = yᵀ Σ_ε⁻¹ y.
        noise_logdet: log det Σ_ε.
        trace_gap: tr(Σ_ε⁻¹ (K_XX − Q_XX)).
        scaled_cross: A itself, N_ℐ × N.
        scaled_obs: r itself.
        noise_scale: σ_ε, one per observation.
    """

    gram: Float[Array, "M M"]
    projected_obs: Float[Array, " M"]
    obs_norm: Float[Array, ""]
    noise_logdet: Float[Array, ""]
    trace_gap: Float[Array, ""]
    scaled_cross: Float[Array, "M N"]
    scaled_obs: Float[Array, " N"]
    noise_scale: Float[Array, " N"]


def _scale_by_noise(
    y: Float[Array, " N"],
    K_xx_diag: Float[Array, " N"],
    K_xz: Float[Array, "N M"],
    K_zz: Float[Array, "M M"] | lx.AbstractLinearOperator,
    noise_var: float | Float[Array, ""] | Float[Array, " N"],
    jitter: float,
) -> _ScaledProblem:
    """Whiten by K_ℐℐ and by the noise: everything the two bounds share."""
    num_samples = y.shape[0]
    if jnp.shape(noise_var) not in ((), (num_samples,)):
        raise ValueError(
            f"noise_var must be a scalar or have shape ({num_samples},), one "
            f"variance per observation, got shape {jnp.shape(noise_var)}."
        )
    # K_ℐℐ + jitter I = L_ℐℐ L_ℐℐᵀ, structured where possible
    inducing_factor = cholesky(_jittered(K_zz, jitter))
    # K_ℐX = K_Xℐᵀ
    cross_covariance_t = rearrange(K_xz, "sample inducing -> inducing sample")
    # V_X = L_ℐℐ⁻¹ K_ℐX
    whitened_cross = solve_columns(inducing_factor, cross_covariance_t)

    # σ_ε², one per observation; the product keeps the data's dtype for a float
    noise_vector = noise_var * jnp.ones(num_samples, dtype=whitened_cross.dtype)
    # σ_ε
    noise_scale = jnp.sqrt(noise_vector)
    # A = V_X Σ_ε^(−1/2)
    scaled_cross = whitened_cross / noise_scale
    # r = Σ_ε^(−1/2) y
    scaled_obs = y / noise_scale
    # A Aᵀ
    gram = einsum(scaled_cross, scaled_cross, "row sample, col sample -> row col")
    # tr(Σ_ε⁻¹ K_XX) − tr(Σ_ε⁻¹ Q_XX), where tr(Σ_ε⁻¹ Q_XX) = ‖A‖_F²
    trace_gap = jnp.sum(K_xx_diag / noise_vector) - jnp.sum(scaled_cross**2)
    return _ScaledProblem(
        gram=gram,
        projected_obs=scaled_cross @ scaled_obs,
        obs_norm=jnp.sum(scaled_obs**2),
        noise_logdet=jnp.sum(jnp.log(noise_vector)),
        trace_gap=trace_gap,
        scaled_cross=scaled_cross,
        scaled_obs=scaled_obs,
        noise_scale=noise_scale,
    )


def _capacitance_factor(gram: Float[Array, "M M"]) -> Float[Array, "M M"]:
    """Lower Cholesky factor of I + G, for a dense PSD G."""
    identity = jnp.eye(gram.shape[0], dtype=gram.dtype)
    # B = I + G
    b_matrix = identity + gram
    b_operator = lx.MatrixLinearOperator(b_matrix, lx.positive_semidefinite_tag)
    # B = L_B L_Bᵀ
    return cholesky(b_operator).as_matrix()


def _jittered(
    inducing_kernel: Float[Array, "M M"] | lx.AbstractLinearOperator,
    jitter: float,
) -> lx.AbstractLinearOperator:
    """K_ℐℐ + jitter I for dense and diagonal inputs; other operators unchanged.

    Args:
        inducing_kernel: Inducing kernel matrix K_ℐℐ, as an array or an
            operator.
        jitter: Diagonal jitter added to dense and diagonal K_ℐℐ.

    Returns:
        A PSD operator: K_ℐℐ + jitter I for a dense array,
        `lineax.MatrixLinearOperator` or `lineax.DiagonalLinearOperator`,
        otherwise ``inducing_kernel`` itself.
    """
    if isinstance(inducing_kernel, lx.DiagonalLinearOperator):
        # diag(K_ℐℐ) + jitter
        jittered_diagonal = lx.diagonal(inducing_kernel) + jitter
        return lx.DiagonalLinearOperator(jittered_diagonal)
    if isinstance(inducing_kernel, lx.MatrixLinearOperator):
        inducing_kernel = inducing_kernel.as_matrix()
    if isinstance(inducing_kernel, lx.AbstractLinearOperator):
        return inducing_kernel
    inducing_size = inducing_kernel.shape[0]
    identity = jnp.eye(inducing_size, dtype=inducing_kernel.dtype)
    # jitter I
    jitter_matrix = jitter * identity
    # K_ℐℐ + jitter I
    jittered_kernel = inducing_kernel + jitter_matrix
    return lx.MatrixLinearOperator(jittered_kernel, lx.positive_semidefinite_tag)
