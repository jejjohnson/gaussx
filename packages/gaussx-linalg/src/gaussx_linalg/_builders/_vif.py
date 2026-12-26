"""Vecchia with inducing points (VIF): a low rank, and neighbours for what it leaves.

    Σ = K_XX + diag(τ²) = U Uᵀ + R,   U = K_XZ L_Z⁻ᵀ,   K_ZZ = L_Z L_Zᵀ
    Σ̃ = U Uᵀ + R̃,   R̃⁻¹ = (I − A)ᵀ D⁻¹ (I − A)

The M inducing inputs Z carry the large scale. The remainder R is again a covariance,
r(x, x') = k(x, x') − u(x)ᵀ u(x') with the nugget on its diagonal, and it is short, so
a Vecchia approximation with a few neighbours is a good one (Gyger, Furrer & Sigrist,
2026). With no neighbours Σ̃ is FITC, with no inducing inputs it is Vecchia, and with
all neighbours it is Σ for any Z.

Everything goes through the M × M capacitance C = I + Uᵀ R̃⁻¹ U = L_C L_Cᵀ.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
from jaxtyping import Array, ArrayLike, Float, Int

from gaussx_linalg._builders._vecchia import (
    vecchia_factors,
    vecchia_precision,
    vecchia_whiten,
)
from gaussx_linalg._builders._vecchia_neighbors import vecchia_neighbors
from gaussx_linalg._linalg._kernel_diagonal import kernel_diagonal
from gaussx_linalg._linalg._safe_cholesky import safe_cholesky
from gaussx_linalg._operators._low_rank_update import LowRankUpdate
from gaussx_linalg._primitives._inv import inv
from gaussx_linalg._primitives._logdet import cholesky_logdet


# Columns of U whitened at a time: each one gathers N k numbers
_COLUMNS = 16


class Remainder(eqx.Module):
    """What inducing inputs leave of a kernel: r(x, x') = k(x, x') − u(x)ᵀ u(x').

    A Gram callable on the stacked inputs [x, u(x)], so the Vecchia functions take it
    like any other kernel, and u is computed once per point.

    Attributes:
        kernel: Gram function of k.
        Z: Inducing inputs.
        factor: Lower Cholesky factor L_Z of K_ZZ.
    """

    kernel: Callable[[Array, Array], Array]
    Z: Float[Array, "M d"]
    factor: Float[Array, "M M"]

    def features(self, X: Float[Array, "n d"]) -> Float[Array, "n M"]:
        """U = K_XZ L_Z⁻ᵀ, so that U Uᵀ = K_XZ K_ZZ⁻¹ K_ZX."""
        if self.Z.shape[0] == 0:
            # a kernel may reject an empty block
            return jnp.zeros((X.shape[0], 0), dtype=X.dtype)
        # Uᵀ = L_Z⁻¹ K_ZX
        return jsl.solve_triangular(self.factor, self.kernel(self.Z, X), lower=True).T

    def stack(self, X: Float[Array, "n d"]) -> Float[Array, "n d+M"]:
        """The inputs that the remainder is a kernel on, [x, u(x)] in each row."""
        return jnp.column_stack([X, self.features(X)])

    def __call__(
        self, left: Float[Array, "a d+M"], right: Float[Array, "b d+M"]
    ) -> Float[Array, "a b"]:
        d = self.Z.shape[1]
        # jnp, not einx: einx rejects the empty axis of M = 0
        low_rank = left[:, d:] @ right[:, d:].T
        # r(x, x') = k(x, x') − u(x)ᵀ u(x')
        return self.kernel(left[:, :d], right[:, :d]) - low_rank


def inducing_remainder(
    kernel: Callable[[Array, Array], Array],
    Z: Float[Array, "M d"],
    jitter: float | None = None,
) -> Remainder:
    """The `Remainder` of a kernel after the inducing inputs Z.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        Z: Inducing inputs; none is allowed, and leaves the kernel as it is.
        jitter: Relative jitter β on the diagonal of K_ZZ, as in `vecchia_factors`.

    Returns:
        The remainder, with K_ZZ factorised.
    """
    if Z.shape[0] == 0:
        return Remainder(kernel, Z, jnp.zeros((0, 0), dtype=Z.dtype))
    variances = kernel_diagonal(kernel, Z)
    if jitter is None:
        jitter = 100.0 * float(jnp.finfo(variances.dtype).eps)
    # K_ZZ + β diag(k(z_m, z_m))
    gram = kernel(Z, Z) + jnp.diag(jitter * variances)
    factor = safe_cholesky(lx.MatrixLinearOperator(gram, lx.positive_semidefinite_tag))
    return Remainder(kernel, Z, factor)


def floored_nugget(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    nugget: Float[ArrayLike, " n"] | float,
    jitter: float | None = None,
) -> Float[Array, " *shape"]:
    """τ² + β max_j k(x_j, x_j), the diagonal that the remainder gets.

    `vecchia_factors` would scale its jitter β with the remainder, which can be smaller
    than the rounding error of k(x, x') − u(x)ᵀ u(x'). That error scales with k.

    Args:
        kernel: Gram function of k, not of the remainder.
        X: Inputs.
        nugget: Noise variance τ².
        jitter: Relative jitter β, as in `vecchia_factors`.

    Returns:
        The nugget to use with the remainder, together with ``jitter=0``.
    """
    variances = kernel_diagonal(kernel, X)
    if jitter is None:
        jitter = 100.0 * float(jnp.finfo(variances.dtype).eps)
    return jnp.asarray(nugget) + jitter * jnp.max(variances)


def vif_neighbors(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    *,
    num_neighbors: int,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    new_inputs: Float[Array, "p d"] | None = None,
    jitter: float | None = None,
    chunk_size: int = 256,
) -> Int[Array, "rows k"]:
    """Conditioning sets in the remainder: the k earlier points with the most to add.

        c(i) = the k indices j < i with the largest |r_ij| / √(r_ii r_jj)

    where r_ij = k(x_i, x_j) − u_iᵀ u_j, with the nugget on the diagonal, is the
    covariance that the inducing inputs do not explain. It is not stationary, so the
    nearest points are not always the best ones. `vecchia_neighbors` on that
    covariance: O(n² (d + M)) time.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        Z: Inducing inputs, one row each.
        num_neighbors: Size k of a conditioning set.
        nugget: Noise variance τ², a scalar or one per point.
        new_inputs: Places X* to predict at. Row i then holds the k points of all of
            ``X`` that are most related to x*_i in the remainder.
        jitter: Relative jitter, as in `vif_factors`.
        chunk_size: Rows searched at a time. It changes the memory, not the result.

    Returns:
        The indices, closest first. A row with fewer than k earlier points ends in −1.

    Examples:
        On a line with an exponential kernel, an inducing input at 1.5 cuts the points
        on its two sides apart, so the last point listens to its own side first:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[1.4], [3.0], [1.7]])
        >>> Z = jnp.array([[1.5]])
        >>> gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=1).tolist()
        [[-1], [0], [0]]
        >>> gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=1).tolist()[2]
        [1]
    """
    remainder = inducing_remainder(kernel, Z, jitter)
    return vecchia_neighbors(
        remainder,
        remainder.stack(X),
        num_neighbors=num_neighbors,
        nugget=floored_nugget(kernel, X, nugget, jitter),
        new_inputs=None if new_inputs is None else remainder.stack(new_inputs),
        chunk_size=chunk_size,
    )


class VIFFactors(eqx.Module):
    """The factors of Σ̃ = U Uᵀ + R̃, with its solve and its log-determinant.

    Built by `vif_factors`. Memory O(N (M + k)); Σ̃ is never formed.

    Attributes:
        features: The low-rank factor U.
        weights: Weights A of the neighbours in the remainder, one row per point.
        variances: Leftover variances d, the diagonal of D.
        neighbors: The conditioning sets, −1 in the empty slots.
        capacitance: Lower Cholesky factor L_C of C = I + Uᵀ R̃⁻¹ U.
    """

    features: Float[Array, "n M"]
    weights: Float[Array, "n k"]
    variances: Float[Array, " n"]
    neighbors: Int[Array, "n k"]
    capacitance: Float[Array, "M M"]

    def _precision_mv(self, vector: Float[Array, " n"]) -> Float[Array, " n"]:
        """R̃⁻¹ b = Wᵀ W b with W = D^(−1/2) (I − A)."""

        def whiten(values: Float[Array, " n"]) -> Float[Array, " n"]:
            return vecchia_whiten(self.weights, self.variances, self.neighbors, values)

        # z = W b and the map w ↦ Wᵀ w
        whitened, transpose = jax.vjp(whiten, vector)
        return transpose(whitened)[0]

    def coefficients(self, vector: Float[Array, " n"]) -> Float[Array, " M"]:
        """â = C⁻¹ Uᵀ R̃⁻¹ y, the posterior mean of the low-rank coefficients.

        Under y = U a + e with a ~ 𝒩(0, I) and e ~ 𝒩(0, R̃), a | y ~ 𝒩(â, C⁻¹).

        Args:
            vector: The vector y.

        Returns:
            The M coefficients â.
        """
        projected = self.features.T @ self._precision_mv(vector)
        return jsl.cho_solve((self.capacitance, True), projected)

    def solve(self, vector: Float[Array, " n"]) -> Float[Array, " n"]:
        """x = Σ̃⁻¹ b = R̃⁻¹ (b − U â), by the Woodbury identity in O(N (M + k)).

        Args:
            vector: Right-hand side b.

        Returns:
            The solution x.
        """
        return self._precision_mv(vector - self.features @ self.coefficients(vector))

    def logdet(self) -> Float[Array, ""]:
        """log det Σ̃ = ∑_i log d_i + log det C, exact.

        Returns:
            The scalar log det Σ̃.
        """
        return jnp.sum(jnp.log(self.variances)) + cholesky_logdet(self.capacitance)


def vif_factors(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    neighbors: Int[Array, "n k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> VIFFactors:
    """Factor Σ̃ = U Uᵀ + R̃ ≈ K_XX + diag(τ²): inducing inputs plus neighbours.

        R̃⁻¹ = (I − A)ᵀ D⁻¹ (I − A),   C = I + Uᵀ R̃⁻¹ U

    The rows of A and D are the regressions of `vecchia_factors` in the remainder
    K_XX − U Uᵀ + diag(τ²). O(N (M² + k² M + k³)) time and O(N (M + k)) memory.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        Z: Inducing inputs. None (M = 0) gives the Vecchia approximation.
        neighbors: Conditioning sets from `vif_neighbors`. An (N, 0) array gives FITC.
        nugget: Noise variance τ², a scalar or one per point.
        jitter: Relative jitter β: β k(z_m, z_m) is added to the diagonal of K_ZZ, and
            β max_j k(x_j, x_j) to that of the remainder. ``None`` means 100 machine
            epsilons.
        chunk_size: Rows solved at a time. It changes the memory, not the result.

    Returns:
        The `VIFFactors`, whose ``solve`` and ``logdet`` give a log-density.

    Examples:
        With every earlier point as a neighbour, it is exact for any Z:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [1.0], [3.0], [3.5]])
        >>> Z = jnp.array([[0.7]])
        >>> c = gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=3, nugget=0.1)
        >>> factors = gaussx_linalg.vif_factors(kernel, X, Z, c, nugget=0.1)
        >>> S = kernel(X, X) + 0.1 * jnp.eye(4)
        >>> bool(jnp.allclose(factors.solve(S[0]), jnp.eye(4)[0], atol=1e-4))
        True
        >>> bool(jnp.allclose(factors.logdet(), jnp.linalg.slogdet(S)[1], atol=1e-4))
        True
    """
    remainder = inducing_remainder(kernel, Z, jitter)
    stacked = remainder.stack(X)
    features = stacked[:, X.shape[1] :]
    # rows of A and D, in the remainder
    weights, variances = vecchia_factors(
        remainder,
        stacked,
        neighbors,
        nugget=floored_nugget(kernel, X, nugget, jitter),
        jitter=0.0,
        chunk_size=chunk_size,
    )
    if Z.shape[0] == 0:
        empty = jnp.zeros((0, 0), dtype=variances.dtype)
        return VIFFactors(features, weights, variances, neighbors, empty)

    def whiten(column: Float[Array, " n"]) -> Float[Array, " n"]:
        return vecchia_whiten(weights, variances, neighbors, column)

    # Vᵀ, one row D^(−1/2) (I − A) u per column u of U
    whitened = jax.lax.map(jax.checkpoint(whiten), features.T, batch_size=_COLUMNS)
    # C = I + Vᵀ V = L_C L_Cᵀ
    capacitance = jnp.eye(Z.shape[0], dtype=variances.dtype) + whitened @ whitened.T
    return VIFFactors(
        features, weights, variances, neighbors, jnp.linalg.cholesky(capacitance)
    )


def vif_precision(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    neighbors: Int[ArrayLike, "n k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> LowRankUpdate:
    """Precision Σ̃⁻¹ = Q − G Gᵀ as a `LowRankUpdate` of the sparse Q = R̃⁻¹.

        G = Q U L_C⁻ᵀ,   C = I + Uᵀ Q U = L_C L_Cᵀ

    Σ̃⁻¹ itself is dense. For a log-density take `vif_factors`, which needs neither Q
    nor concrete neighbours.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        Z: Inducing inputs.
        neighbors: Conditioning sets from `vif_neighbors`, concrete because they fix
            the sparsity pattern of Q.
        nugget: Noise variance τ², a scalar or one per point.
        jitter: Relative jitter, as in `vif_factors`.
        chunk_size: Rows solved at a time.

    Returns:
        Σ̃⁻¹, tagged positive semidefinite.

    Examples:
        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [1.0], [3.0]])
        >>> Z = jnp.array([[0.7]])
        >>> c = gaussx_linalg.vif_neighbors(kernel, X, Z, num_neighbors=2, nugget=0.1)
        >>> P = gaussx_linalg.vif_precision(kernel, X, Z, c, nugget=0.1)
        >>> S = kernel(X, X) + 0.1 * jnp.eye(3)
        >>> bool(jnp.allclose(P.mv(S[0]), jnp.eye(3)[0], atol=1e-4))
        True
    """
    base, features = _sparse_parts(
        kernel, X, Z, neighbors, nugget=nugget, jitter=jitter, chunk_size=chunk_size
    )
    # Q U
    pushed = jax.vmap(base.mv, in_axes=1, out_axes=1)(features)
    # C = I + Uᵀ Q U = L_C L_Cᵀ
    capacitance = jnp.eye(Z.shape[0], dtype=pushed.dtype) + features.T @ pushed
    factor = jnp.linalg.cholesky(capacitance)
    # Gᵀ = L_C⁻¹ Uᵀ Q
    update = jsl.solve_triangular(factor, pushed.T, lower=True).T
    # Q − G Gᵀ
    return LowRankUpdate(
        base,
        update,
        -jnp.ones(Z.shape[0], dtype=update.dtype),
        tags=lx.positive_semidefinite_tag,
    )


def vif_covariance(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    neighbors: Int[ArrayLike, "n k"],
    *,
    nugget: Float[ArrayLike, " n"] | float = 0.0,
    jitter: float | None = None,
    chunk_size: int = 1024,
) -> LowRankUpdate:
    """Covariance Σ̃ = R̃ + U Uᵀ as a `LowRankUpdate` of the lazy inverse of Q = R̃⁻¹.

    A solve goes through Q and the M × M capacitance. A product with Σ̃ solves with
    Q, so it is the expensive direction here.

    Args:
        kernel: Gram function ``(X₁, X₂) -> K(X₁, X₂)``.
        X: Inputs, one row per point, in the order of the approximation.
        Z: Inducing inputs.
        neighbors: Conditioning sets from `vif_neighbors`, concrete.
        nugget: Noise variance τ², a scalar or one per point.
        jitter: Relative jitter, as in `vif_factors`.
        chunk_size: Rows solved at a time.

    Returns:
        Σ̃, tagged positive semidefinite.

    Examples:
        No neighbours: the low rank with the right diagonal (FITC).

        >>> import einx
        >>> import jax.numpy as jnp
        >>> import gaussx_linalg
        >>> def kernel(left, right):
        ...     return jnp.exp(-jnp.abs(einx.subtract("a 1, b 1 -> a b", left, right)))
        >>> X = jnp.array([[0.0], [1.0], [3.0]])
        >>> none = jnp.zeros((3, 0), dtype=int)
        >>> S = gaussx_linalg.vif_covariance(kernel, X, X[:1], none, nugget=0.1)
        >>> [round(float(v), 2) for v in jnp.diag(S.as_matrix())]
        [1.1, 1.1, 1.1]
    """
    base, features = _sparse_parts(
        kernel, X, Z, neighbors, nugget=nugget, jitter=jitter, chunk_size=chunk_size
    )
    return LowRankUpdate(inv(base), features, tags=lx.positive_semidefinite_tag)


def _sparse_parts(
    kernel: Callable[[Array, Array], Array],
    X: Float[Array, "n d"],
    Z: Float[Array, "M d"],
    neighbors: Int[ArrayLike, "n k"],
    *,
    nugget: Float[ArrayLike, " n"] | float,
    jitter: float | None,
    chunk_size: int,
) -> tuple[lx.AbstractLinearOperator, Float[Array, "n M"]]:
    """The sparse precision Q = R̃⁻¹ of the remainder, and U.

    Args:
        kernel: Gram function of k.
        X: Inputs.
        Z: Inducing inputs.
        neighbors: Concrete conditioning sets.
        nugget: Noise variance τ².
        jitter: Relative jitter.
        chunk_size: Rows solved at a time.

    Returns:
        Tuple ``(Q, U)``.
    """
    remainder = inducing_remainder(kernel, Z, jitter)
    stacked = remainder.stack(X)
    base = vecchia_precision(
        remainder,
        stacked,
        neighbors,
        nugget=floored_nugget(kernel, X, nugget, jitter),
        jitter=0.0,
        chunk_size=chunk_size,
    )
    return base, stacked[:, X.shape[1] :]
