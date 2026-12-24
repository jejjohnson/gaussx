"""``gaussx_infer.information_diagnostics`` (#686) and ``cramer_rao_bound`` (#887).

In the prior-whitened coordinates the singular values σᵢ of
K̂ = L_ε⁻¹ K L_a = U Σ Vᵀ give the oracle for every output:

    Ŝ = L_a V (I + Σᵀ Σ)⁻¹ Vᵀ L_aᵀ,   A = L_a V Σᵀ Σ (I + Σᵀ Σ)⁻¹ Vᵀ L_a⁻¹,
    d_s = ∑ᵢ σᵢ² / (1 + σᵢ²),   H = ½ ∑ᵢ ln(1 + σᵢ²).
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_infer._einx import einsum
from gaussx_linalg._testing import random_kronecker_pd, random_pd_operator


def _float():
    return jnp.result_type(float)


def _oracle(jacobian, noise_matrix, prior_matrix):
    n_state = jacobian.shape[1]
    noise_root = jnp.linalg.cholesky(noise_matrix)
    prior_root = jnp.linalg.cholesky(prior_matrix)
    whitened = jax.scipy.linalg.solve_triangular(noise_root, jacobian, lower=True)
    whitened = einsum(whitened, prior_root, "m k, k n -> m n")
    _, singular, right_h = jnp.linalg.svd(whitened, full_matrices=True)
    squared = jnp.zeros(n_state, jacobian.dtype)
    squared = squared.at[: singular.shape[0]].set(singular**2)
    # L_a V
    basis = einsum(prior_root, right_h, "i k, j k -> i j")
    posterior = einsum(basis / (1.0 + squared), basis, "i k, j k -> i j")
    # Vᵀ L_a⁻¹, from L_aᵀ⁻¹ V
    inverse_basis = jax.scipy.linalg.solve_triangular(
        prior_root, jnp.eye(n_state, dtype=jacobian.dtype), lower=True
    )
    inverse_basis = einsum(right_h, inverse_basis, "k i, i j -> k j")
    kernel = einsum(basis * squared / (1.0 + squared), inverse_basis, "i k, k j -> i j")
    return {
        "averaging_kernel": kernel,
        "dofs": jnp.sum(squared / (1.0 + squared)),
        "information_content": 0.5 * jnp.sum(jnp.log1p(squared)),
        "posterior_cov": posterior,
        "retrieval_noise_cov": einsum(kernel, posterior, "i k, k j -> i j"),
    }


def _tolerance(posterior_cov):
    """Bound on the forward error of a backward-stable QR: c ε κ(Ŝ).

    QR is normwise backward stable, so a computed diagnostic is off by about
    ε κ(Ŝ); c = 100 covers the dimension-dependent constants of these small
    problems.
    """
    eigenvalues = jnp.linalg.eigvalsh(posterior_cov)
    condition = jnp.max(eigenvalues) / jnp.min(eigenvalues)
    return 100 * jnp.finfo(posterior_cov.dtype).eps * condition


def _problem(n_obs, n_state):
    jacobian = jr.normal(jr.key(0), (n_obs, n_state), _float())
    noise = lx.DiagonalLinearOperator(0.2 + jr.uniform(jr.key(1), (n_obs,), _float()))
    return jacobian, noise, random_pd_operator(jr.key(2), n_state)


@pytest.mark.parametrize(
    ("n_obs", "n_state"),
    [pytest.param(6, 3, id="m_gt_n"), pytest.param(2, 4, id="m_lt_n")],
)
def test_matches_the_singular_value_oracle(n_obs, n_state):
    jacobian, noise, prior = _problem(n_obs, n_state)
    actual = gaussx_infer.information_diagnostics(jacobian, noise, prior)
    expected = _oracle(jacobian, noise.as_matrix(), prior.as_matrix())
    tolerance = _tolerance(actual.posterior_cov)
    for name, value in expected.items():
        assert jnp.allclose(
            getattr(actual, name),
            value,
            rtol=tolerance,
            atol=tolerance * jnp.max(jnp.abs(value)),
        ), name


def test_information_is_the_entropy_difference():
    jacobian, noise, prior = _problem(6, 3)
    actual = gaussx_infer.information_diagnostics(jacobian, noise, prior)
    posterior = lx.MatrixLinearOperator(
        actual.posterior_cov, lx.positive_semidefinite_tag
    )
    difference = gaussx_infer.gaussian_entropy(prior) - gaussx_infer.gaussian_entropy(
        posterior
    )
    assert jnp.allclose(
        actual.information_content, difference, rtol=_tolerance(actual.posterior_cov)
    )


def test_identity_of_the_averaging_kernel():
    """A = I − Ŝ S_a⁻¹."""
    jacobian, noise, prior = _problem(6, 3)
    actual = gaussx_infer.information_diagnostics(jacobian, noise, prior)
    prior_inverse = jnp.linalg.inv(prior.as_matrix())
    expected = jnp.eye(3) - einsum(
        actual.posterior_cov, prior_inverse, "i k, k j -> i j"
    )
    tolerance = _tolerance(actual.posterior_cov)
    assert jnp.allclose(
        actual.averaging_kernel,
        expected,
        rtol=tolerance,
        atol=tolerance * jnp.max(jnp.abs(expected)),
    )


def test_a_strongly_observed_retrieval_keeps_its_prior():
    """K = [1e4, 1e4] in float32: K̃ᵀ K̃ would round the unit prior away.

    With unit noise and prior, σ² = 2e8, so d_s ≈ 1, H = ½ ln(1 + 2e8) and Ŝ
    has diagonal ≈ ½.
    """
    identity = lx.DiagonalLinearOperator(jnp.ones(1, jnp.float32))
    prior = lx.DiagonalLinearOperator(jnp.ones(2, jnp.float32))
    actual = gaussx_infer.information_diagnostics(
        jnp.array([[1e4, 1e4]], jnp.float32), identity, prior
    )
    assert actual.posterior_cov.dtype == jnp.float32
    assert jnp.allclose(jnp.diag(actual.posterior_cov), 0.5, rtol=1e-3)
    assert jnp.allclose(actual.dofs, 1.0, rtol=1e-3)
    assert jnp.allclose(actual.information_content, 9.557, rtol=1e-3)
    # the kernel attributes the signal to both states equally
    assert jnp.allclose(actual.averaging_kernel, 0.5, rtol=1e-3)


def test_sparse_covariances_are_whitened_through_their_dense_form():
    dtype = _float()
    matrix = jnp.array([[2.0, 0.5, 0.0], [0.5, 2.0, 0.5], [0.0, 0.5, 2.0]], dtype)
    rows, columns = jnp.nonzero(matrix)
    sparse = gaussx_linalg.SparseOperator.from_coo(
        rows, columns, matrix[rows, columns], (3, 3), tags=lx.positive_semidefinite_tag
    )
    dense = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    jacobian = jr.normal(jr.key(0), (4, 3), dtype)
    noise = lx.DiagonalLinearOperator(jnp.ones(4, dtype))
    with pytest.warns(gaussx_linalg.DenseFallbackWarning, match="SparseOperator"):
        actual = gaussx_infer.information_diagnostics(jacobian, noise, sparse)
    reference = gaussx_infer.information_diagnostics(jacobian, noise, dense)
    assert jnp.array_equal(actual.posterior_cov, reference.posterior_cov)
    assert jnp.array_equal(actual.dofs, reference.dofs)


def test_structured_covariances_are_not_materialised():
    """A diagonal S_ε and a Kronecker S_a match the dense result, undensified."""
    jacobian = jr.normal(jr.key(0), (8, 6), _float())
    noise = lx.DiagonalLinearOperator(jnp.full(8, 0.5, _float()))
    prior = random_kronecker_pd(jr.key(3), (2, 3))
    dense_prior = lx.MatrixLinearOperator(
        prior.as_matrix(), lx.positive_semidefinite_tag
    )
    reference = gaussx_infer.information_diagnostics(jacobian, noise, dense_prior)
    with (
        mock.patch.object(
            gaussx_linalg.Kronecker,
            "as_matrix",
            side_effect=AssertionError("densified"),
        ),
        mock.patch.object(
            lx.DiagonalLinearOperator,
            "as_matrix",
            side_effect=AssertionError("densified"),
        ),
    ):
        actual = gaussx_infer.information_diagnostics(jacobian, noise, prior)
    tolerance = _tolerance(reference.posterior_cov)
    assert jnp.allclose(
        actual.posterior_cov,
        reference.posterior_cov,
        rtol=tolerance,
        atol=tolerance * jnp.max(jnp.abs(reference.posterior_cov)),
    )
    assert jnp.allclose(
        actual.information_content, reference.information_content, rtol=tolerance
    )


def test_gradient_in_the_jacobian():
    """∂d_s/∂K against the same quantity written with dense inverses."""
    jacobian, noise, prior = _problem(6, 3)
    noise_inverse = jnp.linalg.inv(noise.as_matrix())
    prior_inverse = jnp.linalg.inv(prior.as_matrix())

    def dense_dofs(matrix):
        data = einsum(matrix, noise_inverse @ matrix, "m i, m j -> i j")
        return jnp.trace(jnp.linalg.solve(data + prior_inverse, data))

    actual = jax.grad(
        lambda matrix: gaussx_infer.information_diagnostics(matrix, noise, prior).dofs
    )(jacobian)
    expected = jax.grad(dense_dofs)(jacobian)
    # the gradient loses one more factor of κ(Ŝ) than the diagnostics do
    posterior = gaussx_infer.information_diagnostics(
        jacobian, noise, prior
    ).posterior_cov
    tolerance = 10 * _tolerance(posterior)
    assert jnp.allclose(
        actual, expected, rtol=tolerance, atol=tolerance * jnp.max(jnp.abs(expected))
    )


# --- cramer_rao_bound ---


def _bound(jacobian, noise, **options):
    return gaussx_infer.cramer_rao_bound(jacobian, noise, **options)


def test_bound_matches_the_dense_inverse():
    jacobian, noise, _ = _problem(6, 3)
    actual = _bound(jacobian, noise)
    fisher = einsum(jacobian / noise.diagonal[:, None], jacobian, "m i, m j -> i j")
    expected = jnp.sqrt(jnp.diag(jnp.linalg.inv(fisher)))
    tolerance = 100 * jnp.finfo(fisher.dtype).eps * jnp.linalg.cond(fisher)
    assert jnp.allclose(actual.fisher_information, fisher, rtol=tolerance)
    assert jnp.allclose(actual.std, expected, rtol=tolerance)
    assert bool(actual.observed.all())


def test_bound_rescales_with_its_own_parameter_only():
    """x₀ in units 10⁶ times smaller: std₀ grows by 10⁶, the others stay."""
    jacobian, noise, _ = _problem(6, 3)
    units = jnp.array([1e6, 1.0, 1.0], jacobian.dtype)
    reference = _bound(jacobian, noise)
    actual = _bound(jacobian / units, noise)
    assert bool(actual.observed.all())
    assert jnp.allclose(
        actual.std,
        reference.std * units,
        rtol=1000 * jnp.finfo(jacobian.dtype).eps,
    )


@pytest.mark.parametrize("scale", [1.0, 1e6])
def test_an_unseen_parameter_has_an_infinite_bound(scale):
    """The case of the issue: F₀₀ ≫ F₁₁ must not hide the second parameter."""
    jacobian, noise, _ = _problem(6, 3)
    jacobian = jacobian * jnp.array([scale, 1.0, 0.0], jacobian.dtype)
    actual = _bound(jacobian, noise)
    reference = _bound(jacobian[:, :2], noise)
    assert actual.observed.tolist() == [True, True, False]
    assert jnp.allclose(
        actual.std[:2], reference.std, rtol=1000 * jnp.finfo(jacobian.dtype).eps
    )
    assert bool(jnp.isposinf(actual.std[2]))


def test_only_a_sum_of_two_parameters_is_seen():
    """y = x₀ + x₁ bounds neither x₀ nor x₁, in float32 too."""
    column = jnp.array([1.0, 0.7, -0.3, 0.45], _float())
    other = jnp.array([0.2, -1.0, 0.5, 0.1], _float())
    jacobian = jnp.stack([column, column, other], axis=1)
    noise = lx.DiagonalLinearOperator(jnp.ones(4, _float()))
    actual = _bound(jacobian, noise)
    assert actual.observed.tolist() == [False, False, True]
    assert jnp.isposinf(actual.std[:2]).all()


def test_a_wide_prior_tends_to_the_bound():
    jacobian, noise, _ = _problem(6, 3)
    bound = _bound(jacobian, noise)
    wide = lx.DiagonalLinearOperator(jnp.full(3, 1e6, jacobian.dtype))
    posterior = gaussx_infer.information_diagnostics(jacobian, noise, wide)
    # the prior precision 1e-6 is that share of F's smallest eigenvalue
    smallest = jnp.linalg.eigvalsh(bound.fisher_information)[0]
    tolerance = 1e-6 / smallest + _tolerance(posterior.posterior_cov)
    assert jnp.allclose(
        jnp.sqrt(jnp.diag(posterior.posterior_cov)), bound.std, rtol=tolerance
    )


def test_bound_traces():
    jacobian, noise, _ = _problem(6, 3)
    stack = jnp.stack([jacobian, 2.0 * jacobian])
    batched = jax.jit(jax.vmap(lambda matrix: _bound(matrix, noise).std))(stack)
    reference = _bound(jacobian, noise).std
    tolerance = 1000 * jnp.finfo(jacobian.dtype).eps
    assert jnp.allclose(batched[0], reference, rtol=tolerance)
    assert jnp.allclose(batched[1], reference / 2.0, rtol=tolerance)
