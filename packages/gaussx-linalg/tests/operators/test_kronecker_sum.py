"""Tests for KroneckerSum operator."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._einx import rearrange
from gaussx_linalg._testing import random_pd_matrix


@pytest.fixture()
def kron_sum():
    """A (+) B with small PSD factors."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    A_mat = random_pd_matrix(k1, 3, jitter=1.0)
    B_mat = random_pd_matrix(k2, 4, jitter=1.0)
    A = lx.MatrixLinearOperator(A_mat, lx.positive_semidefinite_tag)
    B = lx.MatrixLinearOperator(B_mat, lx.positive_semidefinite_tag)
    return gaussx_linalg.KroneckerSum(A, B)


class TestKroneckerSum:
    @pytest.mark.slow
    def test_mv(self, kron_sum):
        n = kron_sum.in_size()
        x = jnp.ones(n)
        result = kron_sum.mv(x)
        expected = kron_sum.as_matrix() @ x
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_mv_random(self, kron_sum):
        key = jax.random.PRNGKey(99)
        x = jax.random.normal(key, (kron_sum.in_size(),))
        result = kron_sum.mv(x)
        expected = kron_sum.as_matrix() @ x
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_as_matrix_shape(self, kron_sum):
        mat = kron_sum.as_matrix()
        assert mat.shape == (12, 12)

    def test_as_matrix_symmetric(self, kron_sum):
        mat = kron_sum.as_matrix()
        assert jnp.allclose(mat, mat.T, atol=1e-7)

    def test_transpose(self, kron_sum):
        mat = kron_sum.as_matrix()
        mat_t = kron_sum.T.as_matrix()
        assert jnp.allclose(mat.T, mat_t, atol=1e-7)

    def test_solve(self, kron_sum):
        key = jax.random.PRNGKey(1)
        b = jax.random.normal(key, (kron_sum.in_size(),))
        x = gaussx_linalg.solve(kron_sum, b)
        residual = kron_sum.mv(x) - b
        assert jnp.allclose(residual, 0.0, atol=1e-4)

    def test_logdet(self, kron_sum):
        ld = gaussx_linalg.logdet(kron_sum)
        mat = kron_sum.as_matrix()
        expected = jnp.linalg.slogdet(mat)[1]
        assert jnp.allclose(ld, expected, atol=1e-3)

    def test_eigendecompose(self, kron_sum):
        evals, Q = kron_sum.eigendecompose()
        # Q @ diag(evals) @ Q^T should reconstruct the matrix
        reconstructed = Q @ jnp.diag(evals) @ Q.T
        expected = kron_sum.as_matrix()
        assert jnp.allclose(reconstructed, expected, atol=1e-4)

    @pytest.mark.slow
    def test_sample_shape_and_covariance(self):
        A_diag = jnp.array([1.0, 2.0])
        B_diag = jnp.array([0.5, 1.5, 2.5])
        A = lx.DiagonalLinearOperator(A_diag)
        B = lx.DiagonalLinearOperator(B_diag)

        num_samples = 4096
        samples = gaussx_linalg.kronecker_sum_sample(
            A,
            B,
            key=jax.random.PRNGKey(123),
            num_samples=num_samples,
        )

        assert samples.shape == (num_samples, 2, 3)
        samples_flat = rearrange(samples, "s a b -> s (a b)")
        empirical_cov = samples_flat.T @ samples_flat / num_samples
        expected_cov = gaussx_linalg.KroneckerSum(A, B).as_matrix()
        assert jnp.allclose(empirical_cov, expected_cov, atol=0.15)

    def test_sample_nonpositive_count_raises(self):
        A = lx.DiagonalLinearOperator(jnp.array([1.0]))
        B = lx.DiagonalLinearOperator(jnp.array([1.0]))
        with pytest.raises(ValueError, match="num_samples"):
            gaussx_linalg.kronecker_sum_sample(
                A,
                B,
                key=jax.random.PRNGKey(0),
                num_samples=0,
            )

    def test_sqrt_rejects_materially_negative_spectrum(self):
        # A ⊕ B has eigenvalues a_i + b_j; pick factors so one combination
        # is clearly negative beyond float32 roundoff.
        A = lx.DiagonalLinearOperator(jnp.array([1.0, -3.0]))
        B = lx.DiagonalLinearOperator(jnp.array([0.5, 1.0]))
        # tag as symmetric since DiagonalLinearOperator already is
        # ``eqx.error_if`` raises EquinoxRuntimeError eagerly (gh-292).
        with pytest.raises(Exception, match="positive semidefinite"):
            gaussx_linalg.KroneckerSumSqrt(A, B)

    def test_sqrt_rejects_materially_negative_spectrum_under_jit(self):
        A = lx.DiagonalLinearOperator(jnp.array([1.0, -3.0]))
        B = lx.DiagonalLinearOperator(jnp.array([0.5, 1.0]))
        v = jnp.ones(4)
        with pytest.raises(Exception, match="positive semidefinite"):
            jax.jit(lambda A, B: gaussx_linalg.KroneckerSumSqrt(A, B).mv(v))(A, B)

    def test_sqrt_rejects_non_square_factor(self):
        # A non-square factor cannot have a well-defined Kronecker sum
        # (lineax forbids symmetric_tag on non-square, so the operator is
        # untagged; the square check is what we are validating)
        non_square = lx.MatrixLinearOperator(jnp.eye(2, 3))
        B = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="square"):
            gaussx_linalg.KroneckerSumSqrt(non_square, B)

    def test_tags(self, kron_sum):
        assert gaussx_linalg.is_kronecker_sum(kron_sum)
        assert lx.is_symmetric(kron_sum)
        assert lx.is_positive_semidefinite(kron_sum)

    def test_in_out_size(self, kron_sum):
        # 3 * 4 = 12
        assert kron_sum.in_size() == 12
        assert kron_sum.out_size() == 12

    def test_non_square_raises(self):
        A = lx.MatrixLinearOperator(jnp.ones((2, 3)))
        B = lx.MatrixLinearOperator(jnp.eye(2))
        with pytest.raises(ValueError, match="square"):
            gaussx_linalg.KroneckerSum(A, B)


@pytest.mark.parametrize(
    "entry_point",
    [
        lambda K, v: gaussx_linalg.sqrt(K).mv(v),
        lambda K, v: gaussx_linalg.KroneckerSumSqrt(K.A, K.B).mv(v),
        lambda K, v: gaussx_linalg.kronecker_sum_sample(
            K.A, K.B, key=jax.random.key(0)
        ),
    ],
    ids=["sqrt", "KroneckerSumSqrt", "kronecker_sum_sample"],
)
def test_sqrt_entry_points_run_under_jit(kron_sum, entry_point):
    """gh-292: the PSD guard used ``bool()`` on a traced eigenvalue."""
    v = jnp.arange(1.0, kron_sum.in_size() + 1.0)
    eager = entry_point(kron_sum, v)
    jitted = eqx.filter_jit(entry_point)(kron_sum, v)
    assert jnp.allclose(jitted, eager, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_kronecker_sum_sample_grad_with_repeated_eigenvalue():
    # gh-295: the sample inherited KroneckerSumSqrt's NaN eigenvector
    # gradient for an isotropic factor.
    B = random_pd_matrix(jax.random.key(0), 2, jitter=1.0)
    psd = lx.positive_semidefinite_tag

    def loss(s):
        A = lx.MatrixLinearOperator(s * jnp.eye(3), psd)
        draws = gaussx_linalg.kronecker_sum_sample(
            A, lx.MatrixLinearOperator(B, psd), key=jax.random.key(1)
        )
        return draws.sum()

    grad = jax.grad(loss)(1.5)
    step = 1e-6
    finite_difference = (loss(1.5 + step) - loss(1.5 - step)) / (2 * step)
    assert jnp.isfinite(grad)
    assert jnp.allclose(grad, finite_difference, rtol=1e-6)


def test_solve_untagged_nonsymmetric_factors_is_correct():
    """Regression: untagged non-symmetric factors were solved with ``eigh``.

    ``eigh`` reads only one triangle and the solve used ``Qᵀ`` as ``Q⁻¹``,
    so the result was silently wrong (relative residual ~0.5 for Chebyshev
    second-derivative blocks). Untagged factors now take the generic path.
    """
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    A = lx.MatrixLinearOperator(jax.random.normal(k1, (4, 4)) + 6 * jnp.eye(4))
    B = lx.MatrixLinearOperator(jax.random.normal(k2, (3, 3)) + 6 * jnp.eye(3))
    op = gaussx_linalg.KroneckerSum(A, B)
    b = jax.random.normal(k3, (12,))
    x = gaussx_linalg.solve(op, b)
    assert jnp.allclose(op.mv(x), b, atol=1e-10)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_solve_tagged_symmetric_factors_keeps_structured_path(kron_sum):
    """PSD-tagged factors still use the per-factor ``eigh`` solve."""
    b = jnp.arange(kron_sum.in_size(), dtype=jnp.float64)
    x = gaussx_linalg.solve(kron_sum, b)
    assert jnp.allclose(kron_sum.as_matrix() @ x, b, atol=1e-10)


@pytest.mark.parametrize("transform", ["grad", "jit_grad", "jvp"])
def test_sqrt_psd_guard_survives_autodiff(transform):
    # The custom JVPs recompute the spectrum; they must re-apply the check
    # rather than silently clip a materially indefinite A ⊕ B.
    B = lx.DiagonalLinearOperator(jnp.array([0.5, 1.0]))
    v = jnp.ones(4)

    def f(s):
        A = lx.DiagonalLinearOperator(jnp.array([1.0, -3.0]) * s)
        return gaussx_linalg.KroneckerSumSqrt(A, B).mv(v).sum()

    with pytest.raises(Exception, match="positive semidefinite"):
        if transform == "grad":
            jax.grad(f)(1.0)
        elif transform == "jit_grad":
            jax.block_until_ready(jax.jit(jax.grad(f))(1.0))
        else:
            jax.block_until_ready(jax.jvp(f, (1.0,), (1.0,))[1])
