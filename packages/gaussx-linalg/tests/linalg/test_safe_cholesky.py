"""Tests for safe_cholesky."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import BlockTriDiag, safe_cholesky, safe_cholesky_with_info
from gaussx_linalg._einx import einsum
from gaussx_linalg._testing import psd_operator, random_spd_block_tridiag


class TestSafeCholesky:
    def test_well_conditioned(self, getkey):
        """Succeeds with no jitter on well-conditioned matrix."""
        N = 10
        A = jax.random.normal(getkey(), (N, N))
        K = A @ A.T + jnp.eye(N)
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        L = safe_cholesky(op)
        assert not jnp.any(jnp.isnan(L))
        assert jnp.allclose(L @ L.T, K, atol=1e-5)

    def test_ill_conditioned(self, getkey):
        """Succeeds on ill-conditioned matrix via jitter."""
        N = 10
        A = jax.random.normal(getkey(), (N, N))
        K = A @ A.T  # no diagonal boost — may be near-singular
        K = K + 1e-12 * jnp.eye(N)  # barely PD
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        L = safe_cholesky(op, initial_jitter=1e-6)
        assert not jnp.any(jnp.isnan(L))
        assert jnp.all(jnp.diag(L) > 0)
        # The factor reconstructs K up to the (tiny) jitter the retries added.
        assert jnp.allclose(L @ L.T, K, atol=1e-4)

    def test_lower_triangular(self, getkey):
        """Result is lower triangular."""
        N = 8
        A = jax.random.normal(getkey(), (N, N))
        K = A @ A.T + jnp.eye(N)
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        L = safe_cholesky(op)
        assert jnp.allclose(L, jnp.tril(L))

    def test_jit_compatible(self, getkey):
        """Works under jax.jit."""
        N = 6
        A = jax.random.normal(getkey(), (N, N))
        K = A @ A.T + jnp.eye(N)
        op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
        L = jax.jit(safe_cholesky)(op)
        assert not jnp.any(jnp.isnan(L))
        assert jnp.allclose(L @ L.T, K, atol=1e-5)

    def test_reverse_mode_differentiable(self):
        """`grad` works through the retry loop (gh-229).

        The adaptive-jitter loop used ``lax.while_loop``, which has no
        reverse-mode rule and made every objective reaching
        ``safe_cholesky`` fail under ``grad``. On the no-retry path the
        gradient must match differentiating a plain Cholesky. Key pinned:
        the test checks a correctness property, any PD matrix would do.
        """

        def loss(K):
            op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
            return jnp.sum(safe_cholesky(op))

        def loss_plain(K):
            return jnp.sum(jnp.linalg.cholesky(K))

        N = 6
        A = jax.random.normal(jax.random.key(0), (N, N))
        K = A @ A.T + jnp.eye(N)

        grad = jax.grad(loss)(K)
        assert jnp.all(jnp.isfinite(grad))
        # jnp.linalg.cholesky symmetrizes its cotangent; the structured
        # route reports the raw one. Both are valid conventions for a
        # symmetric input, so compare after symmetrizing.
        sym_grad = 0.5 * (grad + grad.T)
        assert jnp.allclose(sym_grad, jax.grad(loss_plain)(K), atol=1e-8)

    def test_traced_max_retries_fails_loudly(self):
        """A traced ``max_retries`` must raise, not lose reverse-mode AD.

        Passed through ``jit`` as an argument it would otherwise turn the
        statically-bounded ``fori_loop`` into a dynamic-bound one, which
        reverse-mode AD forbids — with an error only at ``grad`` time.
        """
        K = jnp.eye(3)

        def f(K, max_retries):
            op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
            return jnp.sum(safe_cholesky(op, max_retries=max_retries))

        with pytest.raises(jax.errors.ConcretizationTypeError):
            jax.jit(f)(K, 3)

    def test_reverse_mode_differentiable_under_jit(self):
        """`jit(grad(...))` composes — the training-loop configuration."""

        def loss(K):
            op = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
            return jnp.sum(safe_cholesky(op))

        N = 6
        A = jax.random.normal(jax.random.key(1), (N, N))
        K = A @ A.T + jnp.eye(N)
        grad = jax.jit(jax.grad(loss))(K)
        assert jnp.allclose(grad, jax.grad(loss)(K), rtol=1e-5, atol=1e-6)


def test_happy_path_does_not_materialise_structured_operator(monkeypatch):
    """The dense operator is built only on the retry branch (gh-365)."""
    op = random_spd_block_tridiag(jr.key(0), 3, 2)
    executed = []
    original = BlockTriDiag.as_matrix

    def _counting(self):
        jax.debug.callback(lambda: executed.append(1))
        return original(self)

    monkeypatch.setattr(BlockTriDiag, "as_matrix", _counting)
    L = jax.jit(safe_cholesky)(op)
    jax.block_until_ready(L)
    monkeypatch.undo()
    assert executed == []
    assert jnp.allclose(einsum(L, L, "i k, j k -> i j"), op.as_matrix(), atol=1e-5)


def _smooth(n=200):
    """A squared-exponential covariance, singular to working precision."""
    x = jnp.linspace(0.0, 1.0, n)
    difference = einx.subtract("i, j -> i j", x, x)
    return jnp.exp(-(difference**2) / 0.02)


@pytest.mark.parametrize("scale", [1e-8, 1e-4, 1e4, 1e8])
def test_jitter_follows_the_scale(scale):
    """The factor of c A is √c times that of A, whatever the units."""
    K = _smooth()
    base, info = safe_cholesky_with_info(psd_operator(K))
    scaled, scaled_info = safe_cholesky_with_info(psd_operator(scale * K))
    assert bool(info.converged) and bool(scaled_info.converged)
    assert info.jitter > 0
    # Rounding may ask for one more retry at another scale, a factor of 10.
    ratio = scaled_info.jitter / (scale * info.jitter)
    assert 0.09 < ratio < 11
    K_back = einsum(scaled, scaled, "i k, j k -> i j") / scale
    assert jnp.allclose(
        K_back, K, atol=2 * max(info.jitter, scaled_info.jitter / scale)
    )
    assert base.dtype == K.dtype


def test_explicit_jitter_is_absolute():
    singular = psd_operator(1e3 * (jnp.ones((3, 3)) - 1e-3 * jnp.eye(3)))
    _, info = safe_cholesky_with_info(
        singular, initial_jitter=5.0, max_jitter=5.0, max_retries=1
    )
    assert jnp.allclose(info.jitter, 5.0)
    assert bool(info.converged)


def test_no_jitter_when_none_is_needed_and_zero_matrix():
    _, info = safe_cholesky_with_info(psd_operator(jnp.eye(3)))
    assert info.jitter == 0 and bool(info.converged)
    L, info = safe_cholesky_with_info(psd_operator(jnp.zeros((3, 3))))
    assert bool(info.converged) == bool(jnp.all(jnp.isfinite(L)))
    assert not jnp.isnan(info.jitter)


def test_gradient_is_finite_and_right_when_jitter_was_added():
    """The failed attempts must not leak NaN, and β counts as a constant."""
    # Fails without jitter, and works with one of the first few.
    K = jnp.ones((3, 3)) - 3e-6 * jnp.eye(3)
    weights = jnp.arange(9.0).reshape(3, 3)

    def loss(K):
        return jnp.sum(weights * safe_cholesky(psd_operator(K)))

    _, info = safe_cholesky_with_info(psd_operator(K))
    assert info.jitter > 0

    def reference(K):
        return jnp.sum(weights * jnp.linalg.cholesky(K + info.jitter * jnp.eye(3)))

    got, expected = jax.grad(loss)(K), jax.grad(reference)(K)
    assert jnp.allclose(got + got.T, expected + expected.T, rtol=1e-2)
    # and with several failed attempts before the good one
    retried = jax.grad(
        lambda K: jnp.sum(safe_cholesky(psd_operator(K), initial_jitter=1e-6))
    )(K)
    assert jnp.all(jnp.isfinite(retried))


def test_batched_gradient_is_finite_with_one_failing_matrix():
    """Under vmap a ``cond`` runs both branches, and NaN must not leak."""
    bad = jnp.ones((3, 3)) - 3e-6 * jnp.eye(3)
    good = 2 * jnp.eye(3) + 0.1

    def loss(K):
        return jnp.sum(safe_cholesky(psd_operator(K)))

    batched = jax.grad(lambda Ks: jnp.sum(jax.vmap(loss)(Ks)))(jnp.stack([bad, good]))
    assert jnp.all(jnp.isfinite(batched))
    assert jnp.allclose(batched[0], jax.grad(loss)(bad), rtol=1e-3)
    assert jnp.allclose(batched[1], jax.grad(loss)(good), rtol=1e-3)


def test_explicit_first_jitter_beats_the_relative_bound():
    K = 1e-3 * jnp.array([[1.0, 2.0], [2.0, 1.0]])
    _, info = safe_cholesky_with_info(psd_operator(K), initial_jitter=2e-3)
    assert bool(info.converged)
    assert jnp.allclose(info.jitter, 2e-3)


def test_infinite_factor_has_not_converged():
    _, info = safe_cholesky_with_info(psd_operator(jnp.diag(jnp.array([jnp.inf, 1.0]))))
    assert not bool(info.converged)
