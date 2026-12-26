"""Tests for the Vecchia orderings, conditioning sets, factors and precision."""

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gaussx_linalg
from gaussx_linalg._testing import assert_sample_moments


def distances(left, right):
    return jnp.sqrt(
        einx.sum("a b [d]", einx.subtract("a d, b d -> a b d", left, right) ** 2)
        + 1e-30
    )


def matern32(length_scale):
    def kernel(left, right):
        r = jnp.sqrt(3.0) * distances(left, right) / length_scale
        return (1.0 + r) * jnp.exp(-r)

    return kernel


def nonstationary(left, right):
    """A Matérn field whose standard deviation grows along the first axis."""
    K = matern32(0.4)(left, right)
    return einx.multiply("a, b, a b -> a b", 0.2 + left[:, 0], 0.2 + right[:, 0], K)


def scattered(n, seed=0, d=2):
    return jr.uniform(jr.key(seed), (n, d))


def tolerance(tight, loose=2e-3):
    # float32: rounding times the condition number, 1e-7 · 1e4, about 1e-3 here
    return tight if jax.config.jax_enable_x64 else loose


# --- order ---------------------------------------------------------------------


def test_maximin_ordering_matches_greedy_search():
    X = np.asarray(scattered(60))
    order = np.asarray(gaussx_linalg.maximin_ordering(jnp.asarray(X)))
    assert sorted(order.tolist()) == list(range(60))
    gaps = np.asarray(distances(X, X))
    assert order[0] == jnp.argmin(distances(X, X.mean(0)[None]))
    for k in range(1, 60):
        to_earlier = gaps[:, order[:k]].min(1)
        assert to_earlier[order[k]] == pytest.approx(to_earlier.max(), rel=1e-5)


def test_maximin_ordering_is_a_permutation_with_repeated_points():
    X = jnp.zeros((5, 2)).at[3].set(1.0)
    assert sorted(gaussx_linalg.maximin_ordering(X).tolist()) == [0, 1, 2, 3, 4]


# --- conditioning sets ---------------------------------------------------------


def test_correlation_distance_properties():
    X = scattered(40)
    S = nonstationary(X, X)
    d = gaussx_linalg.correlation_distance(S, jnp.diag(S), jnp.diag(S))
    assert jnp.allclose(d, d.T, atol=tolerance(1e-7))
    assert jnp.allclose(jnp.diag(d), 0.0, atol=tolerance(1e-7))
    assert bool(jnp.all((d >= 0) & (d <= 1)))


def test_correlation_distance_of_a_zero_variance_is_one():
    d = gaussx_linalg.correlation_distance(jnp.zeros((1, 2)), jnp.zeros(1), jnp.ones(2))
    assert d.tolist() == [[1.0, 1.0]]


def naive_neighbors(S, k):
    """k closest earlier points of each row, one row at a time."""
    n = S.shape[0]
    out = np.full((n, k), -1)
    for i in range(n):
        correlation = np.abs(S[i, :i]) / np.sqrt(S[i, i] * np.diag(S)[:i])
        closest = np.argsort(-correlation, kind="stable")[:k]
        out[i, : closest.size] = closest
    return out


@pytest.mark.parametrize("chunk_size", [7, 64, 200])
def test_neighbors_match_the_naive_search(chunk_size):
    X = scattered(200)
    nugget = 0.3 * jr.uniform(jr.key(1), (200,))
    found = gaussx_linalg.vecchia_neighbors(
        nonstationary, X, num_neighbors=8, nugget=nugget, chunk_size=chunk_size
    )
    S = np.asarray(nonstationary(X, X) + jnp.diag(nugget))
    np.testing.assert_array_equal(np.asarray(found), naive_neighbors(S, 8))


def test_neighbors_are_earlier_and_padded():
    found = np.asarray(
        gaussx_linalg.vecchia_neighbors(matern32(0.3), scattered(30), num_neighbors=6)
    )
    rows = np.arange(30)[:, None]
    assert np.all((found == -1) | (found < rows))
    np.testing.assert_array_equal((found >= 0).sum(1), np.minimum(np.arange(30), 6))


def test_neighbors_of_a_stationary_kernel_are_the_nearest_points():
    X = scattered(100)
    found = gaussx_linalg.vecchia_neighbors(matern32(0.3), X, num_neighbors=5)
    np.testing.assert_array_equal(
        np.asarray(found), naive_neighbors(np.exp(-np.asarray(distances(X, X))), 5)
    )


def test_neighbors_of_new_inputs_search_all_points():
    X, new = scattered(50), scattered(9, seed=1)
    found = gaussx_linalg.vecchia_neighbors(
        matern32(0.3), X, num_neighbors=4, new_inputs=new
    )
    expected = np.argsort(np.asarray(distances(new, X)))[:, :4]
    np.testing.assert_array_equal(np.asarray(found), expected)


def test_neighbors_under_jit_and_vmap():
    X = scattered(40)

    def search(length_scale):
        return gaussx_linalg.vecchia_neighbors(
            matern32(length_scale), X, num_neighbors=3
        )

    batch = jax.jit(jax.vmap(search))(jnp.array([0.2, 0.5]))
    np.testing.assert_array_equal(batch[0], search(0.2))


@pytest.mark.parametrize("num_neighbors", [-1, 5])
def test_neighbors_reject_a_count_out_of_range(num_neighbors):
    with pytest.raises(ValueError, match="num_neighbors"):
        gaussx_linalg.vecchia_neighbors(
            matern32(0.3), scattered(5), num_neighbors=num_neighbors
        )


@pytest.mark.slow
def test_neighbors_of_many_points():
    # the full 20,000² table would take 3.2 GB in float64
    found = gaussx_linalg.vecchia_neighbors(
        matern32(0.2), scattered(20_000, d=3), num_neighbors=30
    )
    assert found.shape == (20_000, 30)


# --- factors and precision -----------------------------------------------------


def test_precision_is_exact_with_all_earlier_points():
    X, nugget = scattered(25), 0.1 + 0.1 * jnp.arange(25) / 25
    rows, columns = jnp.indices((25, 24))
    c = jnp.where(columns < rows, columns, -1)
    Q = gaussx_linalg.vecchia_precision(nonstationary, X, c, nugget=nugget)
    S = nonstationary(X, X) + jnp.diag(nugget)
    assert jnp.allclose(
        Q.as_matrix(), jnp.linalg.inv(S), rtol=tolerance(1e-6), atol=tolerance(1e-6)
    )


def test_factors_match_a_regression_per_point():
    X = scattered(12)
    c = gaussx_linalg.vecchia_neighbors(nonstationary, X, num_neighbors=4, nugget=0.05)
    weights, variances = gaussx_linalg.vecchia_factors(
        nonstationary, X, c, nugget=0.05, chunk_size=5
    )
    S = np.asarray(nonstationary(X, X)) + 0.05 * np.eye(12)
    for i, row in enumerate(np.asarray(c)):
        used = row[row >= 0]
        a = np.linalg.solve(S[np.ix_(used, used)], S[used, i])
        np.testing.assert_allclose(weights[i, : used.size], a, atol=tolerance(1e-8))
        np.testing.assert_array_equal(weights[i, used.size :], 0.0)
        np.testing.assert_allclose(
            variances[i], S[i, i] - S[i, used] @ a, rtol=tolerance(1e-8)
        )


def test_factors_of_a_low_rank_residual_stay_finite():
    X, kernel = scattered(120), matern32(0.3)
    X = X[gaussx_linalg.maximin_ordering(X)]
    root = jnp.linalg.cholesky(kernel(X[:15], X[:15]) + 1e-6 * jnp.eye(15))

    def residual(left, right):
        # k(x, x') − k(x, Z) K_ZZ⁻¹ k(Z, x'), about zero at the 15 points Z
        half = [jnp.linalg.solve(root, kernel(X[:15], side)) for side in (left, right)]
        return kernel(left, right) - half[0].T @ half[1]

    nugget = tolerance(0.0, 1e-5)

    @jax.jit
    def left_over(X):
        c = gaussx_linalg.vecchia_neighbors(residual, X, num_neighbors=8, nugget=nugget)
        return gaussx_linalg.vecchia_factors(residual, X, c, nugget=nugget)[1]

    variances = left_over(X)
    assert bool(jnp.all(variances > 0))


def test_factors_with_a_point_of_zero_variance():
    X = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.2]])

    def kernel(left, right):
        K = matern32(1.0)(left, right)
        return einx.multiply("a, b, a b -> a b", left[:, 0], right[:, 0], K)

    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=2)
    _, variances = gaussx_linalg.vecchia_factors(kernel, X, c)
    assert bool(jnp.all(variances > 0))


def test_empty_slots_may_be_anywhere():
    X = scattered(6)
    tail = jnp.array([[-1, -1, -1]] * 4 + [[2, 0, -1], [1, 4, -1]])
    mixed = jnp.array([[-1, -1, -1]] * 4 + [[-1, 2, 0], [1, -1, 4]])
    first, second = (
        gaussx_linalg.vecchia_precision(matern32(0.5), X, c, nugget=0.1).as_matrix()
        for c in (tail, mixed)
    )
    assert jnp.allclose(first, second, atol=tolerance(1e-10))


def test_no_neighbors_gives_independent_points():
    X = scattered(7)
    c = gaussx_linalg.vecchia_neighbors(nonstationary, X, num_neighbors=0)
    assert c.shape == (7, 0)
    weights, variances = gaussx_linalg.vecchia_factors(nonstationary, X, c, nugget=0.5)
    expected = jnp.diag(nonstationary(X, X)) + 0.5
    assert weights.shape == (7, 0)
    assert jnp.allclose(variances, expected, rtol=tolerance(1e-10))
    Q = gaussx_linalg.vecchia_precision(nonstationary, X, c, nugget=0.5)
    assert jnp.allclose(Q.as_matrix(), jnp.diag(1 / expected), atol=tolerance(1e-10))
    z = jnp.ones(7)
    x = gaussx_linalg.vecchia_unwhiten(weights, variances, c, z)
    assert jnp.allclose(gaussx_linalg.vecchia_whiten(weights, variances, c, x), z)


def test_precision_works_with_the_sparse_verbs():
    X = scattered(40)
    kernel = matern32(0.4)
    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=6, nugget=0.1)
    weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c, nugget=0.1)
    Q = gaussx_linalg.vecchia_precision(kernel, X, c, nugget=0.1)
    dense = Q.as_matrix()
    x = jr.normal(jr.key(2), (40,))
    rtol = tolerance(1e-6)
    assert jnp.allclose(Q.mv(x), dense @ x, rtol=rtol, atol=rtol)
    factor = gaussx_linalg.sparse_cholesky(Q)
    log_det = -jnp.sum(jnp.log(variances))
    assert jnp.allclose(factor.logdet(), log_det, rtol=rtol)
    assert jnp.allclose(gaussx_linalg.logdet(Q), log_det, rtol=rtol)
    assert jnp.allclose(factor.diag_inv(), jnp.diag(jnp.linalg.inv(dense)), rtol=rtol)
    z = gaussx_linalg.vecchia_whiten(weights, variances, c, x)
    assert jnp.allclose(z @ z, x @ dense @ x, rtol=rtol)
    back = gaussx_linalg.vecchia_unwhiten(weights, variances, c, z)
    assert jnp.allclose(back, x, atol=rtol)


@pytest.mark.slow
def test_precision_quality_on_a_matern_field():
    X = scattered(500)
    X = X[gaussx_linalg.maximin_ordering(X)]
    kernel = matern32(0.3)
    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=20)
    Q = gaussx_linalg.vecchia_precision(kernel, X, c)
    S = kernel(X, X)
    error = jnp.linalg.norm(jnp.linalg.inv(Q.as_matrix()) - S) / jnp.linalg.norm(S)
    # measured 0.0073 with 20 neighbours, and 0.25 with 5
    assert error < 1e-2


def test_prediction_matches_conditioning_on_all_points():
    X, new = scattered(20), scattered(5, seed=3)
    kernel, y = matern32(0.4), jr.normal(jr.key(4), (20,))
    c = gaussx_linalg.vecchia_neighbors(
        kernel, X, num_neighbors=20, nugget=0.1, new_inputs=new
    )
    weights, variances = gaussx_linalg.vecchia_factors(
        kernel, X, c, nugget=0.1, new_inputs=new
    )
    S, cross = kernel(X, X) + 0.1 * jnp.eye(20), kernel(new, X)
    gain = jnp.linalg.solve(S, cross.T).T
    rtol = tolerance(1e-6)
    assert jnp.allclose(jax.vmap(jnp.dot)(weights, y[c]), gain @ y, atol=rtol)
    assert jnp.allclose(variances, 1.0 - jnp.diag(gain @ cross.T), atol=rtol)


def test_unwhiten_with_given_values_is_the_conditional():
    X, kernel = scattered(15), matern32(0.4)
    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=14)
    weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c)
    y = jr.normal(jr.key(5), (10,))
    x = gaussx_linalg.vecchia_unwhiten(weights, variances, c, jnp.zeros(5), given=y)
    S = kernel(X, X)
    mean = S[10:, :10] @ jnp.linalg.solve(S[:10, :10], y)
    assert jnp.allclose(x, jnp.concatenate([y, mean]), atol=tolerance(1e-6, 1e-2))
    with pytest.raises(ValueError, match="together"):
        gaussx_linalg.vecchia_unwhiten(weights, variances, c, jnp.zeros(5))


def test_precision_rejects_traced_neighbors():
    X = scattered(5)
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda c: gaussx_linalg.vecchia_precision(matern32(0.3), X, c).values)(
            jnp.full((5, 1), -1)
        )


@pytest.mark.x64_only(reason="central differences")
def test_log_density_gradient_through_jit_and_vmap():
    X = scattered(24)
    y = jnp.sin(5 * X[:, 0])
    c = gaussx_linalg.vecchia_neighbors(matern32(0.4), X, num_neighbors=5)

    def score(settings):
        kernel, nugget = matern32(settings[0]), settings[1]
        weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c, nugget=nugget)
        z = gaussx_linalg.vecchia_whiten(weights, variances, c, y)
        Q = gaussx_linalg.vecchia_precision(kernel, X, c, nugget=nugget)
        return -0.5 * (z @ z + jnp.sum(jnp.log(variances))) + y @ Q.mv(y)

    at = jnp.array([0.3, 0.1])
    steps = 1e-5 * jnp.array([[0.0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    # one compiled batch for the slopes and the differences
    values, slopes = jax.jit(jax.vmap(jax.value_and_grad(score)))(at + steps)
    differences = (values[1::2] - values[2::2]) / 2e-5
    assert jnp.allclose(slopes[0], differences, rtol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32])
def test_dtype_is_preserved(dtype):
    X = scattered(10).astype(dtype)
    kernel = matern32(0.3)
    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=3, nugget=0.1)
    weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c, nugget=0.1)
    Q = gaussx_linalg.vecchia_precision(kernel, X, c, nugget=0.1)
    assert weights.dtype == variances.dtype == Q.values.dtype == dtype


@pytest.mark.slow
def test_draws_have_the_right_moments(getkey):
    X, kernel = scattered(8), matern32(0.4)
    c = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=3, nugget=0.1)
    weights, variances = gaussx_linalg.vecchia_factors(kernel, X, c, nugget=0.1)
    Q = gaussx_linalg.vecchia_precision(kernel, X, c, nugget=0.1)
    z = jr.normal(getkey(), (20_000, 8))
    draws = jax.vmap(
        lambda one: gaussx_linalg.vecchia_unwhiten(weights, variances, c, one)
    )(z)
    # bounded by the estimators' own sampling error, 7 σ
    assert_sample_moments(draws, jnp.zeros(8), jnp.linalg.inv(Q.as_matrix()))
