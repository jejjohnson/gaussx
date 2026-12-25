"""Tests for rp_cholesky and its greedy wrapper guarded_pivoted_cholesky."""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.linalg
import pytest

from gaussx_sketch import rp_cholesky
from gaussx_sketch._einx import einsum
from gaussx_sketch._randomized._rpcholesky import pivoted_cholesky
from gaussx_sketch._testing import random_pd_matrix, tree_allclose


def _low_rank(seed, n, r, jitter=0.0):
    w = jr.normal(jr.key(seed), (n, r))
    return einsum(w, w, "i r, j r -> i j") + jitter * jnp.eye(n)


def _gram(F):
    return einsum(F, F, "i k, j k -> i j")


# gh-236: rank-3 draws at keys 0 and 27 (27 produced inf surplus columns);
# gh-237: a rank-3 kernel factored at rank 8, with and without a tiny jitter;
# plus a full-rank PD matrix factored below and at full rank.
_CASES = {
    "gh236-seed0": (_low_rank(0, 10, 3), 6),
    "gh236-seed27": (_low_rank(27, 10, 3), 6),
    "gh237-nojitter": (_low_rank(1, 12, 3), 8),
    "gh237-jitter": (_low_rank(1, 12, 3, 1e-12), 8),
    "pd-partial": (random_pd_matrix(jr.key(2), 15), 7),
    "pd-full": (random_pd_matrix(jr.key(3), 9), 9),
}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_pivots_are_distinct_and_valid(seed):
    n, rank = 30, 15
    mat = random_pd_matrix(jr.key(10), n)
    F, pivots = rp_cholesky(jnp.diag(mat), lambda k: mat[:, k], rank, key=jr.key(seed))
    assert F.shape == (n, rank)
    assert pivots.shape == (rank,)
    assert bool(jnp.all((pivots >= 0) & (pivots < n)))
    assert len(set(pivots.tolist())) == rank


@pytest.mark.parametrize("pivoting", ["random", "greedy"])
def test_pivots_give_the_column_nystrom_approximation(pivoting):
    # F Fᵀ = A[:, S] A[S, S]⁻¹ A[S, :] on the returned pivots S.
    n, rank = 20, 6
    mat = random_pd_matrix(jr.key(4), n)
    F, S = rp_cholesky(
        jnp.diag(mat), lambda k: mat[:, k], rank, pivoting=pivoting, key=jr.key(5)
    )
    C = mat[:, S]
    nystrom = einsum(C, jnp.linalg.solve(mat[S][:, S], C.T), "i s, s j -> i j")
    assert tree_allclose(_gram(F), nystrom, rtol=1e-8, atol=1e-10)


def test_random_past_the_numerical_rank_is_exact_and_zero():
    # A rank-3 matrix at rank 8: three distinct pivots recover it exactly;
    # the rest are -1 with exactly zero columns (the guard, gh-237).
    mat = _low_rank(1, 12, 3)
    F, pivots = rp_cholesky(jnp.diag(mat), lambda k: mat[:, k], 8, key=jr.key(0))
    assert bool(jnp.all(jnp.isfinite(F)))
    assert len(set(pivots[:3].tolist())) == 3
    assert bool(jnp.all(pivots[:3] >= 0))
    assert bool(jnp.all(pivots[3:] == -1))
    assert bool(jnp.all(F[:, 3:] == 0.0))
    assert tree_allclose(_gram(F), mat, atol=1e-8)


def test_random_with_a_tiny_jitter_stays_finite():
    # gh-237 with a 1e-12 jitter: the surplus pivots are rounding-scale but
    # above the guard, so they must give finite (tiny) columns, not huge ones.
    mat = _low_rank(1, 12, 3, 1e-12)
    F, pivots = rp_cholesky(jnp.diag(mat), lambda k: mat[:, k], 8, key=jr.key(0))
    assert bool(jnp.all(jnp.isfinite(F)))
    valid = pivots[pivots >= 0]
    assert len(set(valid.tolist())) == valid.shape[0]
    assert tree_allclose(_gram(F), mat, atol=1e-8)


@pytest.mark.slow
def test_key_none_is_prng_key_zero_and_keys_matter():
    mat = random_pd_matrix(jr.key(6), 40)
    d, col = jnp.diag(mat), lambda k: mat[:, k]
    _, p_none = rp_cholesky(d, col, 10)
    _, p_zero = rp_cholesky(d, col, 10, key=jax.random.PRNGKey(0))
    _, p_other = rp_cholesky(d, col, 10, key=jr.key(7))
    assert jnp.array_equal(p_none, p_zero)
    assert not jnp.array_equal(p_none, p_other)


def test_float32_stays_float32():
    mat = random_pd_matrix(jr.key(8), 10).astype(jnp.float32)
    F, pivots = rp_cholesky(jnp.diag(mat), lambda k: mat[:, k], 5)
    assert F.dtype == jnp.float32
    assert pivots.dtype == jnp.int32
    # The float32 factor reproduces the Nystrom approximation on its own pivots.
    C = mat[:, pivots]
    nystrom = einsum(
        C, jnp.linalg.solve(mat[pivots][:, pivots], C.T), "i s, s j -> i j"
    )
    assert tree_allclose(_gram(F), nystrom, rtol=1e-4, atol=1e-5)


def test_jit_and_grad():
    mat = random_pd_matrix(jr.key(9), 8)

    @jax.jit
    def loss(m):
        F, _ = rp_cholesky(jnp.diag(m), lambda k: m[:, k], 4, key=jr.key(1))
        return jnp.sum(F * F)

    g = jax.grad(loss)(mat)
    # Directional derivative along mat itself, against a central difference.
    eps = 1e-6
    fd = (loss(mat * (1 + eps)) - loss(mat * (1 - eps))) / (2 * eps)
    assert jnp.allclose(jnp.vdot(g, mat), fd, rtol=1e-5)


def test_bad_arguments_raise():
    d, col = jnp.ones(3), lambda k: jnp.eye(3)[:, k]
    with pytest.raises(ValueError, match="pivoting"):
        rp_cholesky(d, col, 2, pivoting="uniform")  # ty: ignore[invalid-argument-type]
    with pytest.raises(NotImplementedError, match="block_size"):
        rp_cholesky(d, col, 2, block_size=2)


@pytest.mark.slow
def test_random_beats_greedy_on_clustered_data_in_expectation():
    # Three clusters, each a few lengthscales wide, plus 25 isolated
    # outliers. Greedy pivoting spends its 20 pivots on outliers (each
    # explains only itself); RPCholesky samples ∝ residual variance and
    # mostly lands in the clusters.
    k_clusters = jr.key(0)
    centers = jnp.array([0.0, 50.0, 100.0])
    clusters = einx.add(
        "c, c p -> (c p)", centers, 4.0 * jr.uniform(k_clusters, (3, 150))
    )
    outliers = 200.0 + 30.0 * jnp.arange(25.0)
    X = jnp.concatenate([clusters, outliers])
    K = jnp.exp(-0.5 * einx.subtract("i, j -> i j", X, X) ** 2)
    diagonal, rank = jnp.diag(K), 20

    def trace_error(F):
        return jnp.trace(K) - jnp.sum(F * F)

    greedy = trace_error(
        rp_cholesky(diagonal, lambda k: K[:, k], rank, pivoting="greedy")[0]
    )

    @jax.jit
    @jax.vmap
    def random_error(key):
        return trace_error(rp_cholesky(diagonal, lambda k: K[:, k], rank, key=key)[0])

    errors = random_error(jr.split(jr.key(1), 64))
    # Bound the sample mean by its own sampling distribution: mean + 7 SEM.
    sem = jnp.std(errors) / jnp.sqrt(errors.shape[0])
    assert float(jnp.mean(errors) + 7.0 * sem) < float(greedy)


# --- the derivative rule (gh-1007) ----------------------------------------


# Uneven, so that no two pivots tie and rounding cannot swap them.
_INPUTS = 3.0 * jnp.linspace(0.0, 1.0, 12) ** 1.3


def _kernel(reach):
    gaps = einx.subtract("i, j -> i j", _INPUTS, _INPUTS)
    return jnp.exp(-jnp.abs(gaps) / reach)


def _rank_two(reach):
    # exactly rank two, so pivots past the second are rejected
    features = jnp.stack([jnp.cos(_INPUTS / reach), jnp.sin(_INPUTS / reach)], axis=1)
    return _gram(features)


def _factor_of(matrix, rank, pivoting="greedy", approximate_diagonal=False):
    diagonal = jnp.diag(matrix)
    if approximate_diagonal:
        # a rough diagonal only selects the pivots
        diagonal = jax.lax.stop_gradient(diagonal * jnp.linspace(1.0, 1.2, 12))
    return pivoted_cholesky(
        diagonal,
        lambda s: matrix[:, s],
        rank,
        pivoting,
        jr.key(3),
        approximate_diagonal=approximate_diagonal,
    )


def _closed_form(matrix, pivots):
    """L = A_:,S chol(A_SS)⁻ᵀ, differentiated by JAX's own rules."""
    root = jnp.linalg.cholesky(matrix[pivots][:, pivots])
    return jax.scipy.linalg.solve_triangular(root, matrix[pivots], lower=True).T


@pytest.mark.parametrize(
    ("matrix_of", "rank", "options"),
    [
        (_kernel, 5, {}),
        (_kernel, 12, {}),
        (_kernel, 5, {"pivoting": "random"}),
        (_kernel, 5, {"approximate_diagonal": True}),
        (_rank_two, 6, {}),
    ],
    ids=["greedy", "full-rank", "random", "approximate-diagonal", "past-the-rank"],
)
def test_derivative_matches_the_closed_form(matrix_of, rank, options):
    reach = jnp.asarray(0.9)
    factor, pivots = _factor_of(matrix_of(reach), rank, **options)
    kept = pivots[pivots >= 0]
    assert kept.size == (2 if matrix_of is _rank_two else rank)

    def ours(reach):
        return _factor_of(matrix_of(reach), rank, **options)[0]

    def reference(reach):
        return _closed_form(matrix_of(reach), kept)

    weights = jr.normal(jr.key(5), factor.shape)
    # forward mode, entry by entry, and exactly zero columns past the rank
    tangent = jax.jvp(ours, (reach,), (jnp.ones_like(reach),))[1]
    expected = jax.jvp(reference, (reach,), (jnp.ones_like(reach),))[1]
    # 1e-3 covers the float32 lane; the kernels here have κ < 1e3
    tol = 1e-3 if factor.dtype == jnp.float32 else 1e-9
    assert tree_allclose(tangent[:, : kept.size], expected, rtol=tol, atol=tol)
    assert jnp.all(tangent[:, kept.size :] == 0.0)
    # reverse mode, under jit
    gradient = jax.jit(jax.grad(lambda t: jnp.sum(weights * ours(t))))(reach)
    expected = jnp.sum(weights[:, : kept.size] * expected)
    assert gradient.dtype == factor.dtype
    assert tree_allclose(gradient, expected, rtol=10 * tol, atol=10 * tol)


@pytest.mark.x64_only(reason="compares second derivatives to 1e-7")
def test_second_derivative_matches_the_closed_form():
    reach = jnp.asarray(0.9)
    _, pivots = _factor_of(_kernel(reach), 5)

    def ours(reach):
        return jnp.sum(jnp.sin(_factor_of(_kernel(reach), 5)[0]))

    def reference(reach):
        return jnp.sum(jnp.sin(_closed_form(_kernel(reach), pivots)))

    expected = jax.hessian(reference)(reach)
    assert tree_allclose(jax.hessian(ours)(reach), expected, rtol=1e-7)


def test_derivative_under_vmap_matches_a_loop():
    def score(reach):
        return jnp.sum(_factor_of(_kernel(reach), 5)[0] ** 3)

    reaches = jnp.array([0.5, 0.9, 1.4])
    batched = jax.vmap(jax.grad(score))(reaches)
    looped = jnp.stack([jax.grad(score)(reach) for reach in reaches])
    assert tree_allclose(batched, looped, rtol=1e-4, atol=1e-4)


def test_gradient_keeps_no_factor_per_pivot():
    """Reverse mode through the loop stacked the N × k factor k times."""
    n, rank = 40, 10
    root = random_pd_matrix(jr.key(0), n)

    def score(scale):
        matrix = scale * root
        factor, _ = rp_cholesky(jnp.diag(matrix), lambda s: matrix[:, s], rank)
        return jnp.sum(factor)

    # Without jit, where nothing removes an array that is not used.
    text = str(jax.make_jaxpr(jax.grad(score))(1.0))
    assert f"[{n},{rank}]" in text
    assert f"[{rank},{n},{rank}]" not in text


def test_derivative_in_the_diagonal_alone_is_zero():
    # The columns hold the pivots' values too, so the rule reads only them. With
    # nothing to differentiate in the columns it returns zero instead of raising.
    matrix = _kernel(0.9)

    def total(scale):
        diagonal = scale * jnp.ones(12)
        return jnp.sum(rp_cholesky(diagonal, lambda s: matrix[:, s], 4)[0])

    assert jax.grad(total)(1.0) == 0.0


@pytest.mark.x64_only(reason="mixes float32 and float64")
@pytest.mark.filterwarnings("ignore:scatter inputs have incompatible types")
def test_derivative_with_a_wider_column_keeps_the_diagonal_dtype():
    def total(reach, dtype):
        diagonal = jnp.ones(12, dtype)
        matrix = _kernel(reach)
        factor, _ = rp_cholesky(diagonal, lambda s: matrix[:, s], 4, pivoting="greedy")
        assert factor.dtype == dtype
        return jnp.sum(jnp.sin(factor))

    # float32 rounding of a sum of 48 terms of order one
    narrow = jax.grad(total)(0.9, jnp.float32)
    assert tree_allclose(narrow, jax.grad(total)(0.9, jnp.float64), rtol=1e-4)
