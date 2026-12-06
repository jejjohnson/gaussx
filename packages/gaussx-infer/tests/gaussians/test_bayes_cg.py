"""BayesCG: CG's iterates, the conditioning it is built on, transforms, calibration."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_infer
import gaussx_linalg
from gaussx_linalg._testing import random_pd_matrix


N = 8
EXACT = {"rtol": 0.0, "atol": 0.0}


def _system(key, n=N):
    k_a, k_b = jr.split(key)
    matrix = random_pd_matrix(k_a, n)
    return matrix, jr.normal(k_b, (n,))


def _op(matrix):
    return lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)


def _cg_iterate(matrix, b, steps):
    # textbook CG from x₀ = 0
    x, r = jnp.zeros_like(b), b
    p = r
    for _ in range(steps):
        Ap = matrix @ p
        alpha = (r @ r) / (p @ Ap)
        x = x + alpha * p
        r_new = r - alpha * Ap
        p = r_new + (r_new @ r_new) / (r @ r) * p
        r = r_new
    return x


@pytest.mark.parametrize("steps", [1, 3, 5, N])
def test_the_inverse_prior_gives_the_cg_iterates(steps: int) -> None:
    matrix, b = _system(jr.key(0))
    solver = gaussx_infer.BayesCGSolver(max_steps=steps, prior="given", **EXACT)
    posterior, info = gaussx_infer.bayes_cg(
        _op(matrix), b, solver=solver, prior_cov=_op(jnp.linalg.inv(matrix))
    )
    np.testing.assert_allclose(
        posterior.mean, _cg_iterate(matrix, b, steps), atol=1e-10
    )
    assert int(info.iterations) == steps


def test_the_inverse_prior_collapses_at_n_steps() -> None:
    matrix, b = _system(jr.key(1))
    solver = gaussx_infer.BayesCGSolver(max_steps=N, prior="given", **EXACT)
    posterior, _ = gaussx_infer.bayes_cg(
        _op(matrix), b, solver=solver, prior_cov=_op(jnp.linalg.inv(matrix))
    )
    np.testing.assert_allclose(posterior.cov.as_matrix(), 0.0, atol=1e-10)
    np.testing.assert_allclose(posterior.mean, jnp.linalg.solve(matrix, b), atol=1e-10)


@pytest.mark.parametrize("steps", [1, 3, 5])
def test_the_krylov_mean_equals_cg_solver(steps: int) -> None:
    matrix, b = _system(jr.key(2))
    posterior, _ = gaussx_infer.bayes_cg(
        _op(matrix), b, solver=gaussx_infer.BayesCGSolver(max_steps=steps, **EXACT)
    )
    cg = gaussx_linalg.CGSolver(max_steps=steps, throw=False, **EXACT)
    np.testing.assert_allclose(posterior.mean, cg.solve(_op(matrix), b), atol=1e-10)


def test_the_given_prior_is_condition_linear_on_the_krylov_space() -> None:
    # BayesCG observes Sᵀ A x = Sᵀ b with S spanning the Krylov space
    # K_m(A Σ₀ A, b); conditioning on any basis of it gives the same posterior
    matrix, b = _system(jr.key(3))
    prior_matrix = random_pd_matrix(jr.key(4), N)
    steps = 3
    solver = gaussx_infer.BayesCGSolver(max_steps=steps, prior="given", **EXACT)
    posterior, _ = gaussx_infer.bayes_cg(
        _op(matrix), b, solver=solver, prior_cov=_op(prior_matrix)
    )
    gram = matrix @ prior_matrix @ matrix
    krylov = jnp.stack([jnp.linalg.matrix_power(gram, i) @ b for i in range(steps)])
    basis = jnp.linalg.qr(krylov.T)[0]
    prior = gaussx_infer.GaussianState(mean=jnp.zeros(N), cov=_op(prior_matrix))
    want = gaussx_infer.condition_linear(
        prior, lx.MatrixLinearOperator(basis.T @ matrix), basis.T @ b
    )
    np.testing.assert_allclose(posterior.mean, want.mean, atol=1e-8)
    np.testing.assert_allclose(
        posterior.cov.as_matrix(), want.cov.as_matrix(), atol=1e-8
    )


def test_the_covariance_is_a_psd_low_rank_update() -> None:
    matrix, b = _system(jr.key(5))
    solver = gaussx_infer.BayesCGSolver(max_steps=3, delay=2, **EXACT)
    posterior, info = gaussx_infer.bayes_cg(_op(matrix), b, solver=solver)
    assert isinstance(posterior.cov, gaussx_linalg.LowRankUpdate)
    assert posterior.cov.rank == 2
    assert lx.is_positive_semidefinite(posterior.cov)
    assert np.linalg.eigvalsh(posterior.cov.as_matrix()).min() > -1e-12
    assert not bool(info.converged)


def test_a_converged_solve_stops_early() -> None:
    matrix, b = _system(jr.key(6))
    solver = gaussx_infer.BayesCGSolver(max_steps=50, rtol=1e-10, atol=1e-10)
    posterior, info = gaussx_infer.bayes_cg(_op(matrix), b, solver=solver)
    assert bool(info.converged)
    assert int(info.iterations) <= N + 2
    np.testing.assert_allclose(posterior.mean, jnp.linalg.solve(matrix, b), atol=1e-8)
    assert float(info.residual_norm) < 1e-8


def test_the_lineax_form_returns_the_mean_and_the_covariance() -> None:
    matrix, b = _system(jr.key(7))
    solver = gaussx_infer.BayesCGSolver(max_steps=3, delay=2, **EXACT)
    posterior, _ = gaussx_infer.bayes_cg(_op(matrix), b, solver=solver)
    solution = lx.linear_solve(_op(matrix), b, solver.as_lineax())
    np.testing.assert_allclose(solution.value, posterior.mean, atol=1e-12)
    np.testing.assert_allclose(
        solution.stats["covariance"].as_matrix(),
        posterior.cov.as_matrix(),
        atol=1e-12,
    )
    assert int(solution.stats["num_steps"]) == 3


def test_jit_and_grad_through_the_lineax_form() -> None:
    matrix, b = _system(jr.key(8))
    solver = gaussx_infer.BayesCGSolver(max_steps=N, **EXACT).as_lineax()

    def total(b):
        return jnp.sum(lx.linear_solve(_op(matrix), b, solver).value)

    np.testing.assert_allclose(jax.jit(total)(b), total(b), rtol=1e-12)
    # converged at m = N, so the implicit gradient is A⁻ᵀ 1
    want = jnp.linalg.solve(matrix.T, jnp.ones(N))
    np.testing.assert_allclose(jax.jit(jax.grad(total))(b), want, atol=1e-8)


def test_no_dense_n_by_n_array_for_a_structured_operator() -> None:
    n = 300
    A = lx.DiagonalLinearOperator(jnp.linspace(1.0, 10.0, n))
    solver = gaussx_infer.BayesCGSolver(max_steps=4, delay=2)

    def run(b):
        posterior, _ = gaussx_infer.bayes_cg(A, b, solver=solver)
        return posterior.mean, posterior.cov.mv(b)

    jaxpr = jax.make_jaxpr(run)(jnp.ones(n))
    sizes = [
        int(np.prod(var.aval.shape))
        for eqn in jaxpr.jaxpr.eqns
        for var in eqn.outvars
        if hasattr(var.aval, "shape")
    ]
    # the largest arrays are the stored columns, (N, max_steps + delay + 1)
    assert max(sizes) <= n * 7


def test_float32_stays_float32() -> None:
    matrix, b = (jnp.asarray(a, jnp.float32) for a in _system(jr.key(9)))
    posterior, _ = gaussx_infer.bayes_cg(
        _op(matrix), b, solver=gaussx_infer.BayesCGSolver(max_steps=3)
    )
    assert posterior.mean.dtype == jnp.float32
    assert posterior.cov.as_matrix().dtype == jnp.float32
    # the mean is the third CG iterate, to float32 round-off
    np.testing.assert_allclose(
        posterior.mean, _cg_iterate(matrix, b, 3), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"prior": "other"}, "prior must be one of"),
        ({"max_steps": 0}, "max_steps must be at least 1"),
        ({"delay": 0}, "delay must be at least 1"),
    ],
)
def test_options_are_checked(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        gaussx_infer.BayesCGSolver(**kwargs)


def test_the_prior_covariance_must_match_the_prior() -> None:
    matrix, b = _system(jr.key(10))
    with pytest.raises(ValueError, match="needs Σ₀"):
        gaussx_infer.bayes_cg(
            _op(matrix), b, solver=gaussx_infer.BayesCGSolver(prior="given")
        )
    with pytest.raises(ValueError, match="drop prior_cov"):
        gaussx_infer.bayes_cg(
            _op(matrix),
            b,
            solver=gaussx_infer.BayesCGSolver(),
            prior_cov=_op(matrix),
        )


# --- calibration -----------------------------------------------------------

_SIZE, _STEPS, _DELAY, _SYSTEMS = 20, 5, 5, 1000


def _random_system(key):
    # A = Q diag(λ) Qᵀ with λ log-uniform on [1, 100]; x ~ 𝒩(0, I)
    k_q, k_e, k_x = jr.split(key, 3)
    q = jnp.linalg.qr(jr.normal(k_q, (_SIZE, _SIZE)))[0]
    eigenvalues = jnp.exp(jr.uniform(k_e, (_SIZE,), maxval=jnp.log(100.0)))
    matrix = (q * eigenvalues) @ q.T
    return 0.5 * (matrix + matrix.T), jr.normal(k_x, (_SIZE,))


def _statistic(cov, error):
    # eᵀ Σ_m⁺ e, which is χ²_rank under strict calibration
    return error @ jnp.linalg.pinv(cov, rtol=1e-10, hermitian=True) @ error


def _krylov_statistic(key):
    matrix, x = _random_system(key)
    solver = gaussx_infer.BayesCGSolver(max_steps=_STEPS, delay=_DELAY, **EXACT)
    posterior, _ = gaussx_infer.bayes_cg(_op(matrix), matrix @ x, solver=solver)
    return _statistic(posterior.cov.as_matrix(), x - posterior.mean)


def _given_statistic(key):
    # the truth is drawn from the prior Σ₀ = I
    matrix, x = _random_system(key)
    solver = gaussx_infer.BayesCGSolver(max_steps=_STEPS, prior="given", **EXACT)
    posterior, _ = gaussx_infer.bayes_cg(
        _op(matrix),
        matrix @ x,
        solver=solver,
        prior_cov=lx.DiagonalLinearOperator(jnp.ones(_SIZE)),
    )
    return _statistic(posterior.cov.as_matrix(), x - posterior.mean)


@pytest.mark.slow
@pytest.mark.x64_only(reason="the pseudo-inverse of a rank-deficient Σ_m")
@pytest.mark.parametrize(
    ("statistic", "rank", "measured_ratio"),
    [
        # Krylov prior: rank d = 5, mean statistic 8.29 ± 0.18 over the 1,000
        # systems, 1.66 × the rank: overconfident, as Reid et al. (2022) find
        (_krylov_statistic, _DELAY, 1.66),
        # given prior Σ₀ = I, truth from the prior: rank N − m = 15, mean
        # 7.46 ± 0.12, 0.50 × the rank: conservative, since the search
        # directions depend on b (Cockayne et al. 2019)
        (_given_statistic, _SIZE - _STEPS, 0.50),
    ],
)
def test_calibration_gap_is_as_measured(statistic, rank, measured_ratio) -> None:
    keys = jr.split(jr.key(0), _SYSTEMS)
    values = np.asarray(jax.jit(jax.vmap(statistic))(keys))
    mean = values.mean()
    stderr = values.std(ddof=1) / np.sqrt(_SYSTEMS)
    # strict calibration would give mean = rank ± √(2 rank / 1,000); the
    # measured gap is many standard errors from it, and the test pins the
    # gap to within 4 standard errors of the measured mean
    assert abs(mean - measured_ratio * rank) < 4 * stderr + 0.01 * rank
    strict_stderr = np.sqrt(2 * rank / _SYSTEMS)
    assert abs(mean - rank) > 4 * strict_stderr


def test_the_strategy_solve_supports_reverse_mode() -> None:
    matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    solver = gaussx_infer.BayesCGSolver(max_steps=50)
    gradient = jax.grad(lambda b: jnp.sum(solver.solve(A, b)))(jnp.ones(3))
    # ∂/∂b 1ᵀ A⁻¹ b = A⁻ᵀ 1
    expected = jnp.linalg.solve(matrix.T, jnp.ones(3))
    np.testing.assert_allclose(gradient, expected, rtol=1e-8)


def test_the_given_posterior_stays_psd_past_n_steps() -> None:
    # zero tolerances and max_steps > N: round-off must not add more columns
    matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    A = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    identity = lx.MatrixLinearOperator(jnp.eye(3), lx.positive_semidefinite_tag)
    solver = gaussx_infer.BayesCGSolver(max_steps=6, prior="given", rtol=0.0, atol=0.0)
    posterior, info = gaussx_infer.bayes_cg(
        A, jnp.array([1.0, 2.0, 3.0]), solver=solver, prior_cov=identity
    )
    assert int(info.iterations) <= 3
    eigenvalues = jnp.linalg.eigvalsh(posterior.cov.as_matrix())
    assert float(eigenvalues.min()) > -1e-10


def test_convergence_is_judged_on_the_true_residual() -> None:
    # ill-conditioned: the recurrence residual undershoots the true one
    A = lx.DiagonalLinearOperator(jnp.array([1.0, 1e12, 3.0]))
    A = lx.TaggedLinearOperator(A, lx.positive_semidefinite_tag)
    b = jnp.array([1.0, 2.0, 3.0])
    solver = gaussx_infer.BayesCGSolver(max_steps=10, rtol=1e-10, atol=1e-10)
    posterior, info = gaussx_infer.bayes_cg(A, b, solver=solver)
    true_residual = b - A.mv(posterior.mean)
    within = bool(jnp.all(jnp.abs(true_residual) <= 1e-10 + 1e-10 * jnp.abs(b)))
    # the true residual misses the tolerance, so the solve is not converged
    assert not within
    assert not bool(info.converged)
