"""`AutoSolver` preconditions a kernel plus noise by itself (gh-1037, gh-1038).

The reference is a dense solve, and the efficacy bounds are the issues': at
most a third of the steps of plain CG. The file is in the float32 lane; the
step counts are float64 measurements.
"""

from __future__ import annotations

import dataclasses

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import (
    AutoSolver,
    BlockDiag,
    CGSolver,
    JacobiPreconditioner,
    Kronecker,
    KroneckerNoisePreconditioner,
    MaskedOperator,
    PartialCholeskyPreconditioner,
    linear_solve_with_info,
)
from gaussx_linalg._testing import dense_solve, psd_operator, tree_allclose


_PSD = lx.positive_semidefinite_tag


def _x64() -> bool:
    return jnp.zeros(()).dtype == jnp.float64


def _rbf(inputs, lengthscale):
    gaps = einx.subtract("row dim, col dim -> row col dim", inputs, inputs)
    return jnp.exp(-einx.sum("row col [dim]", gaps**2) / (2 * lengthscale**2))


def _matern(size, lengthscale=0.2):
    grid = jnp.linspace(0.0, 1.0, size)
    gaps = jnp.abs(einx.subtract("row, col -> row col", grid, grid))
    scaled = 3**0.5 * gaps / lengthscale
    return psd_operator((1 + scaled) * jnp.exp(-scaled))


def _plus_noise(kernel, noise):
    return lx.TaggedLinearOperator(kernel + lx.DiagonalLinearOperator(noise), _PSD)


def _clustered(num_clustered=570, num_isolated=30):
    """Ship tracks and lone buoys: where greedy pivots fail."""
    tracks = 0.3 * jr.uniform(jr.key(0), (num_clustered, 2))
    buoys = 5 + 40 * jr.uniform(jr.key(9), (num_isolated, 2))
    return jnp.concatenate([tracks, buoys])


def _steps(solver, system, rhs) -> int:
    return int(linear_solve_with_info(system, rhs, solver=solver)[1].iterations)


@pytest.mark.x64_only(reason="step counts of the issues, at rtol 1e-6")
@pytest.mark.parametrize("clustered", [True, False], ids=["clustered", "even"])
def test_random_pivots_cut_the_steps_to_a_third(clustered):
    size = 600
    points = _clustered() if clustered else jr.uniform(jr.key(0), (size, 2))
    kernel = psd_operator(_rbf(points, 0.05 if clustered else 0.2))
    system = _plus_noise(kernel, jnp.full(size, 0.01))
    rhs = jr.normal(jr.key(1), (size,))
    solver = AutoSolver(size_threshold=100, preconditioner_rank=40)
    plain = _steps(dataclasses.replace(solver, preconditioner_rank=0), system, rhs)
    assert _steps(solver, system, rhs) <= plain / 3
    if clustered:
        # the reason for the default: greedy pivots go to the lone points
        greedy = dataclasses.replace(solver, pivoting="greedy")
        assert _steps(greedy, system, rhs) > plain / 2


def _grid(sizes):
    return Kronecker(*(_matern(size) for size in sizes))


@pytest.mark.x64_only(reason="step counts of the issues, at rtol 1e-6")
@pytest.mark.parametrize("sizes", [(16, 25), (6, 7, 10)], ids=["two", "three"])
@pytest.mark.parametrize("missing", [0.0, 0.05], ids=["full", "holes"])
def test_the_even_grid_cuts_the_steps_to_a_third(sizes, missing):
    kernel = _grid(sizes)
    size = kernel.in_size()
    count = round(size * (1 - missing))
    noise = jnp.exp(jr.uniform(jr.key(1), (count,), minval=-4.6, maxval=-3.5))
    if missing:
        noise = jnp.full(count, 0.01)
        chosen = jr.permutation(jr.key(2), size)[:count]
        mask = jnp.zeros(size, bool).at[chosen].set(True)
        kernel = MaskedOperator(kernel, mask, mask)
    system = _plus_noise(kernel, noise)
    rhs = jr.normal(jr.key(3), (count,))
    solver = AutoSolver(size_threshold=100)
    assert isinstance(
        solver._solver_for(system).preconditioner, KroneckerNoisePreconditioner
    )
    plain = _steps(dataclasses.replace(solver, preconditioner_rank=0), system, rhs)
    assert _steps(solver, system, rhs) <= plain / 3


@pytest.mark.parametrize("masked", [False, True])
def test_even_noise_is_solved_exactly_on_a_full_grid(masked):
    kernel = _grid((4, 5))
    mask = jnp.ones(20, bool) if masked else None
    inverse = KroneckerNoisePreconditioner.from_operator(
        kernel, jnp.full(20, 0.1), mask
    )
    dense = kernel.as_matrix() + 0.1 * jnp.eye(20)
    rhs = jr.normal(jr.key(0), (20,))
    tolerance = 1e-10 if _x64() else 1e-4
    assert tree_allclose(inverse(rhs), jnp.linalg.solve(dense, rhs), rtol=tolerance)
    assert not inverse.supports_slq()


def test_the_grid_preconditioner_checks_its_sizes():
    kernel = _grid((4, 5))
    with pytest.raises(ValueError, match="pass the mask"):
        KroneckerNoisePreconditioner.from_operator(kernel, jnp.ones(19))
    with pytest.raises(ValueError, match="mask of the 20 cells"):
        KroneckerNoisePreconditioner.from_operator(kernel, 0.1, jnp.ones(20, bool))
    with pytest.raises(ValueError, match="mask of the 20 cells"):
        KroneckerNoisePreconditioner.from_operator(
            kernel, jnp.ones(19), jnp.ones(19, bool)
        )


@pytest.mark.parametrize("scaled", [lambda K: 3.0 * K, lambda K: K / 0.5])
def test_a_scale_in_front_of_the_grid_is_kept(scaled):
    solver = AutoSolver(size_threshold=5)
    noise = jnp.full(20, 0.1)
    scaled = _plus_noise(scaled(_grid((4, 5))), noise)
    preconditioner = solver._solver_for(scaled).preconditioner
    assert isinstance(preconditioner, KroneckerNoisePreconditioner)
    rhs = jr.normal(jr.key(0), (20,))
    exact = dense_solve(scaled, rhs)
    assert tree_allclose(preconditioner(rhs), exact, rtol=1e-8 if _x64() else 1e-3)


def test_huge_variances_for_missing_cells_do_not_spoil_the_grid():
    # a mean of the variances would be 1e5, and CG in float32 then breaks down
    missing = jr.uniform(jr.key(1), (300,)) < 0.1
    system = _plus_noise(_grid((15, 20)), jnp.where(missing, 1e6, 0.01))
    rhs = jr.normal(jr.key(0), (300,))
    solver = AutoSolver(size_threshold=100)
    _, info = linear_solve_with_info(system, rhs, solver=solver)
    assert info.converged
    assert info.iterations < 40


def test_a_good_preconditioner_converges_near_the_rounding_of_float32():
    """The residual b − A x_j, put in every ten steps, made CG diverge here."""
    size = 300
    points = jr.uniform(jr.key(0), (size, 2))
    system = _plus_noise(psd_operator(_rbf(points, 0.2)), jnp.full(size, 0.003))
    noise = jr.normal(jr.key(7), (24, size))
    batch = jnp.sin(5 * points[:, 0]) + 0.1 * noise
    solver = AutoSolver(size_threshold=100)
    info = jax.vmap(lambda b: linear_solve_with_info(system, b, solver=solver)[1])(
        batch
    )
    assert jnp.all(info.converged)
    assert jnp.max(info.iterations) < 40


def test_float32_reports_a_residual_above_its_tolerance():
    size = 300
    points = jr.uniform(jr.key(0), (size, 2)).astype(jnp.float32)
    kernel = psd_operator(_rbf(points, 0.2))
    system = _plus_noise(kernel, jnp.full(size, 1e-6, jnp.float32))
    rhs = jr.normal(jr.key(3), (size,), jnp.float32)
    # the running residual of CG gets there, the true one does not
    solver = AutoSolver(size_threshold=100, preconditioner_rank=0, throw=False)
    stats = solver._solve_with_stats(system, rhs)
    assert jnp.max(jnp.abs(system.mv(stats.value) - rhs)) > 1e-2
    assert not stats.success


def _not_preconditioned():
    size = 30
    kernel = _rbf(jr.uniform(jr.key(0), (size, 2)), 0.3)
    noise = jnp.full(size, 0.1)
    stored = psd_operator(kernel)
    product = lx.FunctionLinearOperator(lambda v: kernel @ v, stored.in_structure())
    return {
        "one_matrix": psd_operator(kernel + 0.1 * jnp.eye(size)),
        "matrix_free": _plus_noise(product, noise),
    }


@pytest.mark.parametrize("name", ["one_matrix", "matrix_free"])
def test_no_guess_without_the_noise_or_cheap_columns(name):
    solver = AutoSolver(size_threshold=5)
    strategy = solver._solver_for(_not_preconditioned()[name])
    assert isinstance(strategy, CGSolver)
    assert strategy.preconditioner is None


def test_a_given_preconditioner_wins():
    noise = jnp.full(20, 0.1)
    solver = AutoSolver(size_threshold=5, preconditioner=JacobiPreconditioner(noise))
    strategy = solver._solver_for(_plus_noise(_grid((4, 5)), noise))
    assert isinstance(strategy.preconditioner, JacobiPreconditioner)


@pytest.mark.parametrize("noise", [0.0, 1e-9, 0.1])
def test_a_tiny_noise_does_not_break_the_factor(noise):
    points = jr.uniform(jr.key(0), (60, 2))
    kernel = psd_operator(_rbf(points, 0.3))
    system = _plus_noise(kernel, jnp.full(60, noise))
    preconditioner = AutoSolver(size_threshold=5)._solver_for(system).preconditioner
    dense = preconditioner.as_operator(system).as_matrix()
    assert jnp.all(jnp.isfinite(dense))
    # rounding is relative to the largest eigenvalue of M⁻¹
    values = jnp.linalg.eigvalsh((dense + dense.T) / 2)
    assert values[0] > -1e-3 * values[-1]


def _kernel_system(theta, grid):
    if grid:
        first = psd_operator(theta * _matern(5).as_matrix())
        return _plus_noise(Kronecker(first, _matern(6)), jnp.linspace(0.1, 0.3, 30))
    points = jr.uniform(jr.key(0), (30, 2))
    kernel = psd_operator(theta * _rbf(points, 0.4))
    return _plus_noise(kernel, 0.1 * theta * jnp.ones(30))


@pytest.mark.parametrize("grid", [False, True], ids=["points", "grid"])
def test_value_gradient_and_batches_match_the_dense_solve(grid):
    solver = AutoSolver(size_threshold=5, preconditioner_rank=8)
    rhs = jr.normal(jr.key(1), (30,))

    def quadratic(theta):
        return rhs @ solver.solve(_kernel_system(theta, grid), rhs)

    def exact(theta):
        return rhs @ jnp.linalg.solve(_kernel_system(theta, grid).as_matrix(), rhs)

    thetas = jnp.array([0.7, 1.5])
    values, slopes = jax.jit(jax.vmap(jax.value_and_grad(quadratic)))(thetas)
    reference, reference_slopes = jax.vmap(jax.value_and_grad(exact))(thetas)
    tolerance = 1e-4 if _x64() else 1e-2
    assert tree_allclose(values, reference, rtol=tolerance)
    assert tree_allclose(slopes, reference_slopes, rtol=tolerance)


def test_the_rank_stops_once_the_rest_is_below_the_noise():
    # a rank-3 kernel: the fourth pivot would find only rounding
    features = jr.normal(jr.key(0), (40, 3))
    kernel = psd_operator(features @ features.T)
    for shift in (jnp.asarray(0.1), jnp.full(40, 0.1)):
        columns = []

        def column(index, columns=columns):
            jax.debug.callback(lambda i: columns.append(int(i)), index)
            return kernel.matrix[:, index]

        PartialCholeskyPreconditioner.from_operator(
            kernel,
            20,
            shift=shift,
            pivoting="random",
            diagonal=jnp.diagonal(kernel.matrix),
            column=column,
            trace_rtol=0.1,
        )
        jax.effects_barrier()
        assert len(columns) == 3


def _leaf(size, seed):
    """A covariance block that is only a product, and its dense form."""
    root = jr.normal(jr.key(seed), (size, size // 2))
    structure = jax.ShapeDtypeStruct((size,), root.dtype)
    block = lx.FunctionLinearOperator(
        lambda v: root @ (root.T @ v) / size + v, structure, _PSD
    )
    return block, root @ root.T / size + jnp.eye(size)


def _structured(name):
    (first, dense_first), (_, dense_second) = _leaf(24, 0), _leaf(4, 1)
    small = psd_operator(dense_second)
    zeros = jnp.zeros((24, 4))
    if name == "blocks":
        dense = jnp.block([[dense_first, zeros], [zeros.T, dense_second]])
        return BlockDiag(first, small), dense
    if name == "scaled":
        dense = jnp.block([[dense_first, zeros], [zeros.T, dense_second]])
        return -2.0 * BlockDiag(first, small), -2.0 * dense
    if name == "kronecker":
        return Kronecker(first, small), jnp.kron(dense_first, dense_second)
    if name == "nested":
        dense = jnp.kron(dense_second, dense_first)
        return Kronecker(small, BlockDiag(first)), dense
    if name == "negative":
        return -first, -dense_first
    return first @ (first / 2.0), dense_first @ dense_first / 2


_STRUCTURED = ["blocks", "scaled", "kronecker", "nested", "negative", "product"]


@pytest.mark.parametrize("name", _STRUCTURED)
def test_a_matrix_free_part_goes_to_cg(name):
    system, dense = _structured(name)
    solver = AutoSolver(size_threshold=10)
    rhs = jr.normal(jr.key(5), (system.in_size(),))
    solution, info = linear_solve_with_info(system, rhs, solver=solver)
    exact = jnp.linalg.solve(dense, rhs)
    # in norm: CG promises nothing for a small entry
    error = jnp.linalg.norm(solution - exact) / jnp.linalg.norm(exact)
    assert error < (1e-4 if _x64() else 1e-3)
    assert info.converged
    assert info.iterations > 0
    # the large part is never factored; the small one may be
    text = str(jax.make_jaxpr(lambda v: solver.solve(system, v))(rhs))
    assert "[24,24] = cholesky" not in text
    assert "[24,24] = lu" not in text
    assert "24,24] " not in "".join(
        line for line in text.splitlines() if "cholesky" in line or "lu_" in line
    )


@pytest.mark.parametrize("name", _STRUCTURED)
def test_the_logdet_of_the_parts_adds_up(name):
    system, dense = _structured(name)
    solver = AutoSolver(size_threshold=10)
    values = jax.vmap(lambda key: solver.logdet(system, key=key))(
        jr.split(jr.key(0), 30)
    )
    exact = jnp.linalg.slogdet(dense)[1]
    # the mean over 30 keys, against its own standard error
    error = jnp.std(values) / 30**0.5
    assert jnp.abs(jnp.mean(values) - exact) < 4 * error + 1e-3 * jnp.abs(exact)
    assert jnp.isfinite(solver.logdet(system))


def test_equal_blocks_get_probes_of_their_own():
    first, _ = _leaf(24, 0)
    solver = AutoSolver(size_threshold=10)
    one = solver.logdet(BlockDiag(first), key=jr.key(0))
    two = solver.logdet(BlockDiag(first, first), key=jr.key(0))
    assert not jnp.isclose(two, 2 * one, rtol=1e-6)


def test_a_stored_block_keeps_its_exact_solve():
    _, dense = _leaf(24, 0)
    stored = psd_operator(dense)
    solver = AutoSolver(size_threshold=10)
    for system in BlockDiag(stored, stored), Kronecker(stored, stored):
        assert type(solver._get_strategy(system)).__name__ == "DenseSolver"
    mixed = BlockDiag(_leaf(24, 1)[0], stored)
    strategy = solver._get_strategy(mixed)
    names = [type(strategy._solver_for(part)).__name__ for part in mixed.operators]
    assert names == ["AutoSolver", "DenseSolver"]


def test_blocks_of_a_definite_sum_are_definite():
    first, dense = _leaf(24, 0)
    noise = jnp.full(24, 0.5)
    system = _plus_noise(BlockDiag(first), noise)
    solver = AutoSolver(size_threshold=10)
    assert type(solver._get_strategy(system)).__name__ == "BlockwiseSolver"
    rhs = jr.normal(jr.key(5), (24,))
    exact = jnp.linalg.solve(dense + 0.5 * jnp.eye(24), rhs)
    assert jnp.allclose(solver.solve(system, rhs), exact, atol=1e-3)


def test_the_residual_of_a_product_of_parts_meets_the_tolerance():
    # each part alone would leave cond(A_1) times its tolerance
    values = jnp.geomspace(1e-3, 1.0, 40)
    structure = jax.eval_shape(lambda: values)
    part = lx.FunctionLinearOperator(lambda v: values * v, structure, _PSD)
    rhs = jr.normal(jr.key(0), (1600,))
    solver = AutoSolver(size_threshold=10)
    _, info = linear_solve_with_info(Kronecker(part, part), rhs, solver=solver)
    assert info.residual_norm < 1e-2 * jnp.linalg.norm(rhs)
    if _x64():
        assert info.converged


def test_the_gradient_goes_through_the_parts():
    unit, dense = _leaf(24, 0)
    rhs = jr.normal(jr.key(5), (48,))
    solver = AutoSolver(size_threshold=10)

    def quadratic(theta):
        block = lx.FunctionLinearOperator(
            lambda v: theta * unit.mv(v) + v, unit.in_structure(), _PSD
        )
        scales = lx.DiagonalLinearOperator(theta * jnp.array([1.0, 2.0]))
        return rhs @ solver.solve(Kronecker(scales, block), rhs)

    def exact(theta):
        matrix = jnp.kron(
            theta * jnp.diag(jnp.array([1.0, 2.0])), theta * dense + jnp.eye(24)
        )
        return rhs @ jnp.linalg.solve(matrix, rhs)

    thetas = jnp.array([0.7, 1.5])
    slopes = jax.jit(jax.vmap(jax.grad(quadratic)))(thetas)
    tolerance = 1e-4 if _x64() else 1e-2
    assert tree_allclose(slopes, jax.vmap(jax.grad(exact))(thetas), rtol=tolerance)


def test_a_block_that_does_not_converge_is_reported():
    ill = lx.FunctionLinearOperator(
        lambda v: jnp.geomspace(1e-8, 1.0, 400) * v,
        jax.eval_shape(lambda: jnp.ones(400)),
        _PSD,
    )
    good, _ = _leaf(24, 0)
    system = BlockDiag(good, ill)
    rhs = jnp.ones(424)
    solver = AutoSolver(size_threshold=10, throw=False)
    _, info = linear_solve_with_info(system, rhs, solver=solver)
    _, alone = linear_solve_with_info(good, rhs[:24], solver=solver)
    assert info.iterations > alone.iterations
    assert not info.converged
