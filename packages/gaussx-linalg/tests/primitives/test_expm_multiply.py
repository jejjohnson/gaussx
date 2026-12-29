"""f(A) b of an operator that need not be symmetric, and its error estimate.

The references are dense: ``jax.scipy.linalg.expm`` and an ``eigh`` of A.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from jax.scipy.linalg import expm

import gaussx_linalg


def _tol():
    # 1e-9 in float64 and 1e-4 in float32, for well-scaled problems
    return 1e-9 if jnp.result_type(float) == jnp.float64 else 1e-4


def _axis(n, speed, mixing):
    # upwind advection plus diffusion on one axis of n cells of size 1
    main = (-2 * mixing - speed) * jnp.eye(n)
    return main + mixing * jnp.eye(n, k=1) + (mixing + speed) * jnp.eye(n, k=-1)


def _closed_path(n):
    # −L for the Laplacian of a path, which maps a constant field to 0
    laplacian = 2 * jnp.eye(n) - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
    return -laplacian.at[0, 0].set(1).at[-1, -1].set(1)


GENERATORS = {
    "advection-diffusion": _axis(24, 1.0, 0.3),
    "rotation": jnp.array([[0.0, -2.0], [2.0, 0.0]]),
    "jordan": jnp.eye(6, k=1) - 0.5 * jnp.eye(6),
    "random": jr.normal(jr.key(0), (8, 8)) / 2,
}


@pytest.mark.parametrize("name", GENERATORS)
def test_expm_multiply_is_the_dense_exponential(name):
    generator = jnp.asarray(GENERATORS[name], jnp.result_type(float))
    c = jr.normal(jr.key(1), (generator.shape[0],))
    got = gaussx_linalg.expm_multiply(lx.MatrixLinearOperator(generator), c, t=0.7)
    assert jnp.allclose(got, expm(0.7 * generator) @ c, atol=_tol())


def test_structures_are_used_and_the_operator_is_never_formed(monkeypatch):
    G_x, G_y = _axis(12, 1.0, 0.1), _axis(10, 0.5, 0.2)
    grid = gaussx_linalg.KroneckerSum(
        lx.MatrixLinearOperator(G_x), lx.MatrixLinearOperator(G_y)
    )
    stacked = gaussx_linalg.BlockDiag(
        grid, lx.DiagonalLinearOperator(jnp.array([-1.0, 2.0]))
    )
    dense = expm(0.4 * stacked.as_matrix())
    c = jr.normal(jr.key(1), (122,))

    def refuse(self):
        raise AssertionError("formed the whole matrix")

    monkeypatch.setattr(gaussx_linalg.KroneckerSum, "as_matrix", refuse)
    monkeypatch.setattr(gaussx_linalg.BlockDiag, "as_matrix", refuse)
    got = gaussx_linalg.expm_multiply(stacked, c, t=0.4)
    assert jnp.allclose(got, dense @ c, atol=_tol())


def test_a_matrix_free_operator_makes_no_square_array():
    n = 1000

    def step(c):
        # upwind advection plus diffusion on a ring
        return 1.2 * jnp.roll(c, 1) + 0.2 * jnp.roll(c, -1) - 1.4 * c

    G = lx.FunctionLinearOperator(step, jax.ShapeDtypeStruct((n,), jnp.float32))

    def loss(c):
        return jnp.sum(gaussx_linalg.expm_multiply(G, c) ** 2)

    c = jr.normal(jr.key(0), (n,), dtype=jnp.float32)
    for function in (loss, jax.grad(loss)):
        text = str(jax.make_jaxpr(function)(c))
        assert f"{n},{n}" not in text and f"{2 * n},{2 * n}" not in text


def test_a_long_time_can_be_split():
    generator = 10 * _axis(60, 1.0, 0.3)
    c = jr.normal(jr.key(1), (60,))
    G = lx.MatrixLinearOperator(generator)
    exact = expm(2.0 * generator) @ c
    one = gaussx_linalg.expm_multiply(G, c, t=2.0, lanczos_order=20)
    many = gaussx_linalg.expm_multiply(G, c, t=2.0, lanczos_order=20, num_steps=8)
    assert jnp.linalg.norm(one - exact) > 1e-2 * jnp.linalg.norm(exact)
    assert jnp.linalg.norm(many - exact) < 1e-4 * jnp.linalg.norm(exact)
    with pytest.raises(ValueError, match="num_steps"):
        gaussx_linalg.expm_multiply(G, c, num_steps=0)


CASES = {
    # the Krylov space is one vector, and none at all
    "constant field": (_closed_path(6), jnp.ones(6)),
    "zero vector": (_closed_path(6), jnp.zeros(6)),
    "one mode of a random matrix": (GENERATORS["random"], jnp.arange(8.0)),
    "jordan": (GENERATORS["jordan"], jnp.ones(6)),
}


def _cubic(matrix, scale):
    # exact in four steps, and cheap to compile
    return scale * matrix @ matrix @ matrix + matrix @ matrix


def _loss_through_krylov(function, order, weights):
    def loss(generator, c, t):
        lazy = gaussx_linalg.matrix_function(
            jnp.exp,
            lx.MatrixLinearOperator(generator),
            dense_fn=lambda matrix: function(matrix, t),
            lanczos_order=order,
        )
        return weights @ lazy.mv(c)

    return loss


@pytest.mark.parametrize("name", CASES)
def test_derivatives_are_those_of_the_dense_function(name):
    dtype = jnp.result_type(float)
    generator, c = (jnp.asarray(value, dtype) for value in CASES[name])
    weights = jr.normal(jr.key(2), c.shape, dtype)
    krylov = _loss_through_krylov(_cubic, 4, weights)

    def dense(generator, c, t):
        return weights @ _cubic(generator, t) @ c

    point = (generator, c, jnp.asarray(0.7, dtype))
    got = jax.jit(jax.grad(krylov, argnums=(0, 1, 2)))(*point)
    expected = jax.grad(dense, argnums=(0, 1, 2))(*point)
    for left, right in zip(got, expected, strict=True):
        assert jnp.allclose(left, right, atol=_tol(), rtol=_tol())
    direction = (jnp.cos(generator), weights, jnp.asarray(1.3, dtype))
    _, forward = jax.jit(lambda *args: jax.jvp(krylov, *args))(point, direction)
    _, reference = jax.jvp(dense, point, direction)
    assert jnp.allclose(forward, reference, atol=_tol(), rtol=_tol())


@pytest.mark.slow
@pytest.mark.parametrize("size", [1e-5, 1e5])
def test_derivatives_do_not_depend_on_the_units(size):
    # the exponential of a matrix with one huge block loses every digit
    generator = GENERATORS["jordan"]
    c, direction = size * jnp.ones(6), jnp.cos(generator) / size

    def krylov(generator):
        G = lx.MatrixLinearOperator(generator)
        return gaussx_linalg.expm_multiply(G, c, lanczos_order=6)

    exact = jax.jacfwd(lambda generator: expm(generator) @ c)(generator)
    _, forward = jax.jit(lambda *args: jax.jvp(krylov, *args))(
        (generator,), (direction,)
    )
    expected = jnp.tensordot(exact, direction, 2)
    assert jnp.allclose(forward, expected, rtol=_tol(), atol=_tol())
    weights = size * jnp.arange(1.0, 7.0)
    got = jax.jit(jax.grad(lambda generator: weights @ krylov(generator)))(generator)
    expected = jnp.tensordot(weights, exact, 1)
    assert jnp.allclose(got, expected, rtol=1e-3, atol=_tol() * size**2)


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_derivatives_of_expm_multiply(name):
    dtype = jnp.result_type(float)
    generator, c = (jnp.asarray(value, dtype) for value in CASES[name])

    def krylov(generator, c, t):
        G = lx.MatrixLinearOperator(generator)
        return jnp.sum(gaussx_linalg.expm_multiply(G, c, t=t) ** 2)

    def dense(generator, c, t):
        return jnp.sum((expm(t * generator) @ c) ** 2)

    point = (generator, c, jnp.asarray(0.7, dtype))
    got = jax.grad(krylov, argnums=(0, 1, 2))(*point)
    expected = jax.grad(dense, argnums=(0, 1, 2))(*point)
    for left, right in zip(got, expected, strict=True):
        assert jnp.allclose(left, right, atol=10 * _tol(), rtol=10 * _tol())


def test_a_second_derivative_raises_instead_of_being_wrong():
    loss = _loss_through_krylov(_cubic, 4, jnp.ones(6))
    with pytest.raises(NotImplementedError, match="first derivatives"):
        jax.hessian(loss)(GENERATORS["jordan"], jnp.ones(6), 1.0)


def test_vmap_over_vectors_times_and_gradients():
    generator = GENERATORS["random"]
    columns = jr.normal(jr.key(4), (3, 8))
    times = jnp.array([0.1, 0.5, 1.0])
    loss = _loss_through_krylov(_cubic, 4, jnp.ones(8))
    gradient = jax.vmap(jax.grad(loss, argnums=1), in_axes=(None, 0, 0))
    for row, t in zip(gradient(generator, columns, times), times, strict=True):
        assert jnp.allclose(row, _cubic(generator, t).sum(0), atol=_tol(), rtol=_tol())


def test_matrix_function_with_dense_fn_and_its_transpose():
    generator = GENERATORS["random"]
    A = lx.MatrixLinearOperator(generator)
    lazy = gaussx_linalg.matrix_function(jnp.exp, A, dense_fn=expm)
    dense = expm(generator)
    assert isinstance(lazy, gaussx_linalg.KrylovFunction)
    assert not lx.is_symmetric(lazy)
    assert jnp.allclose(lazy.as_matrix(), dense, atol=_tol())
    assert jnp.allclose(lazy.T.as_matrix(), dense.T, atol=_tol())
    with pytest.raises(ValueError, match="dense_fn"):
        gaussx_linalg.matrix_function(jnp.exp, A)


# ---------------------------------------------------------------------------
# matrix_function_with_info
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("time", "enough"), [(1.0, True), (1e3, False), (1e4, False)])
def test_info_says_whether_fifty_steps_were_enough(time, enough):
    # diffusion along a path of 200 nodes
    L = lx.MatrixLinearOperator(-_closed_path(200), lx.symmetric_tag)
    b = jr.normal(jr.key(0), (200,))
    value, info = gaussx_linalg.matrix_function_with_info(
        lambda g: jnp.exp(-time * g), L, b
    )
    assert bool(info.converged) is enough
    lazy = gaussx_linalg.matrix_function(lambda g: jnp.exp(-time * g), L)
    assert jnp.allclose(value, lazy.mv(b), atol=_tol())


FUNCTIONS = {
    "exp": lambda g: jnp.exp(-g),
    "inverse root": lambda g: g**-0.5,
    "log": jnp.log,
}
SPECTRA = {
    "even": jnp.linspace(1.0, 100.0, 80),
    "log-spaced": jnp.logspace(-2, 1, 80),
    "clustered": jnp.concatenate(
        [1 + 0.01 * jnp.arange(40.0), jnp.linspace(5, 50, 40)]
    ),
    "decaying": 0.05 + 10 * jnp.exp(-0.2 * jnp.arange(80.0)),
    "quadratic": 0.1 + jnp.linspace(0.0, 5.0, 80) ** 2,
}


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("spectrum", SPECTRA)
def test_the_estimate_follows_the_true_error(function, spectrum):
    fn, values = FUNCTIONS[function], SPECTRA[spectrum]
    basis, _ = jnp.linalg.qr(jr.normal(jr.key(1), (80, 80)))
    A = lx.MatrixLinearOperator((basis * values) @ basis.T, lx.symmetric_tag)
    b = jr.normal(jr.key(2), (80,))
    exact = basis @ (fn(values) * (basis.T @ b))
    # rounding, where neither number says anything; it grows with ‖A‖
    floor = 1e4 * jnp.finfo(exact.dtype).eps

    @functools.partial(jax.jit, static_argnums=1)
    def run(b, order):
        return gaussx_linalg.matrix_function_with_info(fn, A, b, lanczos_order=order)

    def true_error(value):
        return jnp.linalg.norm(value - exact) / jnp.linalg.norm(exact)

    value, info = run(b, 20)
    error, error_before = true_error(value), true_error(run(b, 16)[0])
    if error > floor:
        # it is the error 4 steps earlier, and not much below the present one
        assert 0.1 * error < info.error < 3 * error_before
        if function != "exp":
            # the error of exp can fall by any factor in 4 steps
            assert info.error < 100 * error


def test_info_on_exact_and_empty_answers():
    b = jnp.arange(1.0, 7.0)
    diagonal = lx.DiagonalLinearOperator(b)
    L = lx.MatrixLinearOperator(-_closed_path(6), lx.symmetric_tag)
    for operator, vector, order in (
        (diagonal, b, 3),
        (L, jnp.zeros(6), 3),
        (L, b, 6),
        (gaussx_linalg.BlockDiag(diagonal, L), jnp.zeros(12), 3),
    ):
        _, info = gaussx_linalg.matrix_function_with_info(
            jnp.exp, operator, vector, lanczos_order=order
        )
        assert info.error == 0 and info.converged


def _resolvent(matrix):
    # (2 I − A)⁻¹
    return jnp.linalg.inv(2 * jnp.eye(matrix.shape[0], dtype=matrix.dtype) - matrix)


def test_info_with_arnoldi_and_under_transforms():
    generator = _axis(40, 1.0, 0.3)
    A = lx.MatrixLinearOperator(generator)
    exact = jnp.linalg.inv(2 * jnp.eye(40) - generator)
    b = jr.normal(jr.key(0), (40,))

    @functools.partial(jax.jit, static_argnums=1)
    def run(b, order):
        return gaussx_linalg.matrix_function_with_info(
            jnp.exp, A, b, lanczos_order=order, dense_fn=_resolvent
        )

    _, coarse = run(b, 4)
    value, fine = run(b, 24)
    assert not coarse.converged and fine.converged
    assert jnp.allclose(value, exact @ b, atol=1e-6)
    _, batched = jax.vmap(lambda b: run(b, 24))(jnp.stack([b, 0 * b]))
    assert batched.converged.all() and batched.error[1] == 0


def test_the_estimate_has_no_derivative_and_the_value_keeps_its_own():
    generator = _axis(20, 1.0, 0.3)
    A = lx.MatrixLinearOperator(generator)

    @jax.jit
    @functools.partial(jax.grad, has_aux=True)
    def gradient(b, weight):
        value, info = gaussx_linalg.matrix_function_with_info(
            jnp.exp, A, b, lanczos_order=20, dense_fn=_resolvent
        )
        return value.sum() + weight * info.error, info

    b = jr.normal(jr.key(0), (20,))
    got, info = gradient(b, 1e6)
    assert info.converged
    exact = jnp.linalg.inv(2 * jnp.eye(20) - generator)
    assert jnp.allclose(got, exact.sum(0), atol=_tol())
