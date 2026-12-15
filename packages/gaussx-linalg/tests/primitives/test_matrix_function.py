"""`matrix_function` and `KrylovFunction`: f(A) = Q diag(f(γ)) Qᵀ (gh-958).

The references are a dense ``eigh`` of A; the Krylov route is checked at
full order (where Lanczos is exact) and on a path-graph heat kernel at a
fixed order, and the structured routes are checked never to densify A.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import gaussx_linalg
from gaussx_linalg._testing import random_pd_operator


def _float():
    return jnp.result_type(float)


def _dense_function(matrix, fn):
    # f(A) = Q diag(f(γ)) Qᵀ
    eigenvalues, vectors = jnp.linalg.eigh(matrix)
    return vectors @ jnp.diag(fn(eigenvalues)) @ vectors.T


def _spd(n, low=0.5, high=3.0, seed=0):
    # A = Q diag(linspace(low, high)) Qᵀ, condition number high / low
    dtype = _float()
    q, _ = jnp.linalg.qr(jr.normal(jr.key(seed), (n, n), dtype=dtype))
    spectrum = jnp.linspace(low, high, n, dtype=dtype)
    return q @ jnp.diag(spectrum) @ q.T


def _path_laplacian(n, dtype=None):
    dtype = _float() if dtype is None else dtype
    main = jnp.concatenate(
        [jnp.ones(1, dtype), 2.0 * jnp.ones(n - 2, dtype), jnp.ones(1, dtype)]
    )
    off = jnp.diag(jnp.ones(n - 1, dtype), 1)
    return jnp.diag(main) - off - off.T


def _never_densify(monkeypatch, cls):
    def fail(self):
        raise AssertionError(f"{cls.__name__}.as_matrix was called")

    monkeypatch.setattr(cls, "as_matrix", fail)


# ---------------------------------------------------------------------------
# The Krylov route against a dense eigh
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.x64_only(reason="asserts 1e-8 relative agreement with a dense eigh")
@pytest.mark.parametrize(
    "fn",
    [lambda g: jnp.exp(-g), jnp.log, lambda g: g**-0.5],
    ids=["exp", "log", "inverse_sqrt"],
)
def test_full_order_matches_dense_eigh(fn):
    matrix = _spd(60)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    krylov = gaussx_linalg.KrylovFunction(operator, fn, lanczos_order=60)
    reference = _dense_function(matrix, fn)
    error = jnp.linalg.norm(krylov.as_matrix() - reference)
    assert error <= 1e-8 * jnp.linalg.norm(reference)


@pytest.mark.slow
@pytest.mark.parametrize("t", [0.1, 1.0, 10.0])
def test_path_graph_heat_kernel(t):
    """exp(−t L) v at order 40 against the dense heat kernel, N = 500."""
    n = 500
    laplacian = _path_laplacian(n)
    operator = lx.MatrixLinearOperator(laplacian, lx.symmetric_tag)
    heat = gaussx_linalg.matrix_function(
        lambda g: jnp.exp(-t * g), operator, lanczos_order=40
    )
    assert isinstance(heat, gaussx_linalg.KrylovFunction)
    vector = jr.normal(jr.key(1), (n,), dtype=_float())
    reference = _dense_function(laplacian, lambda g: jnp.exp(-t * g)) @ vector
    # 1e-6 in float64; float32 round-off over 40 reorthogonalised steps
    rtol = 1e-6 if _float() == jnp.float64 else 1e-4
    error = jnp.linalg.norm(heat.mv(vector) - reference)
    assert error <= rtol * jnp.linalg.norm(reference)


def test_start_vector_in_an_invariant_subspace():
    """A Krylov space smaller than m (Lanczos breaks down) is still exact."""
    dtype = _float()
    diagonal = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dtype)
    operator = lx.MatrixLinearOperator(jnp.diag(diagonal), lx.symmetric_tag)
    krylov = gaussx_linalg.KrylovFunction(operator, jnp.exp, lanczos_order=5)
    unit = jnp.zeros(5, dtype).at[2].set(1.0)
    expected = jnp.zeros(5, dtype).at[2].set(jnp.exp(diagonal[2]))
    assert jnp.allclose(krylov.mv(unit), expected, rtol=1e-5)


def test_zero_vector_maps_to_zero():
    operator = random_pd_operator(jr.key(0), 4)
    krylov = gaussx_linalg.KrylovFunction(operator, jnp.exp)
    zero = jnp.zeros(4, dtype=_float())
    assert jnp.array_equal(krylov.mv(zero), zero)


@pytest.mark.slow
def test_gradient_at_the_zero_vector_is_the_linear_map():
    """d f(A) v / dv at v = 0 is f(A), not NaN (f(A) v is linear in v)."""
    operator = lx.MatrixLinearOperator(
        jnp.array([[2.0]], dtype=_float()), lx.symmetric_tag
    )
    krylov = gaussx_linalg.matrix_function(jnp.exp, operator)
    gradient = jax.grad(lambda v: krylov.mv(v)[0])(jnp.zeros(1, dtype=_float()))
    assert jnp.allclose(gradient, jnp.exp(2.0), rtol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("at_zero", [False, True], ids=["random", "zero"])
def test_jacobian_in_v_at_full_order_is_f_of_a(at_zero):
    matrix = _spd(5)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    krylov = gaussx_linalg.KrylovFunction(operator, jnp.exp, lanczos_order=5)
    vector = jr.normal(jr.key(4), (5,), dtype=matrix.dtype)
    vector = jnp.zeros_like(vector) if at_zero else vector
    jacobian = jax.jacfwd(krylov.mv)(vector)
    reference = _dense_function(matrix, jnp.exp)
    assert jnp.allclose(jacobian, reference, rtol=1e-4, atol=1e-4)


def test_jacobian_in_v_keeps_the_basis_dependence():
    """f = 1 at order 1 returns v exactly, so the Jacobian is I, not q qᵀ."""
    operator = lx.MatrixLinearOperator(
        jnp.diag(jnp.array([1.0, 2.0], dtype=_float())), lx.symmetric_tag
    )
    krylov = gaussx_linalg.KrylovFunction(operator, jnp.ones_like, lanczos_order=1)
    jacobian = jax.jacfwd(krylov.mv)(jnp.ones(2, dtype=_float()))
    assert jnp.allclose(jacobian, jnp.eye(2), atol=1e-5)


@pytest.mark.slow
def test_gradient_with_repeated_ritz_values_is_finite():
    """A(θ) = θ I at θ = 0: T = 0 has a double eigenvalue; d/dθ exp(θ) v = v."""
    vector = jnp.array([1.0, 0.0], dtype=_float())

    def heat(theta):
        operator = lx.MatrixLinearOperator(
            theta * jnp.eye(2, dtype=_float()), lx.symmetric_tag
        )
        krylov = gaussx_linalg.KrylovFunction(operator, jnp.exp, lanczos_order=2)
        return krylov.mv(vector)

    derivative = jax.jacfwd(heat)(jnp.zeros((), dtype=_float()))
    assert jnp.allclose(derivative, vector, atol=1e-5)
    gradient = jax.grad(lambda theta: heat(theta)[0])(jnp.zeros((), dtype=_float()))
    assert jnp.allclose(gradient, 1.0, atol=1e-5)


@pytest.mark.slow
def test_small_distinct_ritz_values_keep_their_divided_difference():
    """A(θ) = [[1e-5, θ], [θ, 2e-5]], f = log: d/dθ f(A) e₁ at θ = 0.

    The off-diagonal entry of d log(A) is the divided difference
    (log 2e-5 − log 1e-5) / (2e-5 − 1e-5) = log(2) / 1e-5.
    """
    dtype = _float()
    vector = jnp.array([1.0, 0.0], dtype=dtype)

    def log_column(theta):
        matrix = jnp.array([[1e-5, 0.0], [0.0, 2e-5]], dtype=dtype)
        matrix = matrix + theta * jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
        operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
        krylov = gaussx_linalg.KrylovFunction(operator, jnp.log, lanczos_order=2)
        return krylov.mv(vector)

    derivative = jax.jacfwd(log_column)(jnp.zeros((), dtype=dtype))
    assert jnp.allclose(derivative[1], jnp.log(2.0) / 1e-5, rtol=1e-3)


class _Heat(eqx.Module):
    time: jax.Array

    def __call__(self, gamma):
        return jnp.exp(-self.time * gamma)


def test_gradient_with_respect_to_a_parameter_of_f():
    """d/dt vᵀ exp(−t A) v = −vᵀ A exp(−t A) v, through f's array leaf."""
    matrix = _spd(6)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    vector = jr.normal(jr.key(5), (6,), dtype=matrix.dtype)

    def quadratic_form(time):
        krylov = gaussx_linalg.KrylovFunction(operator, _Heat(time), lanczos_order=6)
        return vector @ krylov.mv(vector)

    def closed_over(time):
        heat = gaussx_linalg.KrylovFunction(
            operator, lambda g: jnp.exp(-time * g), lanczos_order=6
        )
        return vector @ heat.mv(vector)

    time = jnp.asarray(0.3, dtype=matrix.dtype)
    heat = _dense_function(matrix, lambda g: jnp.exp(-time * g))
    expected = -(vector @ matrix @ heat @ vector)
    assert jnp.allclose(jax.grad(quadratic_form)(time), expected, rtol=1e-4)
    assert jnp.allclose(jax.grad(closed_over)(time), expected, rtol=1e-4)


def test_lanczos_order_default_and_clamp():
    small = random_pd_operator(jr.key(0), 6)
    assert gaussx_linalg.KrylovFunction(small, jnp.exp).lanczos_order == 6
    assert (
        gaussx_linalg.KrylovFunction(small, jnp.exp, lanczos_order=99).lanczos_order
        == 6
    )
    large = lx.MatrixLinearOperator(_path_laplacian(80), lx.symmetric_tag)
    assert gaussx_linalg.KrylovFunction(large, jnp.exp).lanczos_order == 50
    with pytest.raises(ValueError, match="lanczos_order"):
        gaussx_linalg.KrylovFunction(small, jnp.exp, lanczos_order=0)


def test_krylov_function_is_symmetric_and_carries_tags():
    base = random_pd_operator(jr.key(0), 4)
    plain = gaussx_linalg.KrylovFunction(base, jnp.exp)
    psd = gaussx_linalg.matrix_function(
        jnp.exp, base, tags=lx.positive_semidefinite_tag
    )
    assert plain.transpose() is plain
    assert lx.is_symmetric(plain) and not lx.is_positive_semidefinite(plain)
    assert lx.is_positive_semidefinite(psd)
    assert not lx.is_diagonal(plain)


@pytest.mark.slow
def test_jit_and_vmap_over_vectors():
    matrix = _spd(8)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    krylov = gaussx_linalg.KrylovFunction(operator, jnp.exp, lanczos_order=8)
    vectors = jr.normal(jr.key(2), (3, 8), dtype=matrix.dtype)
    batched = jax.jit(jax.vmap(krylov.mv))(vectors)
    looped = jnp.stack([krylov.mv(v) for v in vectors])
    assert jnp.allclose(batched, looped, rtol=1e-5, atol=1e-5)
    reference = vectors @ _dense_function(matrix, jnp.exp)
    assert jnp.allclose(batched, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.slow
@pytest.mark.x64_only(reason="finite-difference gradient check needs float64 steps")
def test_grad_through_a_parameter_of_a_matches_finite_differences():
    """d/dθ vᵀ exp(−(θ L + I)) v by autodiff and by central differences."""
    laplacian = _path_laplacian(20)
    vector = jr.normal(jr.key(3), (20,))

    def quadratic_form(theta):
        operator = lx.MatrixLinearOperator(
            theta * laplacian + jnp.eye(20), lx.symmetric_tag
        )
        heat = gaussx_linalg.matrix_function(
            lambda g: jnp.exp(-g), operator, lanczos_order=20
        )
        return vector @ heat.mv(vector)

    theta, step = 0.7, 1e-5
    gradient = jax.grad(quadratic_form)(theta)
    central = (quadratic_form(theta + step) - quadratic_form(theta - step)) / (2 * step)
    assert jnp.allclose(gradient, central, rtol=1e-6)


# ---------------------------------------------------------------------------
# The structured routes
# ---------------------------------------------------------------------------


def test_diagonal_route(monkeypatch):
    diagonal = jnp.array([1.0, 4.0, 9.0], dtype=_float())
    operator = lx.DiagonalLinearOperator(diagonal)
    _never_densify(monkeypatch, lx.DiagonalLinearOperator)
    result = gaussx_linalg.matrix_function(jnp.sqrt, operator)
    assert isinstance(result, lx.DiagonalLinearOperator)
    assert jnp.allclose(result.diagonal, jnp.array([1.0, 2.0, 3.0]))


def test_identity_and_tags_on_the_diagonal_route():
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), _float()))
    result = gaussx_linalg.matrix_function(
        jnp.exp, identity, tags=lx.positive_semidefinite_tag
    )
    assert isinstance(result, lx.TaggedLinearOperator)
    assert lx.is_positive_semidefinite(result)
    assert jnp.allclose(lx.diagonal(result), jnp.e)


def test_block_diag_route(monkeypatch):
    dense_block = random_pd_operator(jr.key(0), 3)
    diagonal_block = lx.DiagonalLinearOperator(jnp.array([0.5, 2.0], dtype=_float()))
    operator = gaussx_linalg.BlockDiag(dense_block, diagonal_block)
    expected = _dense_function(operator.as_matrix(), jnp.exp)
    _never_densify(monkeypatch, gaussx_linalg.BlockDiag)
    result = gaussx_linalg.matrix_function(jnp.exp, operator)
    assert isinstance(result, gaussx_linalg.BlockDiag)
    first, second = result.operators
    assert isinstance(first, gaussx_linalg.KrylovFunction)
    assert isinstance(second, lx.DiagonalLinearOperator)
    identity = jnp.eye(5, dtype=_float())
    columns = jax.vmap(result.mv, out_axes=1)(identity)
    assert jnp.allclose(columns, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "build",
    [
        lambda: gaussx_linalg.KroneckerSum(
            random_pd_operator(jr.key(0), 2), random_pd_operator(jr.key(1), 3)
        ),
        lambda: gaussx_linalg.Kronecker(
            random_pd_operator(jr.key(0), 2), random_pd_operator(jr.key(1), 3)
        ),
        lambda: gaussx_linalg.circulant(
            jnp.array([3.0, 1.0, 0.5, 0.5, 1.0], dtype=_float()), symmetric=True
        ),
    ],
    ids=["kronecker_sum", "kronecker", "symmetric_circulant"],
)
def test_factored_eigenbasis_route(monkeypatch, build):
    operator = build()
    expected = _dense_function(operator.as_matrix(), jnp.exp)
    _never_densify(monkeypatch, type(operator))
    result = gaussx_linalg.matrix_function(jnp.exp, operator)
    assert isinstance(result, gaussx_linalg.SpectralFunction)
    size = operator.in_size()
    columns = jax.vmap(result.mv, out_axes=1)(jnp.eye(size, dtype=_float()))
    assert jnp.allclose(columns, expected, rtol=1e-4, atol=1e-5)


def test_symmetric_tag_survives_unwrapping():
    """A tag asserting symmetry counts for the untagged factors and blocks."""
    dense = _spd(3)
    untagged = lx.MatrixLinearOperator(dense)
    diagonal = lx.DiagonalLinearOperator(jnp.array([0.5, 2.0], dtype=_float()))
    for operator in (
        gaussx_linalg.Kronecker(untagged, diagonal),
        gaussx_linalg.BlockDiag(untagged, diagonal),
    ):
        assert not lx.is_symmetric(operator)
        tagged = lx.TaggedLinearOperator(operator, lx.symmetric_tag)
        result = gaussx_linalg.matrix_function(jnp.exp, tagged)
        expected = _dense_function(operator.as_matrix(), jnp.exp)
        identity = jnp.eye(operator.in_size(), dtype=_float())
        columns = jax.vmap(result.mv, out_axes=1)(identity)
        assert jnp.allclose(columns, expected, rtol=1e-4, atol=1e-5)


def test_tagged_structured_operator_is_unwrapped():
    inner = lx.DiagonalLinearOperator(jnp.array([1.0, 4.0], dtype=_float()))
    tagged = lx.TaggedLinearOperator(inner, lx.positive_semidefinite_tag)
    result = gaussx_linalg.matrix_function(jnp.sqrt, tagged)
    assert isinstance(result, lx.DiagonalLinearOperator)
    assert jnp.allclose(result.diagonal, jnp.array([1.0, 2.0], dtype=_float()))


@pytest.mark.parametrize(
    "operator",
    [
        lx.MatrixLinearOperator(jnp.array([[1.0, 2.0], [0.0, 1.0]])),
        gaussx_linalg.circulant(jnp.array([3.0, 1.0, 0.5, 0.2, 1.0])),
    ],
    ids=["dense", "circulant"],
)
def test_non_symmetric_operator_raises(operator):
    with pytest.raises(ValueError, match="symmetric"):
        gaussx_linalg.matrix_function(jnp.exp, operator)
