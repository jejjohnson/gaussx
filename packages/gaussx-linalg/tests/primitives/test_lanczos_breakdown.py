"""Lanczos eigenpairs near full rank, where the Krylov space breaks down (gh-649)."""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg import eig, eigh_generalized, eigvals
from gaussx_linalg._einx import reduce
from gaussx_linalg._primitives._lanczos import lanczos_projection


def _path_laplacian(size: int) -> jax.Array:
    """Path-graph Laplacian, eigenvalues 2 − 2 cos(π k / size)."""
    degrees = jnp.full((size,), 2.0).at[0].set(1.0).at[-1].set(1.0)
    return jnp.diag(degrees) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)


def _grid_laplacian(side: int) -> jax.Array:
    """side × side grid Laplacian: many repeated eigenvalues."""
    path = _path_laplacian(side)
    identity = jnp.eye(side)
    return jnp.kron(path, identity) + jnp.kron(identity, path)


def _tolerance(matrix: jax.Array) -> float:
    eps = float(jnp.finfo(matrix.dtype).eps)
    return 100 * eps * float(jnp.linalg.norm(matrix, 2))


def _residuals(matrix, eigenvalues, eigenvectors):
    residual = matrix @ eigenvectors - eigenvectors * eigenvalues
    # ‖A u_j − θ_j u_j‖ per column
    return jnp.sqrt(reduce(residual**2, "n k -> k", "sum"))


@pytest.mark.slow
@pytest.mark.parametrize("side", [6, 9])
def test_full_rank_lanczos_is_exact_on_a_grid(side):
    """Depth N on a grid, whose start vector's Krylov space is invariant early."""
    matrix = _grid_laplacian(side)
    size = side * side
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    eigenvalues, eigenvectors = eig(operator, rank=size, key=jr.key(0))
    assert eigenvectors.shape == (size, size)
    assert float(_residuals(matrix, eigenvalues, eigenvectors).max()) < _tolerance(
        matrix
    )
    reference = jnp.linalg.eigvalsh(matrix)
    assert jnp.allclose(jnp.sort(eigenvalues), reference, atol=_tolerance(matrix))
    gram = eigenvectors.T @ eigenvectors
    assert jnp.allclose(gram, jnp.eye(size), atol=_tolerance(matrix))


@pytest.mark.slow
@pytest.mark.parametrize("offset", [0, 1, 5])
def test_near_full_rank_ritz_values_lie_in_the_spectrum(offset):
    """rank N − offset: every Ritz value within the spectrum's range, no blow-up."""
    matrix = _grid_laplacian(8)
    size = matrix.shape[0]
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    values = eigvals(operator, rank=size - offset, key=jr.key(3))
    reference = jnp.linalg.eigvalsh(matrix)
    slack = _tolerance(matrix)
    assert bool(jnp.all(values >= reference[0] - slack))
    assert bool(jnp.all(values <= reference[-1] + slack))


def test_basis_stays_orthonormal_through_breakdowns():
    """Q stays orthonormal and T = Qᵀ A Q after the Krylov space is exhausted."""
    matrix = _grid_laplacian(7)
    size = matrix.shape[0]
    start = jr.normal(jr.key(1), (size,), dtype=matrix.dtype)
    basis, projection, _ = lanczos_projection(
        lambda vector: matrix @ vector, start, size, jr.key(2)
    )
    tolerance = _tolerance(matrix)
    assert jnp.allclose(basis.T @ basis, jnp.eye(size), atol=tolerance)
    assert jnp.allclose(projection, basis.T @ matrix @ basis, atol=tolerance)


def test_generalized_diagonal_full_rank_is_exact():
    """eigh_generalized with a diagonal B shares the Lanczos path."""
    matrix = _grid_laplacian(6)
    size = matrix.shape[0]
    weights = jnp.linspace(1.0, 2.0, size, dtype=matrix.dtype)
    A = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    B = lx.DiagonalLinearOperator(weights)
    eigenvalues, eigenvectors = eigh_generalized(
        A, B, rank=size, which="smallest", key=jr.key(0)
    )
    weighted = einx.multiply("n, n k -> n k", weights, eigenvectors)
    residual = matrix @ eigenvectors - weighted * eigenvalues
    assert float(jnp.abs(residual).max()) < 10 * _tolerance(matrix)


@pytest.mark.slow
def test_lanczos_under_jit_matches_eager():
    matrix = _grid_laplacian(5)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    eager = eigvals(operator, rank=25, key=jr.key(0))
    jitted = jax.jit(lambda key: eigvals(operator, rank=25, key=key))(jr.key(0))
    assert jnp.allclose(eager, jitted, atol=_tolerance(matrix))


@pytest.mark.slow
def test_lanczos_eigenvalue_gradient_matches_dense():
    """d θ_max / d s of A(s) = L + s D, against the dense eigenvalue gradient."""
    matrix = _path_laplacian(12)
    direction = jnp.diag(jnp.linspace(0.0, 1.0, 12, dtype=matrix.dtype))

    def largest(scale, partial):
        shifted = matrix + scale * direction
        if partial:
            operator = lx.MatrixLinearOperator(shifted, lx.symmetric_tag)
            return eigvals(operator, rank=12, key=jr.key(0)).max()
        return jnp.linalg.eigvalsh(shifted)[-1]

    scale = jnp.asarray(0.3, dtype=matrix.dtype)
    partial_grad = jax.grad(largest)(scale, True)
    dense_grad = jax.grad(largest)(scale, False)
    assert jnp.allclose(partial_grad, dense_grad, atol=1e-3)


def test_rank_zero_returns_empty_pairs():
    operator = lx.MatrixLinearOperator(jnp.eye(3), lx.symmetric_tag)
    eigenvalues, eigenvectors = eig(operator, rank=0)
    assert eigenvalues.shape == (0,)
    assert eigenvectors.shape == (3, 0)
    assert eigvals(operator, rank=0).shape == (0,)


@pytest.mark.slow
def test_large_shift_is_not_a_breakdown():
    """c I + e₁e₁ᵀ: β is small next to ‖A q‖ but carries e₁, so no restart.

    Two Lanczos steps span {q, e₁} and find the isolated eigenvalue c + 1;
    restarting at β ≈ |q₁| (as a √ε threshold did in float32) loses it.
    """
    size, shift = 100, 10_000.0
    dtype = jnp.result_type(float)
    matrix = shift * jnp.eye(size, dtype=dtype)
    matrix = matrix.at[0, 0].add(1.0)
    operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
    eigenvalues, eigenvectors = eig(operator, rank=2, key=jr.key(0))
    # spacing of the dtype at c, so c + 1 is resolved in float32 too
    spacing = float(jnp.finfo(dtype).eps) * shift
    top = int(jnp.argmax(eigenvalues))
    assert abs(float(eigenvalues[top]) - (shift + 1.0)) <= 100 * spacing
    assert abs(float(eigenvectors[0, top])) > 1 - 1e-3
