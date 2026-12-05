"""Tests for `DiagonalizedOperator`, `circulant` and diagonalised Kronecker sums.

Covers gh-261 (DiagonalizedOperator), gh-262 (Circulant) and the operator-level
part of gh-263 (Kronecker sums of non-symmetric diagonalisable factors).

Every reference is a dense materialisation of the same operator; inputs come
from pinned keys (the randomness is incidental), so tolerances are round-off
bounds for small well-conditioned systems.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
import scipy.linalg

import gaussx_linalg
from gaussx_linalg import DiagonalizedOperator


# ---------------------------------------------------------------------------
# Fixtures: a periodic (FFT) and a Dirichlet (DST-I) Laplacian
# ---------------------------------------------------------------------------


def _fd_symbol(n: int) -> jnp.ndarray:
    """Eigenvalues of the periodic second difference, numpy.fft order."""
    return 2.0 * jnp.cos(2.0 * jnp.pi * jnp.fft.fftfreq(n)) - 2.0


class _Apply:
    """Identity-hashed ``x ↦ M x`` (a stand-in for a DST routine)."""

    def __init__(self, m):
        self.m = m

    def __call__(self, x):
        return self.m @ x


def _dst1_laplacian(n: int) -> DiagonalizedOperator:
    """Dirichlet second difference via the orthonormal (symmetric) DST-I."""
    j = np.arange(1, n + 1)
    S = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
    lam = 2.0 * np.cos(np.pi * j / (n + 1)) - 2.0
    dst = _Apply(jnp.asarray(S))
    return DiagonalizedOperator(lam, dst, dst, (n,), normal=True)


def _dense_second_difference(n: int, periodic: bool) -> np.ndarray:
    A = -2.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    if periodic:
        A[0, -1] = A[-1, 0] = 1.0
    return A


@pytest.fixture
def periodic_2d():
    """16×16 periodic five-point Laplacian as a block circulant."""
    sym = _fd_symbol(16)[:, None] + _fd_symbol(16)[None, :]
    return gaussx_linalg.circulant_from_symbol(sym)


@pytest.fixture
def periodic_2d_dense():
    A1 = _dense_second_difference(16, periodic=True)
    return jnp.asarray(np.kron(A1, np.eye(16)) + np.kron(np.eye(16), A1))


# ---------------------------------------------------------------------------
# DiagonalizedOperator basics
# ---------------------------------------------------------------------------


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_circulant_symbol_matches_dense_laplacian(periodic_2d, periodic_2d_dense):
    assert jnp.allclose(periodic_2d.as_matrix(), periodic_2d_dense, atol=1e-12)
    assert lx.is_symmetric(periodic_2d)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_dst_operator_matches_dense_laplacian():
    op = _dst1_laplacian(16)
    dense = _dense_second_difference(16, periodic=False)
    assert jnp.allclose(op.as_matrix(), dense, atol=1e-12)


def test_eigenvalue_size_mismatch_raises():
    with pytest.raises(ValueError, match="eigenvalues"):
        DiagonalizedOperator(jnp.ones(5), lambda x: x, lambda x: x, (4,))


@pytest.mark.parametrize("lam", [0.5, 2.0])
@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_shift_stays_diagonalised_and_solves(periodic_2d, periodic_2d_dense, lam):
    """gh-261: ``A − λI`` never materialises; solve matches dense."""
    shifted = periodic_2d - lam * lx.IdentityLinearOperator(periodic_2d.in_structure())
    assert isinstance(shifted, DiagonalizedOperator)
    b = jr.normal(jr.key(0), (256,))
    x = gaussx_linalg.solve(shifted, b)
    expected = jnp.linalg.solve(periodic_2d_dense - lam * jnp.eye(256), b)
    assert jnp.allclose(x, expected, atol=1e-12)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_scalar_algebra_stays_closed(periodic_2d):
    identity = lx.IdentityLinearOperator(periodic_2d.in_structure())
    for op in (
        2.0 * periodic_2d,
        periodic_2d * 2.0,
        periodic_2d / 2.0,
        -periodic_2d,
        periodic_2d + identity,
        periodic_2d - identity,
        periodic_2d + periodic_2d,
        periodic_2d - 3.0 * periodic_2d,
    ):
        assert isinstance(op, DiagonalizedOperator)
    assert jnp.allclose(
        (periodic_2d - 3.0 * periodic_2d).as_matrix(),
        -2.0 * periodic_2d.as_matrix(),
        atol=1e-12,
    )


def test_shift_drops_definiteness_tags():
    """A PSD tag must not survive ``A − λI`` or ``−A``."""
    op = gaussx_linalg.circulant(
        jnp.array([2.0, -1.0, 0.0, -1.0]),
        symmetric=True,
        tags=lx.positive_semidefinite_tag,
    )
    assert lx.is_positive_semidefinite(op)
    shifted = op - 5.0 * lx.IdentityLinearOperator(op.in_structure())
    assert not lx.is_positive_semidefinite(shifted)
    assert not lx.is_positive_semidefinite(-op)
    assert lx.is_symmetric(shifted)  # symmetry is re-derived


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_singular_solve_is_pseudo_inverse(periodic_2d, periodic_2d_dense):
    """Zero eigenvalue (constant mode) → minimum-norm solution."""
    b = jr.normal(jr.key(1), (256,))
    b = b - b.mean()  # compatible right-hand side
    x = gaussx_linalg.solve(periodic_2d, b)
    assert jnp.allclose(x, jnp.linalg.pinv(periodic_2d_dense) @ b, atol=1e-10)


@pytest.mark.parametrize("lam", [0.3, 1.0])
@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_logdet_inv_trace_match_dense(periodic_2d, periodic_2d_dense, lam):
    op = periodic_2d - lam * lx.IdentityLinearOperator(periodic_2d.in_structure())
    dense = periodic_2d_dense - lam * jnp.eye(256)
    assert jnp.allclose(
        gaussx_linalg.logdet(op), jnp.linalg.slogdet(dense)[1], atol=1e-10
    )
    inv = gaussx_linalg.inv(op)
    assert isinstance(inv, DiagonalizedOperator)
    assert jnp.allclose(inv.as_matrix(), jnp.linalg.inv(dense), atol=1e-12)
    assert jnp.allclose(gaussx_linalg.trace(op), jnp.trace(dense), atol=1e-10)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_sqrt_squares_to_operator():
    """sqrt(−Δ + I): S @ S = A, elementwise √λ, no materialisation."""
    op = -_dst1_laplacian(16) + lx.IdentityLinearOperator(
        jax.ShapeDtypeStruct((16,), jnp.float64)
    )
    S = gaussx_linalg.sqrt(op)
    assert isinstance(S, DiagonalizedOperator)
    assert jnp.allclose(S.as_matrix() @ S.as_matrix(), op.as_matrix(), atol=1e-12)


def test_diag_falls_back_correctly():
    op = _dst1_laplacian(12)
    assert jnp.allclose(gaussx_linalg.diag(op), jnp.diag(op.as_matrix()), atol=1e-12)


def test_inv_quad_logdet_is_exact(periodic_2d, periodic_2d_dense):
    op = -periodic_2d + lx.IdentityLinearOperator(periodic_2d.in_structure())
    dense = -periodic_2d_dense + jnp.eye(256)
    R = jr.normal(jr.key(2), (256, 3))
    inv_quad, ld = gaussx_linalg.inv_quad_logdet(op, R)
    assert jnp.allclose(inv_quad, jnp.sum(R * jnp.linalg.solve(dense, R)), atol=1e-10)
    assert jnp.allclose(ld, jnp.linalg.slogdet(dense)[1], atol=1e-10)


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_transpose_normal_and_via_pair():
    op = gaussx_linalg.circulant(jnp.array([1.0, 2.0, 0.0, 0.0, -1.0]))  # non-symmetric
    assert jnp.allclose(op.T.as_matrix(), op.as_matrix().T, atol=1e-12)
    M = _nonsymmetric(jr.key(3), 6)
    mat_op = DiagonalizedOperator.from_eigen_factorization(
        gaussx_linalg.EigenDecomposition.from_matrix(M)
    )
    assert jnp.allclose(mat_op.as_matrix(), M, atol=1e-12)
    assert jnp.allclose(mat_op.T.as_matrix(), M.T, atol=1e-12)


def test_transpose_without_pair_raises():
    op = DiagonalizedOperator(jnp.ones(3), lambda x: x, lambda x: x, (3,))
    with pytest.raises(NotImplementedError):
        op.transpose()


# ---------------------------------------------------------------------------
# JAX transformations
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_jit_vmap_grad(periodic_2d):
    op = periodic_2d - lx.IdentityLinearOperator(periodic_2d.in_structure())
    B = jr.normal(jr.key(4), (5, 256))

    solve = eqx.filter_jit(lambda o, b: gaussx_linalg.solve(o, b))
    assert jnp.allclose(solve(op, B[0]), gaussx_linalg.solve(op, B[0]), atol=1e-12)
    batched = jax.vmap(lambda b: gaussx_linalg.solve(op, b))(B)
    assert jnp.allclose(batched[2], gaussx_linalg.solve(op, B[2]), atol=1e-12)

    # d/db  ‖A⁻¹ b‖² / 2 = A⁻ᵀ A⁻¹ b
    g = jax.grad(lambda b: 0.5 * jnp.sum(gaussx_linalg.solve(op, b) ** 2))(B[0])
    Ad = op.as_matrix()
    assert jnp.allclose(
        g, jnp.linalg.solve(Ad.T, jnp.linalg.solve(Ad, B[0])), atol=1e-10
    )

    # d/dΛ logdet = 1/Λ
    lam = op.eigenvalues
    g_lam = jax.grad(lambda e: gaussx_linalg.logdet(op.with_eigenvalues(e)))(lam)
    assert jnp.allclose(g_lam, 1.0 / lam, atol=1e-12)


# ---------------------------------------------------------------------------
# Circulant (gh-262)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_circulant_1d_matches_scipy():
    c = jr.normal(jr.key(5), (32,))
    op = gaussx_linalg.circulant(c)
    dense = jnp.asarray(scipy.linalg.circulant(np.asarray(c)))
    assert jnp.allclose(op.as_matrix(), dense, atol=1e-12)
    b = jr.normal(jr.key(6), (32,))
    assert jnp.allclose(
        gaussx_linalg.solve(op, b), jnp.linalg.solve(dense, b), atol=1e-10
    )
    assert jnp.allclose(
        gaussx_linalg.logdet(op), jnp.linalg.slogdet(dense)[1], atol=1e-10
    )
    assert jnp.allclose(gaussx_linalg.trace(op), jnp.trace(dense), atol=1e-12)
    assert jnp.allclose(
        gaussx_linalg.inv(op).as_matrix(), jnp.linalg.inv(dense), atol=1e-10
    )


@pytest.mark.x64_only(reason="dense-reference tolerance below float32 round-off")
def test_circulant_2d_block_circulant():
    c = jnp.zeros((8, 8)).at[0, 0].set(4.0).at[0, 1].set(-1.0).at[1, 0].set(-1.0)
    c = c.at[0, -1].set(-1.0).at[-1, 0].set(-1.0)  # symmetric 5-point kernel
    op = gaussx_linalg.circulant(c, symmetric=True, tags=lx.positive_semidefinite_tag)
    dense = op.as_matrix()
    assert jnp.allclose(dense, dense.T, atol=1e-12)
    assert jnp.allclose(dense[0].reshape(8, 8), c, atol=1e-12)  # first row = kernel
    S = gaussx_linalg.sqrt(op)
    assert jnp.allclose(S.as_matrix() @ S.as_matrix(), dense, atol=1e-10)


# ---------------------------------------------------------------------------
# Kronecker sums of diagonalised factors (gh-263, operator level)
# ---------------------------------------------------------------------------


@pytest.fixture
def no_eigh(monkeypatch):
    """Fail if any dense eigendecomposition runs (the structured path needs none)."""

    def boom(*args, **kwargs):
        raise AssertionError("dense eigendecomposition called")

    monkeypatch.setattr(jnp.linalg, "eigh", boom)
    monkeypatch.setattr(jnp.linalg, "eig", boom)


def _dense_kron_sum(*mats):
    total = 0
    for i, M in enumerate(mats):
        left = np.eye(int(np.prod([m.shape[0] for m in mats[:i]])))
        right = np.eye(int(np.prod([m.shape[0] for m in mats[i + 1 :]])))
        total = total + np.kron(np.kron(left, np.asarray(M)), right)
    return jnp.asarray(total)


@pytest.mark.slow
def test_kronecker_sum_of_diagonalised_solves_without_eigh(no_eigh):
    """Periodic (FFT, complex) × Dirichlet (DST, real) factors."""
    a = gaussx_linalg.circulant_from_symbol(
        _fd_symbol(10)
    ) - 0.7 * lx.IdentityLinearOperator(jax.ShapeDtypeStruct((10,), jnp.float64))
    b = _dst1_laplacian(12)
    ks = gaussx_linalg.KroneckerSum(a, b)
    dense = _dense_kron_sum(a.as_matrix(), b.as_matrix())
    rhs = jr.normal(jr.key(7), (120,))
    assert jnp.allclose(
        gaussx_linalg.solve(ks, rhs), jnp.linalg.solve(dense, rhs), atol=1e-12
    )
    assert jnp.allclose(
        gaussx_linalg.logdet(ks), jnp.linalg.slogdet(dense)[1], atol=1e-10
    )


def test_kronecker_sum_three_factors(no_eigh):
    ops = [_dst1_laplacian(n) for n in (4, 5, 6)]
    ops[0] = ops[0] - 0.5 * lx.IdentityLinearOperator(ops[0].in_structure())
    ks = gaussx_linalg.KroneckerSum(gaussx_linalg.KroneckerSum(ops[0], ops[1]), ops[2])
    dense = _dense_kron_sum(*(o.as_matrix() for o in ops))
    rhs = jr.normal(jr.key(8), (120,))
    assert jnp.allclose(
        gaussx_linalg.solve(ks, rhs), jnp.linalg.solve(dense, rhs), atol=1e-12
    )
    assert isinstance(gaussx_linalg.as_diagonalized(ks), DiagonalizedOperator)


def _nonsymmetric(key, n: int):
    """V diag(λ) V⁻¹ with real negative λ and well-conditioned V."""
    k1, k2 = jr.split(key)
    V = jnp.eye(n) + 0.3 * jr.normal(k1, (n, n)) / jnp.sqrt(n)
    lam = jr.uniform(k2, (n,), minval=-6.0, maxval=-1.0)
    return (V * lam) @ jnp.linalg.inv(V)


@pytest.mark.slow
def test_kronecker_sum_nonsymmetric_factors_with_shift():
    """gh-263: ``solve(KroneckerSum(A − σI, B))`` with non-symmetric factors."""
    A = _nonsymmetric(jr.key(9), 7)
    B = _nonsymmetric(jr.key(10), 6)
    fa = DiagonalizedOperator.from_eigen_factorization(
        gaussx_linalg.EigenDecomposition.from_matrix(A)
    )
    fb = DiagonalizedOperator.from_eigen_factorization(
        gaussx_linalg.EigenDecomposition.from_matrix(B)
    )
    sigma = 1.3
    ks = gaussx_linalg.KroneckerSum(
        fa - sigma * lx.IdentityLinearOperator(fa.in_structure()), fb
    )
    dense = _dense_kron_sum(A - sigma * jnp.eye(7), B)
    rhs = jr.normal(jr.key(11), (42,))
    assert jnp.allclose(
        gaussx_linalg.solve(ks, rhs), jnp.linalg.solve(dense, rhs), atol=1e-10
    )


# ---------------------------------------------------------------------------
# gh-325: a real-output circulant needs a conjugate-even symbol
# ---------------------------------------------------------------------------


def test_non_conjugate_even_symbol_raises():
    with pytest.raises(ValueError, match="not conjugate-even"):
        gaussx_linalg.circulant_from_symbol(jnp.array([2.0, 5.0, 2.0]))


def test_non_conjugate_even_traced_symbol_raises_at_run_time():
    def run(symbol):
        return gaussx_linalg.solve(
            gaussx_linalg.circulant_from_symbol(symbol), jnp.ones(3)
        )

    with pytest.raises(Exception, match="not conjugate-even"):
        jax.block_until_ready(jax.jit(run)(jnp.array([2.0, 5.0, 2.0])))
    good = jnp.array([2.0, 5.0, 5.0])
    assert jnp.allclose(jax.jit(run)(good), run(good), atol=1e-12)


def test_non_conjugate_even_symbol_allowed_without_real_output():
    op = gaussx_linalg.circulant_from_symbol(
        jnp.array([2.0, 5.0, 2.0]), real_output=False
    )
    M = op.as_matrix()
    b = jnp.array([1.0, 2.0, 3.0], dtype=M.dtype)
    assert jnp.allclose(gaussx_linalg.solve(op, b), jnp.linalg.solve(M, b), atol=1e-12)


def _accepted_symbols():
    k1, k2 = jr.split(jr.key(0))
    column = jr.normal(k1, (5, 4))
    complex_even = jnp.fft.fftn(jr.normal(k2, (6,)))  # complex, conjugate-even
    return {
        "fd_1d": _fd_symbol(8) - 1.0,
        "fd_1d_float32": (_fd_symbol(8) - 1.0).astype(jnp.float32),
        "fd_2d": _fd_symbol(6)[:, None] + _fd_symbol(4)[None, :] - 1.0,
        "complex_even": complex_even,
        "circulant_column": jnp.fft.fftn(column),
    }


@pytest.mark.parametrize("name", list(_accepted_symbols()))
def test_every_accepted_symbol_matches_its_matrix(name):
    op = gaussx_linalg.circulant_from_symbol(_accepted_symbols()[name])
    M = op.as_matrix().astype(jnp.float64)
    b = jnp.arange(1.0, M.shape[0] + 1.0)
    tol = 1e-4 if op.eigenvalues.dtype == jnp.float32 else 1e-10
    assert jnp.allclose(gaussx_linalg.solve(op, b), jnp.linalg.solve(M, b), atol=tol)
    assert jnp.allclose(gaussx_linalg.logdet(op), jnp.linalg.slogdet(M)[1], atol=tol)


# ---------------------------------------------------------------------------
# gh-330: complex operators — Aᵀ, not Aᴴ, and no false symmetric tag
# ---------------------------------------------------------------------------


def test_complex_circulant_transpose_is_not_the_adjoint():
    re, im = jr.normal(jr.key(0), (2, 4))
    op = gaussx_linalg.circulant(re + 1j * im)
    M = op.as_matrix()
    assert not jnp.allclose(M.T, M.conj().T)
    assert jnp.allclose(op.T.as_matrix(), M.T, atol=1e-12)
    assert jnp.allclose(op.T.T.as_matrix(), M, atol=1e-12)
    # Transposing twice restores the original transforms (no jit recompile).
    assert op.T.T.forward is op.forward
    assert op.T.forward == gaussx_linalg.circulant(re + 1j * im).T.forward
    b = jnp.arange(1.0, 5.0).astype(M.dtype)
    assert jnp.allclose(
        gaussx_linalg.solve(op.T, b), jnp.linalg.solve(M.T, b), atol=1e-12
    )


def test_complex_output_is_not_tagged_symmetric():
    op = gaussx_linalg.circulant_from_symbol(
        jnp.array([1.0, 2.0, 3.0, 4.0]), real_output=False
    )
    A = op.as_matrix()
    assert jnp.allclose(A, A.conj().T)  # Hermitian ...
    assert not jnp.allclose(A, A.T)  # ... but not symmetric
    assert not lx.is_symmetric(op)
    real = gaussx_linalg.circulant_from_symbol(jnp.array([1.0, 2.0, 3.0, 2.0]))
    assert lx.is_symmetric(real)
    assert jnp.allclose(real.T.as_matrix(), real.as_matrix().T, atol=1e-12)


# ---------------------------------------------------------------------------
# Circulant symmetry is structural, not value-inferred (gh-440)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symmetric", [True, False])
def test_circulant_eager_and_traced_agree(symmetric):
    c = jnp.array([2.0, 0.5, 0.1, 0.5])  # even, real
    eager = gaussx_linalg.circulant(c, symmetric=symmetric)
    traced = jax.jit(lambda c: gaussx_linalg.circulant(c, symmetric=symmetric))(c)
    assert jax.tree_util.tree_structure(eager) == jax.tree_util.tree_structure(traced)
    assert [x.dtype for x in jax.tree.leaves(eager)] == [
        x.dtype for x in jax.tree.leaves(traced)
    ]
    assert lx.is_symmetric(eager) == lx.is_symmetric(traced) == symmetric
    assert jnp.allclose(traced.as_matrix(), eager.as_matrix())


def test_circulant_infers_no_symmetry_from_the_values():
    # An even, real column is symmetric only when the caller says so.
    op = gaussx_linalg.circulant(jnp.array([2.0, 0.5, 0.1, 0.5]))
    assert not lx.is_symmetric(op)
    assert jnp.iscomplexobj(op.eigenvalues)


@pytest.mark.parametrize(
    "column",
    [
        pytest.param(jnp.array([2.0, 0.5, 0.1, 0.3]), id="not_even"),
        pytest.param(jnp.array([2.0, 0.5j, 0.1, -0.5j]), id="complex"),
    ],
)
def test_circulant_symmetric_flag_validates(column):
    with pytest.raises(ValueError, match="symmetric=True"):
        gaussx_linalg.circulant(column, symmetric=True)


def test_circulant_symmetric_flag_accepts_integer_column():
    op = gaussx_linalg.circulant(jnp.array([2, -1, 0, -1]), symmetric=True)
    assert lx.is_symmetric(op)
    assert not jnp.iscomplexobj(op.eigenvalues)
