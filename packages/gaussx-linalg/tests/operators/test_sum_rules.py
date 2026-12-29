"""Structure and tags of a covariance plus noise (gh-1029)."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gaussx_linalg as gx


PSD = lx.positive_semidefinite_tag


def _kernel(n, length=1.5):
    x = jnp.arange(float(n))
    distances = einx.subtract("i, j -> i j", x, x) ** 2
    return lx.MatrixLinearOperator(jnp.exp(-distances / length) + 0.1 * jnp.eye(n), PSD)


def _identity(n):
    return lx.IdentityLinearOperator(jax.eval_shape(lambda: jnp.zeros(n)))


def _low_rank(n):
    factor = jr.normal(jr.key(0), (n, 2))
    return gx.low_rank_plus_diag(jnp.linspace(1.0, 2.0, n), factor)


def _chain(blocks, size=2):
    diagonal = jnp.stack([4.0 * jnp.eye(size) + 0.3] * blocks)
    return gx.BlockTriDiag(diagonal, -0.5 * jnp.ones((blocks - 1, size, size)))


def _sparse(n):
    rows, cols = np.arange(1, n), np.arange(n - 1)
    index = np.arange(n)
    return gx.SparseOperator.from_coo(
        np.concatenate([index, rows]),
        np.concatenate([index, cols]),
        jnp.concatenate([jnp.full(n, 3.0), jnp.full(n - 1, -1.0)]),
        (n, n),
        symmetric=True,
    )


def _diagonal(n):
    return lx.DiagonalLinearOperator(jnp.linspace(0.5, 1.5, n))


SUMS = {
    "kronecker of 3": lambda: (
        gx.Kronecker(_kernel(2), _kernel(3), _kernel(2)) + 0.3 * _identity(12)
    ),
    "scaled kronecker": lambda: (
        2.0 * gx.Kronecker(_kernel(3), _kernel(4)) + 0.3 * _identity(12)
    ),
    "kronecker + jitter": lambda: gx.add_jitter(
        gx.Kronecker(_kernel(2), _kernel(3), _kernel(2)), 0.3
    ),
    "low rank + s I": lambda: _low_rank(12) + 0.3 * _identity(12),
    "scaled low rank + diagonal": lambda: 2.0 * _low_rank(12) + _diagonal(12),
    "chain + diagonal": lambda: _chain(6) + _diagonal(12),
    "diagonal + scaled chain": lambda: _diagonal(12) + 2.0 * _chain(6),
    "chain + block diagonal": lambda: (
        _chain(6) + gx.BlockDiag(*[_kernel(2) for _ in range(6)])
    ),
    "blocks + diagonal": lambda: gx.BlockDiag(_low_rank(5), _kernel(7)) + _diagonal(12),
    "diagonals": lambda: _diagonal(12) + 0.3 * _identity(12) + _diagonal(12),
    "sparse + diagonal": lambda: _sparse(12) + _diagonal(12),
    "toeplitz + s I": lambda: (
        gx.Toeplitz(jnp.exp(-jnp.arange(12.0))) + 0.3 * _identity(12)
    ),
    "kronecker sum + s I": lambda: (
        gx.KroneckerSum(_kernel(3), _kernel(4)) + 0.3 * _identity(12)
    ),
}
# These still need a matrix with N² entries, whose rule is not a sum's.
MATERIALISED = {"sparse + diagonal", "toeplitz + s I", "blocks + diagonal"}


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize("name", SUMS)
def test_equals_the_dense_result(name, tagged):
    A = SUMS[name]()
    A = lx.TaggedLinearOperator(A, PSD) if tagged else A
    b = jnp.linspace(-1.0, 1.0, 12)

    @jax.jit
    def both(b):
        L = gx.cholesky(A)
        return gx.solve(A, b), gx.logdet(A), L.as_matrix()

    x, logdet, L = both(b)
    dense = A.as_matrix()
    assert jnp.allclose(x, jnp.linalg.solve(dense, b), atol=1e-4)
    assert jnp.allclose(logdet, jnp.linalg.slogdet(dense)[1], atol=1e-4)
    assert jnp.allclose(L @ L.T, dense, atol=1e-4)


def _largest_array(jaxpr):
    sizes = [0]
    for eqn in jaxpr.eqns:
        sizes += [getattr(v.aval, "size", 0) for v in eqn.outvars]
        for part in jax.tree.leaves(
            list(eqn.params.values()),
            is_leaf=lambda p: hasattr(p, "eqns") or hasattr(p, "jaxpr"),
        ):
            part = getattr(part, "jaxpr", part)
            if hasattr(part, "eqns"):
                sizes.append(_largest_array(part))
    return max(sizes)


@pytest.mark.parametrize("name", sorted(set(SUMS) - MATERIALISED))
def test_never_forms_the_matrix(name):
    A = SUMS[name]()
    jaxpr = jax.make_jaxpr(lambda b: (gx.solve(A, b), gx.logdet(A)))(jnp.ones(12))
    assert _largest_array(jaxpr.jaxpr) < 12**2


@pytest.mark.parametrize(
    "build",
    [
        lambda s: gx.Kronecker(_kernel(2), _kernel(3), _kernel(2)) + s * _identity(12),
        lambda s: _low_rank(12) + s * _identity(12),
        lambda s: _chain(6) + s * _diagonal(12),
    ],
    ids=["kronecker", "low rank", "chain"],
)
def test_gradient_in_the_noise(build):
    b = jnp.linspace(-1.0, 1.0, 12)

    def loss(s):
        A = build(s)
        return b @ gx.solve(A, b) + gx.logdet(A)

    def dense(s):
        A = build(s).as_matrix()
        return b @ jnp.linalg.solve(A, b) + jnp.linalg.slogdet(A)[1]

    value, slope = jax.jit(jax.value_and_grad(loss))(0.3)
    expected, expected_slope = jax.jit(jax.value_and_grad(dense))(0.3)
    assert jnp.allclose(value, expected, rtol=1e-4)
    assert jnp.allclose(slope, expected_slope, rtol=1e-4)


@pytest.mark.parametrize("scaled", ["matrix", "multiple", "tagged"])
def test_noise_factor_is_the_anchor_however_it_is_written(scaled):
    """gh-647: whitening by the ill-conditioned K ⊗ K lost every float32 digit."""
    x = jnp.linspace(0.0, 1.0, 20, dtype=jnp.float32)
    distances = einx.subtract("i, j -> i j", x, x) ** 2
    K = jnp.exp(-distances / 0.08) + 1e-6 * jnp.eye(20, dtype=jnp.float32)
    K = lx.MatrixLinearOperator(K, PSD)
    eye = lx.MatrixLinearOperator(jnp.eye(20, dtype=jnp.float32), PSD)
    noise = {
        "matrix": lx.MatrixLinearOperator(0.01 * eye.matrix, PSD),
        "multiple": 0.01 * eye,
        "tagged": lx.TaggedLinearOperator(0.01 * eye, PSD),
    }[scaled]
    A = gx.SumOfKroneckers(gx.Kronecker(K, K), gx.Kronecker(noise, eye))
    dense = np.kron(np.float64(K.matrix), np.float64(K.matrix)) + 0.01 * np.eye(400)
    assert abs(float(gx.logdet(A)) - np.linalg.slogdet(dense)[1]) < 0.05


def test_cg_accepts_a_sum_whose_sign_is_known():
    K, eye = _kernel(8), _identity(8)
    b = jnp.ones(8)
    for A in (K + 0.1 * eye, 2.0 * K, gx.add_jitter(K, 0.1), -(-1.0 * K)):
        x = gx.CGSolver().solve(A, b)
        assert jnp.allclose(A.mv(x), b, atol=1e-2)


def test_a_traced_scalar_gets_no_tag_by_itself():
    K, eye = _kernel(8), _identity(8)

    def by_hand(s):
        return gx.CGSolver().solve(K + s * eye, jnp.ones(8))

    def promised(s):
        return gx.CGSolver().solve(gx.add_jitter(K, s), jnp.ones(8))

    with pytest.raises(ValueError, match="definite"):
        jax.jit(by_hand)(0.1)
    assert jnp.allclose(jax.jit(promised)(0.1), by_hand(0.1), atol=1e-2)


def test_a_negative_shift_is_not_tagged():
    K, eye = _kernel(8), _identity(8)
    with pytest.raises(ValueError, match="definite"):
        gx.CGSolver().solve(K - 0.1 * eye, jnp.ones(8))
    with pytest.raises(ValueError, match="jitter"):
        gx.add_jitter(K, -0.1)


def test_jitter_per_entry():
    K = _kernel(4)
    jitter = jnp.array([0.0, 1.0, 2.0, 3.0])
    A = gx.add_jitter(K, jitter)
    assert jnp.allclose(A.as_matrix(), K.as_matrix() + jnp.diag(jitter))
    assert lx.is_positive_semidefinite(A)


def test_non_symmetric_blocks_are_not_folded_into_a_symmetric_chain():
    blocks = [lx.MatrixLinearOperator(jnp.array([[1.0, 0.5], [0.0, 1.0]]))] * 3
    A, b = _chain(3) + gx.BlockDiag(*blocks), jnp.arange(6.0)
    expected = jnp.linalg.solve(A.as_matrix(), b)
    assert jnp.allclose(eqx.filter_jit(gx.solve)(A, b), expected, atol=1e-5)


# -- sums whose folded form has no valid factorisation --


def _zero_base():
    factor = jr.normal(jr.key(0), (6, 6))
    return gx.LowRankUpdate(lx.DiagonalLinearOperator(jnp.zeros(6)), factor)


HARD = {
    "indefinite chain": lambda: _chain(3) - 1.0 * _identity(6) + -3.0 * _identity(6),
    "negated chain": lambda: -_chain(3) + 0.1 * _identity(6),
    "chain - blocks": lambda: (
        _chain(3) + gx.BlockDiag(*[-9.0 * _kernel(2) for _ in range(3)])
    ),
    "chain in a block": lambda: (
        gx.BlockDiag(_chain(2), _kernel(2)) + (-9.0) * _identity(6)
    ),
    "singular low-rank base": lambda: (
        _zero_base()
        + lx.DiagonalLinearOperator(jnp.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]))
    ),
    "singular scaled anchor": lambda: (
        gx.Kronecker(_kernel(2), _kernel(3))
        + 0.5 * gx.Kronecker(lx.MatrixLinearOperator(jnp.ones((2, 2)), PSD), _kernel(3))
    ),
    "two negatives": lambda: (
        gx.Kronecker(_kernel(2), _kernel(3))
        + gx.Kronecker(
            -1.0 * lx.DiagonalLinearOperator(jnp.array([-1.0, -2.0])), _kernel(3)
        )
    ),
}


# A traced zero, singular factor or sign cannot be seen: the answer is right or nan.
SAYS_NAN_WHEN_TRACED = {
    "negated chain",
    "singular low-rank base",
    "singular scaled anchor",
}


@pytest.mark.parametrize("name", HARD)
def test_a_sum_without_a_valid_fold_stays_right(name):
    A, b = HARD[name](), jnp.linspace(-1.0, 1.0, 6)
    dense = A.as_matrix()

    @eqx.filter_jit
    def traced(A):
        return gx.solve(A, b), gx.logdet(A)

    for x, logdet in ((gx.solve(A, b), gx.logdet(A)), traced(A)):
        if name in SAYS_NAN_WHEN_TRACED and not jnp.all(jnp.isfinite(x)):
            continue
        assert jnp.allclose(x, jnp.linalg.solve(dense, b), atol=1e-3)
        assert jnp.allclose(logdet, jnp.linalg.slogdet(dense)[1], atol=1e-3)


def test_jitter_keeps_a_chain_for_a_traced_variance():
    chain = _chain(6)

    def loss(s):
        A = gx.add_jitter(chain, s)
        return gx.logdet(A) + jnp.sum(gx.solve(A, jnp.ones(12)))

    jaxpr = jax.make_jaxpr(loss)(0.1)
    assert _largest_array(jaxpr.jaxpr) < 12**2
    dense = chain.as_matrix() + 0.1 * jnp.eye(12)
    expected = jnp.linalg.slogdet(dense)[1] + jnp.sum(jnp.linalg.inv(dense))
    assert jnp.allclose(jax.jit(loss)(0.1), expected, rtol=1e-5)


def test_an_explicit_lineax_solver_keeps_the_tag():
    toeplitz = gx.Toeplitz(jnp.array([4.0, 1.0, 0.5]), tags=PSD)
    A, b = gx.add_jitter(toeplitz, 0.1), jnp.ones(3)
    x = gx.solve(A, b, solver=lx.CG(rtol=1e-6, atol=1e-6))
    assert jnp.allclose(A.mv(x), b, atol=1e-4)


def test_a_float64_scale_keeps_float32_gradients():
    K = lx.MatrixLinearOperator(_kernel(3).matrix.astype(jnp.float32), PSD)
    eye = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((9,), jnp.float32))
    b = jnp.ones(9, jnp.float32)

    def loss(s):
        return jnp.sum(gx.solve(s * gx.Kronecker(K, K) + eye, b))

    s = jnp.asarray(0.5)  # float64 in the x64 lane
    assert gx.solve(s * gx.Kronecker(K, K) + eye, b).dtype == jnp.float32
    assert jnp.isfinite(jax.grad(loss)(s))


def test_a_sum_on_a_pytree_space_is_left_alone():
    structure = {"a": jax.ShapeDtypeStruct((2,), jnp.float32)}
    eye = lx.IdentityLinearOperator(structure)
    assert jnp.allclose(gx.logdet(eye + 2.0 * eye), 2 * jnp.log(3.0))
