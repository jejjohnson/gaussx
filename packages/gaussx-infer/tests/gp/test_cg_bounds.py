"""Evidence bounds from an unfinished CG solve (`cg_evidence_bounds`)."""

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jss
import lineax as lx
import pytest

import gaussx_infer
from gaussx_linalg._testing import tree_allclose


NUM_OBS = 40
JITTER = 1e-4


def _kernel(x1, x2, scale=0.3):
    # Matérn-3/2 in one dimension
    distance = jnp.sqrt(3.0) * jnp.abs(x1[:, None] - x2[None]) / scale
    return (1 + distance) * jnp.exp(-distance)


def _inputs(key):
    return jr.uniform(key, (NUM_OBS,), minval=-1.0, maxval=1.0)


def _operator(matrix):
    return lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)


def _by_blocks(x):
    # K v, five rows of K at a time
    def matvec(v):
        rows = x.reshape(-1, 5)
        return jax.lax.map(lambda block: _kernel(block, x) @ v, rows).reshape(-1)

    return lx.FunctionLinearOperator(
        matvec, jax.eval_shape(lambda: x), lx.positive_semidefinite_tag
    )


def _exact(y, x, noise, scale=0.3):
    covariance = _kernel(x, x, scale) + jnp.diag(noise * jnp.ones(y.shape[0]))
    return jss.multivariate_normal.logpdf(y, jnp.zeros_like(y), covariance)


def _bounds(y, x, noise, num_inducing=8, scale=0.3, **options):
    z = x[:num_inducing]
    return gaussx_infer.cg_evidence_bounds(
        y,
        _operator(_kernel(x, x, scale)),
        _kernel(x, z, scale),
        _kernel(z, z, scale),
        noise,
        jitter=JITTER,
        **options,
    )


def _noise(kind, key):
    if kind == "scalar":
        return 0.1
    # one variance per observation, over two decades
    return 10 ** jr.uniform(key, (NUM_OBS,), minval=-2.0, maxval=0.0)


@pytest.mark.parametrize("noise_kind", ["scalar", "per observation"])
@pytest.mark.parametrize("num_inducing", [1, 8, NUM_OBS])
@pytest.mark.parametrize("max_steps", [0, 2, 100])
def test_the_evidence_lies_between_the_bounds(
    getkey, noise_kind, num_inducing, max_steps
):
    """Whatever the solve reached, and from any first guess."""
    x, y = _inputs(getkey()), jr.normal(getkey(), (NUM_OBS,))
    noise = _noise(noise_kind, getkey())
    exact = _exact(y, x, noise)
    guess = jr.normal(getkey(), (NUM_OBS,))
    # rounding of sums of size |log p(y)|
    slack = 100 * jnp.finfo(exact.dtype).eps * (NUM_OBS + jnp.abs(exact))
    for weights in (None, guess):
        bounds = _bounds(
            y, x, noise, num_inducing, max_steps=max_steps, weights=weights
        )
        assert bounds.lower <= exact + slack
        assert exact <= bounds.upper + slack
        assert bounds.num_steps <= max_steps


def test_tighter_than_the_collapsed_bound(getkey):
    x = _inputs(getkey())
    y = jnp.sin(3 * x) + 0.3 * jr.normal(getkey(), (NUM_OBS,))
    z = x[:4]
    collapsed = gaussx_infer.collapsed_elbo(
        y, jnp.ones(NUM_OBS), _kernel(x, z), _kernel(z, z), 0.1, jitter=JITTER
    )
    no_steps = _bounds(y, x, 0.1, 4, max_steps=0).lower
    solved = _bounds(y, x, 0.1, 4).lower
    assert collapsed < no_steps < solved < _exact(y, x, 0.1)


def test_tolerance_bounds_the_loss_to_the_unfinished_solve(getkey):
    x, y = _inputs(getkey()), 3 * jr.normal(getkey(), (NUM_OBS,))
    finished = _bounds(y, x, 0.05, 4, tolerance=1e-3)
    unfinished = _bounds(y, x, 0.05, 4, tolerance=2.0)
    assert 0 < unfinished.num_steps < finished.num_steps
    assert finished.lower - unfinished.lower <= 2.0 + 1e-2


def test_first_guess_saves_steps_and_a_bad_one_is_dropped(getkey):
    x, y = _inputs(getkey()), 3 * jr.normal(getkey(), (NUM_OBS,))
    first = _bounds(y, x, 0.05, 4, tolerance=1e-2)
    assert _bounds(y, x, 0.05, 4, tolerance=1e-2, weights=first.weights).num_steps == 0
    stale = _bounds(y, x, 0.05, 4, tolerance=1e-2, weights=1e3 * first.weights)
    assert stale.num_steps == first.num_steps


def test_gradient_of_the_finished_bound_with_all_inputs_inducing_is_exact(getkey):
    """With Z = X and a finished solve both bounds are the evidence."""
    x, y = _inputs(getkey()), jr.normal(getkey(), (NUM_OBS,))

    def lower(settings):
        return _bounds(y, x, settings[0], NUM_OBS, settings[1], tolerance=1e-6).lower

    settings = jnp.array([0.2, 0.3])
    gradient = jax.jit(jax.grad(lower))(settings)
    expected = jax.grad(lambda s: _exact(y, x, s[0], s[1]))(settings)
    # the jitter moves Q by 1e-4 / 0.2 of the noise
    assert tree_allclose(gradient, expected, rtol=2e-2, atol=1e-2)


def test_gradient_holds_the_weights_fixed(getkey):
    """The gradient is that of the bound at the v it reached."""
    x, y = _inputs(getkey()), jr.normal(getkey(), (NUM_OBS,))
    noise = jnp.asarray(0.1)
    reached = _bounds(y, x, noise, max_steps=2, tolerance=1e-8).weights

    def at_fixed_weights(noise):
        # noise units change with the noise, v̄ = Σ_ε^½ v does not
        weights = reached * jnp.sqrt(0.1) / jnp.sqrt(noise)
        kernel, cross = _kernel(x, x), _kernel(x, x[:8])
        inner = _kernel(x[:8], x[:8]) + JITTER * jnp.eye(8)
        nystrom = cross @ jnp.linalg.solve(inner, cross.T) + noise * jnp.eye(NUM_OBS)
        image = kernel @ weights + noise * weights
        residual = y - image
        quadratic = (
            2 * y @ weights
            - weights @ image
            + residual @ jnp.linalg.solve(nystrom, residual)
        )
        gap = (NUM_OBS * (1 + noise) - jnp.trace(nystrom)) / noise
        logdet = jnp.linalg.slogdet(nystrom)[1] + NUM_OBS * jnp.log1p(gap / NUM_OBS)
        return -0.5 * (quadratic + logdet + NUM_OBS * jnp.log(2 * jnp.pi))

    value, gradient = jax.value_and_grad(
        lambda noise: _bounds(y, x, noise, max_steps=2, tolerance=1e-8).lower
    )(noise)
    expected, expected_gradient = jax.value_and_grad(at_fixed_weights)(noise)
    assert tree_allclose(value, expected, rtol=1e-3)
    assert tree_allclose(gradient, expected_gradient, rtol=1e-2)


def test_vmap_over_observations_matches_a_loop(getkey):
    x, ys = _inputs(getkey()), jr.normal(getkey(), (3, NUM_OBS))
    batched = jax.vmap(lambda y: _bounds(y, x, 0.1))(ys)
    for index, y in enumerate(ys):
        single = _bounds(y, x, 0.1)
        assert tree_allclose(batched.lower[index], single.lower, rtol=1e-4)
        assert batched.num_steps[index] == single.num_steps


def test_the_kernel_matrix_is_never_formed(getkey):
    """`K_xx` is only multiplied with vectors."""
    x, y = _inputs(getkey()), jr.normal(getkey(), (NUM_OBS,))

    def lower(noise):
        return gaussx_infer.cg_evidence_bounds(
            y,
            _by_blocks(x),
            _kernel(x, x[:4]),
            _kernel(x[:4], x[:4]),
            noise,
            K_xx_diag=jnp.ones(NUM_OBS),
            jitter=JITTER,
        ).lower

    assert tree_allclose(lower(0.1), _bounds(y, x, 0.1, 4).lower, rtol=1e-4)
    assert f"[{NUM_OBS},{NUM_OBS}]" not in str(jax.make_jaxpr(jax.grad(lower))(0.1))


def test_noise_of_the_wrong_length_raises(getkey):
    x, y = _inputs(getkey()), jr.normal(getkey(), (NUM_OBS,))
    with pytest.raises(ValueError, match="one variance per observation"):
        _bounds(y, x, jnp.ones(3))
