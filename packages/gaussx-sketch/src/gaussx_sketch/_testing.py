"""Test helpers that need no operator: tolerances, PRNG key streams and random matrices.

Private, like `gaussx_linalg._testing`, which re-exports every name here: this
module is not part of the public API and its helpers may change without a
deprecation cycle.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Float


_DEFAULT_TOLERANCES = {
    # (rtol, atol). float64 keeps the historical defaults; float32 allows
    # ~100 eps of relative and absolute round-off, so a float32 matvec
    # compared with a float32 matmul does not fail on entries near zero.
    8: (1e-5, 1e-8),
    4: (1e-4, 1e-5),
    2: (1e-2, 1e-3),
}


def default_tolerances(*trees) -> tuple[float, float]:
    """``(rtol, atol)`` for the lowest-precision float leaf in ``trees``.

    Lets one assertion hold in both the x64 and the no-x64
    (``GAUSSX_TEST_X64=0``) lanes. Trees with no float leaves get the
    float64 defaults.

    Args:
        *trees: The pytrees about to be compared.

    Returns:
        Tuple ``(rtol, atol)`` for the lowest precision among the float leaves.

    Examples:
        The lowest precision wins, and a tree with no float array gets float64's:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> default_tolerances(np.ones(2), jnp.ones(2, dtype=jnp.float32))
        (0.0001, 1e-05)
        >>> default_tolerances({"count": jnp.ones(2, dtype=jnp.int32), "step": 1.0})
        (1e-05, 1e-08)
    """
    # finfo gives the component precision for complex dtypes too.
    sizes = [
        jnp.finfo(leaf.dtype).bits // 8
        for leaf in jax.tree.leaves(trees)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.inexact)
    ]
    lowest_size = min(sizes, default=8)
    return _DEFAULT_TOLERANCES.get(lowest_size, _DEFAULT_TOLERANCES[8])


def tree_allclose(
    x, y, *, rtol: float | None = None, atol: float | None = None
) -> bool | Bool[Array, ""]:
    """PyTree-aware approximate equality check.

        |x − y| ≤ atol + rtol |y|,   on each pair of array leaves

    Wraps ``eqx.tree_equal`` with tolerance support. Matches the
    pattern used in the lineax test suite. ``rtol`` / ``atol`` left as
    ``None`` follow the inputs' precision (see `default_tolerances`).

    Args:
        x: First pytree.
        y: Second pytree, the reference for the relative tolerance.
        rtol: Relative tolerance, or ``None`` to follow the inputs' precision.
        atol: Absolute tolerance, or ``None`` to follow the inputs' precision.

    Returns:
        ``True`` or ``False`` when a tree structure, leaf type, shape or dtype
        decides it, otherwise a boolean array, traceable under ``jit``.

    Examples:
        >>> import jax.numpy as jnp
        >>> x = jnp.array([1.0, 2.0])
        >>> bool(tree_allclose({"a": x}, {"a": x}))
        True
        >>> bool(tree_allclose(x, x + 1.0))
        False
        >>> bool(tree_allclose(x, x + 1.0, atol=2.0))
        True
    """
    default_rtol, default_atol = default_tolerances(x, y)
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol
    return eqx.tree_equal(x, y, typematch=True, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Random operator generators
# ---------------------------------------------------------------------------


def _resolve_dtype(dtype):
    """``None`` means the active default float: float64 with x64, else float32.

    Following the active default (rather than hard float64) lets the same
    test run in the x64 and the no-x64 lanes.

    Args:
        dtype: A dtype, or ``None`` for the active default float.

    Returns:
        The dtype to build with.
    """
    return jnp.result_type(float) if dtype is None else dtype


def key_sequence(seed: int = 0) -> Callable[[], jax.Array]:
    """A fixed stream of PRNG keys: each call returns the next one.

        kᵢ = fold_in(k₀, i),   i = 0, 1, …

    ``nextkey = key_sequence(0)`` replaces the per-test ``getkey`` fixture
    where the randomness is incidental, so the drawn model is the same for
    every run, independent of the test's name and of ``EQX_GETKEY_SEED``.

    Args:
        seed: Integer seed of the base key k₀.

    Returns:
        A function of no arguments that returns the next key on each call.

    Examples:
        The same seed gives the same stream, and each call moves it on:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> first, second = key_sequence(0), key_sequence(0)
        >>> key = first()
        >>> bool(jnp.all(jr.key_data(key) == jr.key_data(second())))
        True
        >>> bool(jnp.all(jr.key_data(key) == jr.key_data(first())))
        False
    """
    base = jr.key(seed)
    counter = itertools.count()
    return lambda: jr.fold_in(base, next(counter))


def random_pd_matrix(
    key: jax.Array,
    n: int,
    *,
    dtype=None,
    jitter: float = 0.1,
) -> Float[Array, "n n"]:
    """A random positive-definite matrix A from a standard-normal factor.

        A = W Wᵀ + β I,   [W]_ij ~ 𝒩(0, 1)

    ``jitter`` sets the conditioning, and so what a given tolerance means:
    say it explicitly when a test's tolerance was chosen for it.

    Args:
        key: PRNG key for W.
        n: Size of A.
        dtype: Dtype of A; ``None`` is the active default float.
        jitter: Diagonal loading β.

    Returns:
        The dense matrix A.

    Examples:
        A positive-definite draw, and the empty matrix at n = 0:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> matrix = random_pd_matrix(jr.key(0), 3, dtype=jnp.float32)
        >>> matrix.shape, matrix.dtype.name
        ((3, 3), 'float32')
        >>> bool(jnp.all(jnp.linalg.eigvalsh(matrix) > 0))
        True
        >>> random_pd_matrix(jr.key(0), 0).shape
        (0, 0)
    """
    dtype = _resolve_dtype(dtype)
    factor = jr.normal(key, (n, n), dtype=dtype)
    # W Wᵀ, with @ and .T because einx rejects the zero-length axes of n = 0
    outer = factor @ factor.T
    # β I
    loading = jitter * jnp.eye(n, dtype=dtype)
    # A = W Wᵀ + β I
    matrix = outer + loading
    return matrix
