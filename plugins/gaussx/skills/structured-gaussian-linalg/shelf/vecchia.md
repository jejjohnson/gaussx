# Vecchia approximation

Role: ⓪ structure (`role-ladder`, `references/structure.md`).
Unit: structures and primitives.

Open this when you have scattered points and a covariance function that decays, and too many points for a dense Cholesky.
Each point is regressed on `k` earlier points, so a log-density costs `O(n k³)` and `O(n k)` memory, with no iterative solver.

## Names

| Name | What it is |
|---|---|
| `maximin_ordering(X)` | A coarse-to-fine permutation of the points. Divide `X` by its length scales first. |
| `vecchia_neighbors(kernel, X, *, num_neighbors, nugget=0.0, new_inputs=None, chunk_size=256)` | For each point the `k` earlier points most correlated with it, `-1` in the empty slots. With `new_inputs`, the `k` points closest to each new place. |
| `vecchia_factors(kernel, X, neighbors, *, nugget=0.0, new_inputs=None, jitter=None, chunk_size=1024)` | Regression weights `(n, k)` and leftover variances `(n,)`. With `new_inputs`, the prediction weights and variances. |
| `vecchia_whiten(weights, variances, neighbors, values)` | `z = D^{-1/2} (I − A) x`, so the quadratic form is `z @ z`. |
| `vecchia_unwhiten(weights, variances, neighbors, whitened, *, given=None)` | The inverse: a draw from standard normals. `given` fixes the first values. |
| `vecchia_precision(kernel, X, neighbors, *, nugget=0.0, jitter=None, chunk_size=1024)` | `Λ = (I − A)ᵀ D⁻¹ (I − A)` as a PSD `SparseOperator`. |
| `correlation_distance(covariance, left_variances, right_variances)` | `√(1 − abs(correlation))`, the distance that picks the neighbours. |

## Use it

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr

import gaussx


def kernel(left, right, length_scale=0.3):
    gaps = einx.subtract("a d, b d -> a b d", left, right)
    r = jnp.sqrt(einx.sum("a b [d]", gaps**2) + 1e-12)
    return jnp.exp(-r / length_scale)


X = jr.uniform(jr.key(0), (300, 2))
X = X[gaussx.maximin_ordering(X)]  # reorder the readings with the same permutation
y = jnp.sin(6.0 * X[:, 0])
c = gaussx.vecchia_neighbors(kernel, X, num_neighbors=15, nugget=0.1)


def log_prob(length_scale):  # differentiate this; the neighbours stay fixed
    k = lambda a, b: kernel(a, b, length_scale)
    weights, variances = gaussx.vecchia_factors(k, X, c, nugget=0.1)
    z = gaussx.vecchia_whiten(weights, variances, c, y)
    return -0.5 * (z @ z + jnp.sum(jnp.log(2.0 * jnp.pi * variances)))


S = kernel(X, X) + 0.1 * jnp.eye(300)
exact = -0.5 * (y @ jnp.linalg.solve(S, y) + jnp.linalg.slogdet(2.0 * jnp.pi * S)[1])
assert abs(log_prob(0.3) - exact) < 1.0
assert jnp.isfinite(jax.grad(log_prob)(0.3))

# predict at new places from their own neighbours
new = jr.uniform(jr.key(1), (10, 2))
near = gaussx.vecchia_neighbors(kernel, X, num_neighbors=15, nugget=0.1, new_inputs=new)
weights, variances = gaussx.vecchia_factors(kernel, X, near, nugget=0.1, new_inputs=new)
mean = einx.dot("p k, p k -> p", weights, y[near])  # (10,), noise-free value
```

## Rules

- Order the points with `maximin_ordering` before anything else, and apply the permutation to the readings and a vector `nugget` too. Sorting along a coordinate needs more neighbours for the same accuracy.
- Choose the neighbours once, outside `jit` and `grad`, and again after the kernel's settings have moved a lot. They are integers and carry no gradient.
- Raise `num_neighbors` until the score and the map stop changing; 10 to 30 is common. A smaller `k` can give a higher score than the exact model, so never choose `k` by the score.
- Use `vecchia_factors` with `vecchia_whiten` for a likelihood. Build `vecchia_precision` only when you need `Λ` as an operator: it takes `O(n k²)` memory, and `k = 30` gives about 500 products per point.
- To draw whole maps, order the readings first and the places after them, with a `nugget` of zero at the places, and pass the readings as `given` to `vecchia_unwhiten`.
- The kernel is any Gram callable, stationary or not. The covariance a low-rank approximation leaves over works too; without noise, give it a small `nugget` (1e-10 of the prior variance in float64, 1e-5 in float32), because that difference carries rounding errors.

## Goes wrong

- `vecchia_precision` raises `TypeError` for traced `neighbors`: they fix the sparsity pattern.
- `vecchia_neighbors` evaluates every pair, `O(n²)`. 20,000 points take seconds on a CPU and 100,000 take minutes.
- Points that coincide, with no `nugget`, leave a variance of only the jitter, and huge entries in `Λ`.
- Predictions at new places are independent of one another; use the joint ordering above for an average over places.

## Next

- Factor `Λ` or read marginal variances from it: [sparse](sparse.md), [identities](identities.md).
- A field on a mesh or a raster instead: [gmrf](gmrf.md).
- An exact solve of the full covariance: [solves](solves.md).
