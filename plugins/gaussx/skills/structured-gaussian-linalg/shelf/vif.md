# Inducing points plus neighbours

Role: ⓪ structure (`role-ladder`, `references/structure.md`).
Unit: structures and primitives.

Open this when a covariance has a large scale and a small one, or when a map has to cross gaps that are wide compared to the distance between the readings.
Inducing inputs explain the large scale, and a Vecchia approximation with a few neighbours takes what they leave (Gyger, Furrer & Sigrist, 2026).

## Names

| Name | What it is |
|---|---|
| `vif_neighbors(kernel, X, Z, *, num_neighbors, nugget=0.0, new_inputs=None, jitter=None, chunk_size=256)` | For each point the `k` earlier points most correlated with it in the remainder. With `new_inputs`, the `k` points for each new place. |
| `vif_factors(kernel, X, Z, neighbors, *, nugget=0.0, jitter=None, chunk_size=1024)` | The factors of `Σ̃ = U Uᵀ + R̃`, a `VIFFactors`. |
| `VIFFactors` | Holds `features` (`U`), `weights`, `variances`, `neighbors` and `capacitance`, with `solve(b)`, `logdet()` and `coefficients(y)`. |
| `vif_precision(kernel, X, Z, neighbors, *, nugget=0.0, jitter=None, chunk_size=1024)` | `Σ̃⁻¹` as a `LowRankUpdate` of a sparse precision. |
| `vif_covariance(kernel, X, Z, neighbors, *, nugget=0.0, jitter=None, chunk_size=1024)` | `Σ̃` as a `LowRankUpdate`; its products are the expensive direction. |

## Use it

```python
import einx
import jax
import jax.numpy as jnp
import jax.random as jr

import gaussx


def kernel(left, right, reach=1.0):  # a broad part and a short one
    gaps = einx.subtract("a d, b d -> a b d", left, right)
    r = jnp.sqrt(einx.sum("a b [d]", gaps**2) + 1e-12)
    return jnp.exp(-0.5 * (r / reach) ** 2) + 0.1 * jnp.exp(-r / 0.05)


X = jr.uniform(jr.key(0), (300, 2))
y = jnp.sin(4.0 * X[:, 0])
Z = jr.uniform(jr.key(1), (16, 2))
c = gaussx.vif_neighbors(kernel, X, Z, num_neighbors=10, nugget=0.1)


def log_prob(reach):  # differentiate this; the neighbours stay fixed
    k = lambda a, b: kernel(a, b, reach)
    factors = gaussx.vif_factors(k, X, Z, c, nugget=0.1)
    quadratic = y @ factors.solve(y)
    return -0.5 * (quadratic + factors.logdet() + 300 * jnp.log(2.0 * jnp.pi))


S = kernel(X, X) + 0.1 * jnp.eye(300)
exact = -0.5 * (y @ jnp.linalg.solve(S, y) + jnp.linalg.slogdet(2.0 * jnp.pi * S)[1])
assert abs(log_prob(1.0) - exact) < 5.0
assert jnp.isfinite(jax.grad(log_prob)(1.0))

# predict at new places
new = jr.uniform(jr.key(2), (10, 2))
factors = gaussx.vif_factors(kernel, X, Z, c, nugget=0.1)
near = gaussx.vif_neighbors(kernel, X, Z, num_neighbors=10, nugget=0.1, new_inputs=new)
mean, variance = gaussx.vif_predict(kernel, X, Z, factors, y, new, near, nugget=0.1)
assert jnp.allclose(mean, kernel(new, X) @ jnp.linalg.solve(S, y), atol=0.1)
```

## Rules

- Pass the same `kernel`, `Z`, `nugget` and `jitter` to all functions of one model.
- Choose the neighbours once, outside `jit` and `grad`, and again after the settings have moved a lot.
- Few inducing inputs are enough: they only have to carry the large scale. `M = 0` is Vecchia, `k = 0` is FITC.
- The score only looks where the readings are, and there neighbours alone are often as good. Compare maps in the gaps before you decide.

## Goes wrong

- `vif_precision` and `vif_covariance` raise `TypeError` for traced `neighbors`. `vif_factors` does not need them concrete.
- `vif_neighbors` compares every pair, `O(n² (d + M))`.
- An inducing input on top of a reading, with no `nugget`, leaves a variance of only the jitter.

## Next

- Only neighbours, and the order of the points: [vecchia](vecchia.md).
- Low-rank updates in general: [operators](operators.md).
