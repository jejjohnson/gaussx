<div align="center">

# gaussx

**Every name of gaussx-sketch, gaussx-linalg and gaussx-infer under one import, `import gaussx`.**

📖 [Documentation](https://jejjohnson.github.io/gaussx/) ·
🧭 [Workspace README](https://github.com/jejjohnson/gaussx#readme)

</div>

---

This package holds no code of its own. It depends on the three gaussx packages and re-exports their public names, so `gaussx.solve`, `gaussx.Kronecker`, `gaussx.randomized_svd` and `gaussx.kalman_filter` all work after one import. Its `__all__` is the union of theirs.

| Package | Import name | Holds |
|---|---|---|
| [gaussx-sketch](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-sketch) | `gaussx_sketch` | random sketches, randomized factorisations |
| [gaussx-linalg](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-linalg) | `gaussx_linalg` | operators, primitives, solver strategies |
| [gaussx-infer](https://github.com/jejjohnson/gaussx/tree/main/packages/gaussx-infer) | `gaussx_infer` | Gaussians, GP and state-space recipes, quadrature, ensembles |

A library should depend on the package it uses rather than on this one, so that it does not pull in the rest: a library that needs only the solvers depends on gaussx-linalg. Interactive work and notebooks are where the single import pays off.

## 📥 Install

gaussx is not on PyPI yet; install it from GitHub with Python 3.12 or later, together with the three packages it re-exports:

```bash
pip install \
  "gaussx-sketch @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-sketch" \
  "gaussx-linalg @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-linalg" \
  "gaussx-infer @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx-infer" \
  "gaussx @ git+https://github.com/jejjohnson/gaussx.git#subdirectory=packages/gaussx"
```

The NumPyro distribution classes that older gaussx releases held (`MultivariateNormal`, `MultivariateNormalPrecision`, `MarkovGaussian` and the `LGSSM` family) moved to [pyrox-gauss](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-gauss); asking `gaussx` for one raises an `AttributeError` that says where it went.

## 📄 License

MIT, see [LICENSE](https://github.com/jejjohnson/gaussx/blob/main/LICENSE).
