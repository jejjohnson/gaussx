# Changelog

## [0.11.0](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.10.0...gaussx-linalg-v0.11.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* **linalg:** fem_matrices and fem_projector are removed. Use kernellib.mesh_fem_matrices and kernellib.mesh_fem_projector for the operators, or functax.geometry.p1_matrices and p1_interpolation for the entries.

### Code Refactoring

* **linalg:** remove fem_matrices and fem_projector ([#945](https://github.com/jejjohnson/gaussx/issues/945)) ([ce07a6e](https://github.com/jejjohnson/gaussx/commit/ce07a6e31b6c62959b42ba18b4dc1eb1e04e8967)), closes [#931](https://github.com/jejjohnson/gaussx/issues/931)

## [0.10.0](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.9.0...gaussx-linalg-v0.10.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* gaussx.mixture_quantile and gaussx.Chandrupatla are removed. Import monotone_inverse and Chandrupatla from gauss_flows_maps.monotone.
* private module paths change (gaussx._operators is now gaussx_linalg._operators, and so on), release tags carry the package name, and an install from git names one package per URL with #subdirectory=packages/<name>.

### Code Refactoring

* remove mixture_quantile and Chandrupatla, which gauss_flows_maps.monotone holds ([#939](https://github.com/jejjohnson/gaussx/issues/939)) ([cc40e54](https://github.com/jejjohnson/gaussx/commit/cc40e5459a4071aae33a16bab260018f95431da4)), closes [#929](https://github.com/jejjohnson/gaussx/issues/929)


### Build System

* gaussx becomes a uv workspace of gaussx-sketch, gaussx-linalg and gaussx-infer ([#938](https://github.com/jejjohnson/gaussx/issues/938)) ([6a74dee](https://github.com/jejjohnson/gaussx/commit/6a74deee55c88bf62c792d3584d14bc8f05c6f7a)), closes [#927](https://github.com/jejjohnson/gaussx/issues/927)
