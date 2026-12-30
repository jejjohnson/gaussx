# Changelog

## [0.10.2](https://github.com/jejjohnson/gaussx/compare/gaussx-sketch-v0.10.1...gaussx-sketch-v0.10.2) (2026-12-30)


### Features

* **strategies:** preconditioners picked by AutoSolver, for grids with uneven noise, for lineax solvers and per block ([#1077](https://github.com/jejjohnson/gaussx/issues/1077)) ([d3afdcd](https://github.com/jejjohnson/gaussx/commit/d3afdcdd1279b81d87d3ceb703d1a366da44f3e5))

## [0.10.1](https://github.com/jejjohnson/gaussx/compare/gaussx-sketch-v0.10.0...gaussx-sketch-v0.10.1) (2026-12-26)


### Bug Fixes

* **preconditioners:** bound the memory of the gradient of a score ([#1009](https://github.com/jejjohnson/gaussx/issues/1009)) ([837a92d](https://github.com/jejjohnson/gaussx/commit/837a92def78c9118bb589a7b521a272ac1bebad6)), refs [#1007](https://github.com/jejjohnson/gaussx/issues/1007) [#1008](https://github.com/jejjohnson/gaussx/issues/1008)

## [0.10.0](https://github.com/jejjohnson/gaussx/compare/gaussx-sketch-v0.9.0...gaussx-sketch-v0.10.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* private module paths change (gaussx._operators is now gaussx_linalg._operators, and so on), release tags carry the package name, and an install from git names one package per URL with #subdirectory=packages/<name>.

### Build System

* gaussx becomes a uv workspace of gaussx-sketch, gaussx-linalg and gaussx-infer ([#938](https://github.com/jejjohnson/gaussx/issues/938)) ([6a74dee](https://github.com/jejjohnson/gaussx/commit/6a74deee55c88bf62c792d3584d14bc8f05c6f7a)), closes [#927](https://github.com/jejjohnson/gaussx/issues/927)
