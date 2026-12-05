# Changelog

## [0.10.0](https://github.com/jejjohnson/gaussx/compare/gaussx-sketch-v0.9.0...gaussx-sketch-v0.10.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* private module paths change (gaussx._operators is now gaussx_linalg._operators, and so on), release tags carry the package name, and an install from git names one package per URL with #subdirectory=packages/<name>.

### Build System

* gaussx becomes a uv workspace of gaussx-sketch, gaussx-linalg and gaussx-infer ([#938](https://github.com/jejjohnson/gaussx/issues/938)) ([6a74dee](https://github.com/jejjohnson/gaussx/commit/6a74deee55c88bf62c792d3584d14bc8f05c6f7a)), closes [#927](https://github.com/jejjohnson/gaussx/issues/927)
