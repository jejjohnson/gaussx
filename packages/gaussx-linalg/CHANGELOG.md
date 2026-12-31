# Changelog

## [0.11.9](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.8...gaussx-linalg-v0.11.9) (2026-12-31)


### Performance Improvements

* **sparse:** keep the dense rows of fixed effects out of the band ([#1088](https://github.com/jejjohnson/gaussx/issues/1088)) ([1ce2969](https://github.com/jejjohnson/gaussx/commit/1ce2969385d913d27a091797feba03ddb0207165))

## [0.11.8](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.7...gaussx-linalg-v0.11.8) (2026-12-30)


### Features

* **linalg:** add FITCPreconditioner.lazy, built from the columns of each system ([#1085](https://github.com/jejjohnson/gaussx/issues/1085)) ([b9d9ea9](https://github.com/jejjohnson/gaussx/commit/b9d9ea9c4ebfcb35c03133bfd657862425bf3c50))
* **linalg:** add products, powers and stacks of sparse matrices ([#1083](https://github.com/jejjohnson/gaussx/issues/1083)) ([bf67764](https://github.com/jejjohnson/gaussx/commit/bf6776406bda12dec7af8e8ab17b048eea209681))

## [0.11.7](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.6...gaussx-linalg-v0.11.7) (2026-12-30)


### Features

* **operators:** elementwise products, stacks, permutations and an orthonormal tag ([#1070](https://github.com/jejjohnson/gaussx/issues/1070)) ([6cfbcff](https://github.com/jejjohnson/gaussx/commit/6cfbcff53b37669a0998aad91100e2b592f46285))
* **primitives:** exp(tG)c, nonsymmetric partial eig, matrix-free roots and draws, and gradients of partial pairs ([#1076](https://github.com/jejjohnson/gaussx/issues/1076)) ([60af780](https://github.com/jejjohnson/gaussx/commit/60af78028421639572ca7b04b99f704b2f88cb1b))
* solve long Toeplitz systems without a dense matrix, and bound the evidence from an unfinished CG solve ([#1079](https://github.com/jejjohnson/gaussx/issues/1079)) ([358cdf0](https://github.com/jejjohnson/gaussx/commit/358cdf0bf40a0bb54a344dfa6e98a66acc1bf384))
* **strategies:** preconditioners picked by AutoSolver, for grids with uneven noise, for lineax solvers and per block ([#1077](https://github.com/jejjohnson/gaussx/issues/1077)) ([d3afdcd](https://github.com/jejjohnson/gaussx/commit/d3afdcdd1279b81d87d3ceb703d1a366da44f3e5))

## [0.11.6](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.5...gaussx-linalg-v0.11.6) (2026-12-29)


### Features

* **operators:** keep structure and tag when noise is added ([#1067](https://github.com/jejjohnson/gaussx/issues/1067)) ([9d3222e](https://github.com/jejjohnson/gaussx/commit/9d3222e2be2623620028852a6976dfd3083fad0a))
* **strategies:** relative stopping, first guesses and looser probes ([#1058](https://github.com/jejjohnson/gaussx/issues/1058)) ([e05f2f6](https://github.com/jejjohnson/gaussx/commit/e05f2f6c1449a2fae8fc9b40e6a7dd7d0222a3fa))


### Bug Fixes

* **primitives:** converged partial svd, tags in logdet, tridiagonal elimination ([#1062](https://github.com/jejjohnson/gaussx/issues/1062)) ([67470e0](https://github.com/jejjohnson/gaussx/commit/67470e023d039d3f6cb39b5a09c63afba70fa783))

## [0.11.5](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.4...gaussx-linalg-v0.11.5) (2026-12-29)


### Features

* **gp:** posterior covariance, leave-block-out, and growing factors and caches ([#1055](https://github.com/jejjohnson/gaussx/issues/1055)) ([73d9c51](https://github.com/jejjohnson/gaussx/commit/73d9c51c6ff0b4c05430f5da1b14948ccefe288d))

## [0.11.4](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.3...gaussx-linalg-v0.11.4) (2026-12-28)


### Bug Fixes

* **linalg:** keep the digits of close points far from zero in stable_squared_distances ([#1026](https://github.com/jejjohnson/gaussx/issues/1026)) ([8db4e71](https://github.com/jejjohnson/gaussx/commit/8db4e71eb8158481eddfa39f156bceeb4d7f22f6))

## [0.11.3](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.2...gaussx-linalg-v0.11.3) (2026-12-26)


### Features

* **linalg:** add the vecchia approximation ([#1013](https://github.com/jejjohnson/gaussx/issues/1013)) ([be00e35](https://github.com/jejjohnson/gaussx/commit/be00e35c5033c88066f1e2bccbc2f2aefaef3b9b))
* **linalg:** add vecchia with inducing points ([#1015](https://github.com/jejjohnson/gaussx/issues/1015)) ([4f46f27](https://github.com/jejjohnson/gaussx/commit/4f46f276fbbf0b3a31184dcd33d48b87f16512a1))


### Bug Fixes

* **preconditioners:** bound the memory of the gradient of a score ([#1009](https://github.com/jejjohnson/gaussx/issues/1009)) ([837a92d](https://github.com/jejjohnson/gaussx/commit/837a92def78c9118bb589a7b521a272ac1bebad6)), refs [#1007](https://github.com/jejjohnson/gaussx/issues/1007) [#1008](https://github.com/jejjohnson/gaussx/issues/1008)

## [0.11.2](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.1...gaussx-linalg-v0.11.2) (2026-12-25)


### Features

* **solvers:** add stochastic dual descent and let submatrix take new operators ([#1000](https://github.com/jejjohnson/gaussx/issues/1000)) ([406dc3d](https://github.com/jejjohnson/gaussx/commit/406dc3d74cd19952737fc8168d6f24b290bb747b))


### Performance Improvements

* **linalg:** read the diagonal of a masked product off its factors ([#999](https://github.com/jejjohnson/gaussx/issues/999)) ([6cb8b03](https://github.com/jejjohnson/gaussx/commit/6cb8b03515b7fa8302ad0fc2569754cb92a16cf7))

## [0.11.1](https://github.com/jejjohnson/gaussx/compare/gaussx-linalg-v0.11.0...gaussx-linalg-v0.11.1) (2026-12-11)


### Features

* **linalg:** diag_inv, diag and trace estimates with a standard error ([#963](https://github.com/jejjohnson/gaussx/issues/963)) ([36ed257](https://github.com/jejjohnson/gaussx/commit/36ed2576b40274ae985240bb1c30a890d6136367))
* **linalg:** eig finds the smallest pairs, oversamples and reports convergence ([#961](https://github.com/jejjohnson/gaussx/issues/961)) ([6101fdd](https://github.com/jejjohnson/gaussx/commit/6101fddbdf3fbac7a3aeb3eac7568f7ccc3211f9))
* **linalg:** hessian_operator, a matrix-free Hessian of a scalar function ([#962](https://github.com/jejjohnson/gaussx/issues/962)) ([26d936b](https://github.com/jejjohnson/gaussx/commit/26d936b69fd251bc067d84a6e9597854196cd7d4))
* **linalg:** matrix_function and KrylovFunction for f(A) of a symmetric operator ([#964](https://github.com/jejjohnson/gaussx/issues/964)) ([3936379](https://github.com/jejjohnson/gaussx/commit/39363791b1f20dc3d341372276275702740f37b4))


### Bug Fixes

* **linalg:** eig survives a Lanczos breakdown near full rank ([#959](https://github.com/jejjohnson/gaussx/issues/959)) ([29d6738](https://github.com/jejjohnson/gaussx/commit/29d673801a1a8ca88351c8defbc74bd20ddc5917))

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
