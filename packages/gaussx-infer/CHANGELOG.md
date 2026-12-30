# Changelog

## [0.11.8](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.7...gaussx-infer-v0.11.8) (2026-12-30)


### Features

* **operators:** elementwise products, stacks, permutations and an orthonormal tag ([#1070](https://github.com/jejjohnson/gaussx/issues/1070)) ([6cfbcff](https://github.com/jejjohnson/gaussx/commit/6cfbcff53b37669a0998aad91100e2b592f46285))
* **primitives:** exp(tG)c, nonsymmetric partial eig, matrix-free roots and draws, and gradients of partial pairs ([#1076](https://github.com/jejjohnson/gaussx/issues/1076)) ([60af780](https://github.com/jejjohnson/gaussx/commit/60af78028421639572ca7b04b99f704b2f88cb1b))
* solve long Toeplitz systems without a dense matrix, and bound the evidence from an unfinished CG solve ([#1079](https://github.com/jejjohnson/gaussx/issues/1079)) ([358cdf0](https://github.com/jejjohnson/gaussx/commit/358cdf0bf40a0bb54a344dfa6e98a66acc1bf384))

## [0.11.7](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.6...gaussx-infer-v0.11.7) (2026-12-29)


### Features

* **gp:** bound the evidence of a sparse GP from both sides ([#1068](https://github.com/jejjohnson/gaussx/issues/1068)) ([478b4a9](https://github.com/jejjohnson/gaussx/commit/478b4a9ddc1e6ee60f278cd35ee2c983ba73eeb7))
* **operators:** keep structure and tag when noise is added ([#1067](https://github.com/jejjohnson/gaussx/issues/1067)) ([9d3222e](https://github.com/jejjohnson/gaussx/commit/9d3222e2be2623620028852a6976dfd3083fad0a))
* **ssm:** change-point kernels and the response to a known forcing ([#1066](https://github.com/jejjohnson/gaussx/issues/1066)) ([8b55814](https://github.com/jejjohnson/gaussx/commit/8b5581455bc63115d22f4a9c7add7406fd5b6944))
* **strategies:** relative stopping, first guesses and looser probes ([#1058](https://github.com/jejjohnson/gaussx/issues/1058)) ([e05f2f6](https://github.com/jejjohnson/gaussx/commit/e05f2f6c1449a2fae8fc9b40e6a7dd7d0222a3fa))

## [0.11.6](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.5...gaussx-infer-v0.11.6) (2026-12-29)


### Features

* **gp:** posterior covariance, leave-block-out, and growing factors and caches ([#1055](https://github.com/jejjohnson/gaussx/issues/1055)) ([73d9c51](https://github.com/jejjohnson/gaussx/commit/73d9c51c6ff0b4c05430f5da1b14948ccefe288d))

## [0.11.5](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.4...gaussx-infer-v0.11.5) (2026-12-28)


### Features

* **quadrature:** adaptive nodes for tilted moments ([#1024](https://github.com/jejjohnson/gaussx/issues/1024)) ([c45af2a](https://github.com/jejjohnson/gaussx/commit/c45af2a01fa2a312396b10e760cd07ad483dc1f7))
* **quadrature:** second-order taylor rule without the full hessian ([#1022](https://github.com/jejjohnson/gaussx/issues/1022)) ([808ca0d](https://github.com/jejjohnson/gaussx/commit/808ca0d964db1877bd6499e313e458907aa69d21))


### Bug Fixes

* **quadrature:** halve the float32 round-off of adaptive nodes ([#1025](https://github.com/jejjohnson/gaussx/issues/1025)) ([ccb4ddc](https://github.com/jejjohnson/gaussx/commit/ccb4ddc972df4e25ab4b101276f37a155fe01fd4))

## [0.11.4](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.3...gaussx-infer-v0.11.4) (2026-12-26)


### Features

* **gp:** add partial_inverse, a stopped solve whose variance counts what is left ([#1001](https://github.com/jejjohnson/gaussx/issues/1001)) ([3632017](https://github.com/jejjohnson/gaussx/commit/363201721a1c91caf2e4ed0a49e896008ae8273a))
* **gp:** combine the predictions of experts ([#1012](https://github.com/jejjohnson/gaussx/issues/1012)) ([5fd3d11](https://github.com/jejjohnson/gaussx/commit/5fd3d11ceff4ffdd7564fd9343e2e7210130d394))
* **linalg:** add vecchia with inducing points ([#1015](https://github.com/jejjohnson/gaussx/issues/1015)) ([4f46f27](https://github.com/jejjohnson/gaussx/commit/4f46f276fbbf0b3a31184dcd33d48b87f16512a1))
* **solvers:** add stochastic dual descent and let submatrix take new operators ([#1000](https://github.com/jejjohnson/gaussx/issues/1000)) ([406dc3d](https://github.com/jejjohnson/gaussx/commit/406dc3d74cd19952737fc8168d6f24b290bb747b))
* **ssm:** add a bank of Kalman filters over modes ([#1006](https://github.com/jejjohnson/gaussx/issues/1006)) ([29e9b74](https://github.com/jejjohnson/gaussx/commit/29e9b7430869c8ccb0670d1538ca6d55e91def83)), refs [#998](https://github.com/jejjohnson/gaussx/issues/998)
* **ssm:** add RBFSDE, an RBF kernel with a rational spectrum ([#1014](https://github.com/jejjohnson/gaussx/issues/1014)) ([780f736](https://github.com/jejjohnson/gaussx/commit/780f736da1bcba9f52c18e6c6a7fa611bc02d26f))


### Bug Fixes

* **gp:** keep the combined mean of precise experts finite ([#1016](https://github.com/jejjohnson/gaussx/issues/1016)) ([cf823bc](https://github.com/jejjohnson/gaussx/commit/cf823bc9e816b7134a416472be9e2b1027ff024d))

## [0.11.3](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.2...gaussx-infer-v0.11.3) (2026-12-25)


### Features

* **ssm:** smooth observations that are averages over a window ([#996](https://github.com/jejjohnson/gaussx/issues/996)) ([72d713c](https://github.com/jejjohnson/gaussx/commit/72d713c181cb1440bd10e4002fe520eaa4b6931b)), refs [#979](https://github.com/jejjohnson/gaussx/issues/979) [#980](https://github.com/jejjohnson/gaussx/issues/980) [#981](https://github.com/jejjohnson/gaussx/issues/981)

## [0.11.2](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.1...gaussx-infer-v0.11.2) (2026-12-24)


### Features

* **gaussx-infer:** add cramer_rao_bound, the prior-free bound of a linear retrieval ([#990](https://github.com/jejjohnson/gaussx/issues/990)) ([113f289](https://github.com/jejjohnson/gaussx/commit/113f2895048f0e241610ad56e9614f6f05f787c2)), refs [#887](https://github.com/jejjohnson/gaussx/issues/887)

## [0.11.1](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.11.0...gaussx-infer-v0.11.1) (2026-12-05)


### Features

* **gaussians:** condition_linear conditions a gaussian on H x = y as a low-rank update ([#951](https://github.com/jejjohnson/gaussx/issues/951)) ([41b895c](https://github.com/jejjohnson/gaussx/commit/41b895cd09972635aa7a210b8e306ec1895b0716)), closes [#908](https://github.com/jejjohnson/gaussx/issues/908)

## [0.11.0](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.10.0...gaussx-infer-v0.11.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* **infer:** gaspari_cohn, gaussian_taper, soar_taper, localization_matrix, haversine_distance and euclidean_distance are removed. Use kernellib's gaspari_cohn, gaussian_taper, soar_taper and localization_matrix, and geophysix.earth.great_circle_distance.

### Code Refactoring

* **infer:** remove the localisation tapers and the pairwise distances ([#944](https://github.com/jejjohnson/gaussx/issues/944)) ([132ba54](https://github.com/jejjohnson/gaussx/commit/132ba54b5039315602ab96418ecf733db222fce3)), closes [#930](https://github.com/jejjohnson/gaussx/issues/930)

## [0.10.0](https://github.com/jejjohnson/gaussx/compare/gaussx-infer-v0.9.0...gaussx-infer-v0.10.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* gaussx.mixture_quantile and gaussx.Chandrupatla are removed. Import monotone_inverse and Chandrupatla from gauss_flows_maps.monotone.
* private module paths change (gaussx._operators is now gaussx_linalg._operators, and so on), release tags carry the package name, and an install from git names one package per URL with #subdirectory=packages/<name>.

### Code Refactoring

* remove mixture_quantile and Chandrupatla, which gauss_flows_maps.monotone holds ([#939](https://github.com/jejjohnson/gaussx/issues/939)) ([cc40e54](https://github.com/jejjohnson/gaussx/commit/cc40e5459a4071aae33a16bab260018f95431da4)), closes [#929](https://github.com/jejjohnson/gaussx/issues/929)


### Build System

* gaussx becomes a uv workspace of gaussx-sketch, gaussx-linalg and gaussx-infer ([#938](https://github.com/jejjohnson/gaussx/issues/938)) ([6a74dee](https://github.com/jejjohnson/gaussx/commit/6a74deee55c88bf62c792d3584d14bc8f05c6f7a)), closes [#927](https://github.com/jejjohnson/gaussx/issues/927)
