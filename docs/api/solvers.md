# Solvers & Preconditioners

Layer 1.5: strategy objects that encapsulate *how* a solve or logdet is
computed, decoupled from *what* is being solved. Everything that accepts a
`solver=` keyword anywhere in gaussx takes one of these; `None` falls back to
structural dispatch on the operator.

The one exception is the primitive `gaussx.solve(A, b, solver=...)`, whose
`solver=` historically takes a *lineax* solver for its dense fallback (and per
structured factor). Both kinds are accepted in both places: `gaussx.solve`
hands the whole solve to a gaussx strategy, and `linear_solve` wraps a lineax
solver in [`LineaxSolver`](#gaussx.LineaxSolver) (solve only: a distribution
also needs a `logdet`). Anything else raises `TypeError`.

A strategy bundles a `solve` and a `logdet` algorithm. Mix and match with
[`ComposedSolver`](#gaussx.ComposedSolver) — e.g. CG for the solve, stochastic
Lanczos quadrature for the logdet — which is the standard recipe for large
kernel matrices.

## The front door

`linear_solve` is the high-level entry point: it accepts a lineax operator *or*
a bare `(matvec, shape)` pair, normalises negative-definite systems, picks a
sensible iterative solver from the operator's tags, and threads a
preconditioner through. `as_linear_operator` wraps a raw matvec callable into a
tagged `FunctionLinearOperator` for matrix-free workflows.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [linear_solve, as_linear_operator]

### Convergence reports

`linear_solve_with_info` runs the same solve without raising at `max_steps`, and returns a `SolveInfo` with the step count, the explicit residual norm and whether the solve converged, for a model that runs many solves inside a trajectory and must flag a bad one rather than stop.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [linear_solve_with_info, SolveInfo]

### Prescribed values

`solve_with_known_values` solves A x = b when x is prescribed on an index set K (an inhomogeneous Dirichlet boundary, values pinned at interior points): it drops the rows on K, lifts the known values to the right-hand side, and solves A_EE x_E = b_E − A_EK g_K on the rest with any strategy. `CapacitanceSolver` and `MaskedOperator` cover the zero-valued case on a fast base solve.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [solve_with_known_values, lift_known_values]

## Abstract interfaces

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [AbstractSolveStrategy, AbstractLogdetStrategy, AbstractSolverStrategy]

## Direct & iterative solvers

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [DenseSolver, AutoSolver, CGSolver, PreconditionedCGSolver, MINRESSolver, LSMRSolver, BBMMSolver, ComposedSolver, KeyedSolver, LineaxSolver, SparseCholeskySolver]

### Composing the three choices

A model that lets its user pick a solver, a preconditioner and a log-determinant separately builds its strategy with `compose_solver(solver, preconditioner=..., logdet=...)`. The preconditioner is attached to the solve with the strategy's `with_preconditioner` (the rule `linear_solve(preconditioner=...)` also follows), and to the log-determinant when that uses one, as `BBMMSolver`'s shared pass does; `logdet=None` keeps the solver's own. Combinations that would ignore a preconditioner, or give two, raise `ValueError` naming the classes.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [compose_solver]

`BayesCGSolver`, on the [distributions page](distributions.md#bayescg), is CG that also returns a Gaussian over the error of a capped solve; unlike the strategies above it does not raise at `max_steps`.

## Stochastic dual descent

Conjugate gradients reads every row of $\mathbf{A}$ before it changes $\mathbf{x}$ once. Stochastic dual descent ([Lin et al., 2024](https://arxiv.org/abs/2310.20581)) reads a batch of $B$ rows, corrects those $B$ entries of $\mathbf{x}$, and goes on to the next batch, so one pass over $N$ rows makes $N / B$ corrections for about the price of one product $\mathbf{A}\mathbf{v}$. It suits a large, badly conditioned kernel system and a budget of a few tens of products; with a larger budget, or a good preconditioner, conjugate gradients ends ahead.

`StochasticDualDescentSolver` is the strategy, and `stochastic_dual_descent` the function under it, which also returns the residual estimate of every pass. Both read rows with [`submatrix`](primitives.md), so a library with a matrix-free operator registers its class there (`@gaussx.submatrix.register(MyOperator)`).

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [StochasticDualDescentSolver, stochastic_dual_descent, DualDescentResult]

## Multigrid

V-cycles over a level hierarchy the caller builds: gaussx owns the algorithm, a grid library builds the levels from its grid and mask. `MultigridSolver` is CG on the given operator, preconditioned by one V-cycle; `MultigridPreconditioner` is the V-cycle alone, for any CG.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [MultigridSolver, MultigridPreconditioner, MultigridLevel, galerkin_levels, WeightedJacobi, AbstractSmoother]

### Tolerances and float32

The iterative strategies (`CGSolver`, `PreconditionedCGSolver`, `BBMMSolver`,
`MINRESSolver`, `LSMRSolver`) leave their tolerances unset by default and
resolve them from the operator's dtype at solve time: the historical
constants in float64 (`1e-5`; `1e-4` for BBMM; `1e-6` for LSMR) and `1e-3`
in float32. A float32 CG solve cannot reach a relative residual of `1e-5` once
the condition number passes about $10^3$. It runs out of steps, or breaks
down, and returns an iterate worse than zero. Set `rtol`/`atol` explicitly to
override.

`CGSolver`, `PreconditionedCGSolver`, `BBMMSolver` and `AutoSolver` raise when
CG exhausts its step budget. With `throw=False` they return the last iterate
unchecked instead. Use that only where the caller checks the result, because
an unconverged CG iterate can be far from the solution.

### Probe keys and common random numbers

A stochastic log-determinant (SLQ, used by `CGSolver`, `PreconditionedCGSolver`,
`BBMMSolver`, `MINRESSolver`, `LSMRSolver` and a large PSD `AutoSolver`) called
without a `key` draws its probes from `PRNGKey(seed)`, so every call sees the
same probes. These are common random numbers: right for stochastic-gradient
training, where the objective becomes a fixed smooth function of the
parameters, but averaging such estimates reduces no variance, and MCMC then
targets a fixed pseudo-likelihood. Pass `key=` to `gaussian_log_prob`,
`gaussian_entropy` or `kl_standard_normal`. Distribution methods cannot take
one, so wrap their strategy in [`KeyedSolver`](#gaussx.KeyedSolver), whose key
is a PyTree leaf, or change `seed`.

## Sketch-and-precondition least squares

`SketchAndPrecondLSMR` solves tall (optionally ridge-damped) least squares
$\min_{\mathbf{x}} \Vert \mathbf{A}\mathbf{x} - \mathbf{b} \Vert_2^2 + \beta \Vert \mathbf{x} \Vert_2^2$ with $\beta = \mathrm{damp}^2 \ge 0$ and $\mathbf{A} \in \mathbb{R}^{M \times N}$, $M \gg N$, in a number of LSMR
steps that does not grow with $M$ or $\kappa(\mathbf{A})$. A sketch
$\mathbf{S} \in \mathbb{R}^{d \times M}$ ([Sketching](sketching.md)) of $\mathbf{A}$ gives
$[\mathbf{S}\mathbf{A};\ \sqrt{\beta}\mathbf{I}] = \mathbf{Q}\mathbf{R}$, and $\mathbf{R}^{-1}$ is a right preconditioner with

$$
\kappa(\mathbf{A}_\text{aug} \mathbf{R}^{-1}) \le \frac{1+\varepsilon}{1-\varepsilon}
$$

$$
\mathbf{A}_\text{aug} = [\mathbf{A};\ \sqrt{\beta}\mathbf{I}]
$$

when $\mathbf{S}$ is an $\varepsilon$-embedding for $\mathrm{range}(\mathbf{A})$. The
sketch-and-solve estimate $\mathbf{x}_0 = \mathbf{R}^{-1}\mathbf{Q}_{1:d}^\top \mathbf{S}\mathbf{b}$ is the warm start;
`sketch_and_solve` returns it on its own (an $O(\varepsilon)$ approximation).
The dense QR costs $O(dN^2)$, so this targets $N \lesssim 10^4$; for larger
$N$, solve the normal equations with `PreconditionedCGSolver` and a
`NystromPreconditioner` on $\mathbf{A}^\top \mathbf{A}$ with `shift=β`.

```python
# Gauss–Newton step on a (10⁶ pixels × 300 parameters) Jacobian J_op
step = gx.SketchAndPrecondLSMR(damp=1e-3).solve(J_op, -residuals)
```

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [SketchAndPrecondLSMR, sketch_and_solve]

## Logdet strategies

Dense eigendecomposition for exactness; stochastic Lanczos quadrature (SLQ) for
$O(N^2 \cdot \mathrm{rank})$ estimates on large PSD (or symmetric-indefinite)
operators.

`NystromLogdet` (Wenger et al., 2022) is the variance-reduced SLQ for a
covariance-form $\mathbf{K} + \sigma^2 \mathbf{I}$. The log-determinant of the Nyström
preconditioner $\mathbf{P} = \hat{\mathbf{K}} + \sigma^2 \mathbf{I}$ is exact, and SLQ only estimates
$\log \det(\mathbf{P}^{-1/2} (\mathbf{K} + \sigma^2 \mathbf{I}) \mathbf{P}^{-1/2})$, whose operator is close to the
identity, so the probe variance collapses. Use plain `SLQLogdet` for
precision-form GMRF systems.

`SLQLogdet(preconditioner=...)` does the same for any preconditioner that knows $\mathbf{P}$ (`supports_slq()`): $\log \det \mathbf{A} = \log \det \mathbf{P} + \log \det(\mathbf{R}^{-1} \mathbf{A} \mathbf{R}^{-\top})$ with $\mathbf{R}\mathbf{R}^\top = \mathbf{P}$, where $\mathbf{R}$ is the closed-form factor of $\mathbf{P}$'s diagonal or low-rank-plus-diagonal form, so each product costs $O(N k)$ beyond the matvec of $\mathbf{A}$. `compose_solver(CGSolver(), preconditioner=pre, logdet=SLQLogdet())` hands one preconditioner to both, which makes CG plus SLQ a full alternative to BBMM.

`BBMMSolver(preconditioner=...)` takes any preconditioner that knows $\mathbf{P}$ itself (`supports_slq()`): its solve runs CG with $\mathbf{P}^{-1}$, and the shared pass of `inv_quad_logdet` (and `BBMMSolver.logdet`) draws its probes from $\mathcal{N}(\mathbf{0}, \mathbf{P})$ with the preconditioner's `sample` and adds its exact $\log \det \mathbf{P}$, so only $\mathrm{tr} \log(\mathbf{P}^{-1/2} \mathbf{A} \mathbf{P}^{-1/2})$ is estimated. `inv_quad_logdet(..., key=key)` sets the probes of that pass, and a `KeyedSolver` around a `BBMMSolver` takes the pass with its own key. A preconditioner alone does not reduce the variance of the log-determinant's gradient, whose Hutchinson samples $(\mathbf{A}^{-1}\mathbf{z})^\top \partial\mathbf{A}\, \mathbf{P}^{-1}\mathbf{z}$ keep their spread as $\mathbf{P} \to \mathbf{A}$, so the gradient of the shared pass, and of `SLQLogdet(preconditioner=...)`, also carries the control variate $\partial \log\det\mathbf{P} - \frac{1}{N_\text{probe}} \sum_i (\mathbf{P}^{-1}\mathbf{z}_i)^\top \partial\mathbf{P}\, \mathbf{P}^{-1}\mathbf{z}_i$, which has mean zero and cancels that noise as $\mathbf{P} \to \mathbf{A}$ (Gyger, Furrer & Sigrist, 2026, Appendix D). $\mathbf{P}$ is differentiated in that term only; the forward values do not change.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [DenseLogdet, SLQLogdet, IndefiniteSLQLogdet, NystromLogdet]

## Preconditioners

Approximate inverses $\mathbf{M}^{-1} \approx \mathbf{A}^{-1}$ that accelerate the iterative
solvers above. Pass them via the `preconditioner=` argument of
[`linear_solve`](#gaussx.linear_solve), [`CGSolver`](#gaussx.CGSolver), or
[`PreconditionedCGSolver`](#gaussx.PreconditionedCGSolver).

For a covariance-form system $\mathbf{K} + \sigma^2 \mathbf{I}$, build
[`NystromPreconditioner`](#gaussx.NystromPreconditioner) or
[`PartialCholeskyPreconditioner`](#gaussx.PartialCholeskyPreconditioner) once
with `from_operator(K, rank, shift=σ²)`: the operator is the PSD part $\mathbf{K}$ only
and the noise is passed separately, so it is never counted twice. With a
Nyström rank $k \gtrsim 2\lceil 1.5 d_\text{eff}(\sigma^2)\rceil + 1$,
$d_\text{eff}(\sigma^2) = \mathrm{tr}(\mathbf{K}(\mathbf{K} + \sigma^2 \mathbf{I})^{-1})$, CG
needs a number of iterations that does not grow with $n$ (Frangella, Tropp &
Udell, 2023).

[`FITCPreconditioner`](#gaussx.FITCPreconditioner) is the Nyström approximation from $R$ inducing inputs plus the prior variance it misses, $\mathbf{P} = \mathbf{U}\mathbf{U}^\top + \mathrm{diag}(\mathbf{r} + \boldsymbol{\lambda})$ with $\mathbf{U} = \mathbf{K}_{XZ}\mathbf{L}_{ZZ}^{-\top}$ and $\mathbf{r} = \mathrm{diag}(\mathbf{K}_{XX} - \mathbf{U}\mathbf{U}^\top)$, a rank-$R$ update of a diagonal with a Woodbury solve (Gyger, Furrer & Sigrist, 2026, §4.3.2). Build it with `from_kernel(kernel, X, Z)`; with `diagonal_shift=None` it reads $\boldsymbol{\lambda}$ from each system with `split_diagonal`, so one object serves every Newton step of a Laplace fit. `FITCPreconditioner.lazy(rank)` needs no inputs: at each solve it draws its inducing points among the rows of $\mathbf{K}$ and reads their columns with `submatrix`.

**A diagonal that changes at every step.** When the noise is learned, or set anew by each Newton step, read it from the system $\mathbf{A} = \mathbf{K} + \mathrm{diag}(\mathbf{d})$ instead of rebuilding the object: `NystromPreconditioner.lazy(rank)`, `PartialCholeskyPreconditioner(rank, shift=None)`, `FITCPreconditioner.lazy(rank)`, and `NystromLogdet(shift=None, rank=rank)` for the log-determinant.

### A grid with uneven noise or holes

[`KroneckerNoisePreconditioner`](#gaussx.KroneckerNoisePreconditioner) inverts $\mathbf{K}_1 \otimes \cdots \otimes \mathbf{K}_D + \bar{d}\,\mathbf{I}$ exactly, from one eigendecomposition per axis, and preconditions the same grid with one noise variance per cell or with missing cells. On a 40 × 50 Matérn-3/2 grid, CG takes 17 steps instead of 721 for variances between 0.01 and 0.03, and 153 instead of 741 with 5 % of the cells missing.

### What `AutoSolver` attaches

[`AutoSolver`](#gaussx.AutoSolver) builds a preconditioner when a large system is a kernel part plus a diagonal *by type*, such as `K + lx.DiagonalLinearOperator(d)`: the one above for a grid, else a [`PartialCholeskyPreconditioner`](#gaussx.PartialCholeskyPreconditioner) of rank 50 with random pivots, if `submatrix` can read single columns of $\mathbf{K}$. It never guesses a noise variance from the values, so a single matrix $\mathbf{K} + \sigma^2 \mathbf{I}$ gets plain CG. Switch it off with `preconditioner_rank=0`.

### Per-point shifts

A non-Gaussian GP, or regression with heteroscedastic noise, solves $\mathbf{A} = \mathbf{K}_{XX} + \mathrm{diag}(\mathbf{d})$, whose diagonal varies by point. `PartialCholeskyPreconditioner`, `NystromPreconditioner`, `PreconditionedCGSolver` and `NystromLogdet` take a vector `shift=d` for it, and the lazy forms (`PartialCholeskyPreconditioner(rank, shift=None)`, `NystromPreconditioner.lazy(rank, key=key)`, `NystromLogdet(shift=None)`) read $\mathbf{d}$ from the system at every solve with `split_diagonal`. With $\mathbf{D} = \mathrm{diag}(\mathbf{d})$, the system is scaled to $\mathbf{B} = \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2} = \mathbf{K}_B + \mathbf{I}$, the scalar-shift preconditioner $\mathbf{P}_B$ of $\mathbf{B}$ is built with a shift of one, and it is pulled back as $\mathbf{P} = \mathbf{D}^{1/2} \mathbf{P}_B \mathbf{D}^{1/2}$, with $\log \det \mathbf{A} = \log \det \mathbf{B} + \sum_n \log d_n$. The low-rank part then captures the top of $\mathbf{K}_B$, the kernel weighted by how strongly each point is observed, so it is much stronger than any scalar shift no larger than $\min_n d_n$. A scalar `shift` keeps the scalar code path unchanged.

::: gaussx
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [AbstractPreconditioner, JacobiPreconditioner, OperatorPreconditioner, NystromPreconditioner, PartialCholeskyPreconditioner, FITCPreconditioner, KroneckerNoisePreconditioner]
