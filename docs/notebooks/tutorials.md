---
title: Linear algebra tutorials
subtitle: "Gaussians and their matrices: 48 notebooks in six parts"
short_title: Contents
description: "The contents of the gaussx tutorials: 48 notebooks in 17 chapters and six parts, with what each chapter is, its essence, its objectives, its key equations, and what exists today."
---

+++ {"part": "abstract"}

Inside every Gaussian there is one matrix, and everything you do with the Gaussian is a question to that matrix.
These tutorials teach the linear algebra behind Gaussian models in six parts, each answering one question: what you need from a covariance, what its structure gives you for free, what to do when you can only multiply by it, how to shrink it, where it goes next, and how it all works together.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.
[Part I](#gx-part-1) is read first and in order, and the other parts can then be read in any order.
Each step is checked against a small dense matrix, where the exact answer is one call away.

The marks say where a notebook stands:
- **exists**: an executed notebook or guide in these docs covers it today, at least in part, and its link is in the row;
- **new**: it is still to be written, on the names in the row.

Every notebook runs on gaussx as it is today, so none waits for library code; the open issues that touch a row are listed [at the end](#gx-issues).
Some of the best ideas here sit inside the library and have no public name.
Those notebooks build the idea by hand on a small matrix first, and then call the public function that uses it.

Throughout, $N$ is the number of unknowns and $\mat{A}$ is an $N \times N$ symmetric positive-definite matrix with eigenvalues $\gamma_1 \ge \dots \ge \gamma_N$ and condition number $\kappa = \gamma_1 / \gamma_N$.
A covariance is $\gmat{\Sigma}$, its inverse, the precision, is $\gmat{\Lambda} = \gmat{\Sigma}^{-1}$, and a lower Cholesky factor is $\mat{L}$ with $\mat{A} = \mat{L} \mat{L}^\top$.
A product means a matrix times a vector, $\mat{A} \vect{v}$, unless the text says otherwise.

(gx-lineax)=
## Standing on lineax

Everything here rests on one idea: a matrix is something you can multiply by, and not a table of numbers.
[lineax](https://github.com/patrick-kidger/lineax), by Jason Rader, Terry Lyons and Patrick Kidger ([paper](https://arxiv.org/abs/2311.17283)), made that idea practical in JAX.
The operator carries what you know about it, the solver is a separate choice, and the gradient comes with the solve.
Without it, every structure in this series would need its own solver, its own derivative and its own interface.

Matrices as operators are older than JAX, and SciPy and the matrix-free solvers of scientific computing have used them for decades.
What lineax added is an operator that compiles, batches and differentiates like any other JAX value.
gaussx adds more structures and the questions a Gaussian asks, and each of its operators is a lineax operator.
[Chapter 2](#gx-ch2) is about this idea, and the rest of the series uses it on every page.

Two more libraries do much of the work: [matfree](https://github.com/pnkraemer/matfree) for Lanczos iterations and random probes, and [Equinox](https://github.com/patrick-kidger/equinox) for the modules that hold it all.

(gx-levels-roles)=
## Levels and roles

The whole series is one sentence: **take the matrix inside a Gaussian, say what you know about it, and answer your question in the way that knowledge allows.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what chapter 1 and the three applications of Part VI do.
Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#gx-ch2), [11](#gx-ch11), [14](#gx-ch14) | an operator, a covariance from an ensemble |
| adjective | what is it like, and what does that allow? | [5](#gx-ch5) to [7](#gx-ch7) | separable, sparse, stationary |
| verb | what is done? | [3](#gx-ch3), [12](#gx-ch12), [13](#gx-ch13) | condition, fuse, filter |
| adverb | how, and what could you swap? | [4](#gx-ch4), [8](#gx-ch8) to [10](#gx-ch10) | by conjugate gradients, through a sketch |
| sentence | what does the whole thing do? | [1](#gx-ch1), [15](#gx-ch15) to [17](#gx-ch17) | a gridded record with its gaps filled |

The roles follow the parts.
Part II is about adjectives: each chapter takes one property of the matrix, and its notebooks open the operators that have it.
The covariance of sea-surface height on a full grid is a noun, and "separable in space and time" is the adjective that lets [5.1](#gx-ch5) solve it one axis at a time.
Parts III and IV are mostly adverbs: the question stays the same and only the way of answering it changes.

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[5.3](#gx-ch5) is a noun (a simple matrix plus a few directions), but what you call is `low_rank_plus_diag`, which builds one.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a Kronecker product | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the row names nothing from gaussx.
Where a row names several objects, the column gives the one that carries the notebook's idea.

(gx-contents-tree)=
## The contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Gaussians and their matrices (48)
                              ├── I · One Gaussian, five questions (11): what do you need from a covariance?
L1    sentence                │   ├── 1  The matrix inside
L2  ◐ verb         primitive  │   │   ├── 1.1  One log-density, and where the time goes
L2  ○ noun         primitive  │   │   └── 1.2  Five questions, and why none of them is "invert it"
L2    noun                    │   ├── 2  A matrix is something you multiply by: lineax
L3  ◐ noun         setup      │   │   ├── 2.1  An operator, not an array: diagonals, blocks, Jacobians, functions
L3  ◐ adjective    primitive  │   │   ├── 2.2  Say what you know: tags, and one solve that picks the algorithm
L3  ◐ verb         primitive  │   │   ├── 2.3  Differentiate the answer, not the algorithm
L3  ○ noun                    │   │   └── 2.4  Write your own operator, and what gaussx adds
L2    verb                    │   ├── 3  The Gaussian as algebra
L3  ◐ verb         primitive  │   │   ├── 3.1  Marginalise and condition: the Schur complement
L3  ✓ verb         model      │   │   ├── 3.2  Fuse evidence: natural parameters simply add
L3  ◐ verb         primitive  │   │   └── 3.3  What did you learn? Entropy, KL, degrees of freedom
L2    adverb                  │   └── 4  On a real computer
L3  ○ adverb       primitive  │       ├── 4.1  When Cholesky fails: conditioning and jitter
L3  ○ adverb       primitive  │       └── 4.2  Half the digits: what float32 breaks, and how to keep it
                              ├── II · Exact (11): what does the matrix know about itself?
L2    adjective               │   ├── 5  It is made of small pieces
L3  ✓ noun         structure  │   │   ├── 5.1  Products: Kronecker
L3  ○ noun         structure  │   │   ├── 5.2  Sums of products: noise, grid Laplacians, two terms at once
L3  ✓ noun         setup      │   │   └── 5.3  Simple plus a few directions: Woodbury
L2    adjective               │   ├── 6  It only knows its neighbours
L3  ○ noun         structure  │   │   ├── 6.1  A chain: tridiagonal and block-tridiagonal
L3  ○ verb         primitive  │   │   ├── 6.2  Any graph: sparse Cholesky, analyse once and factor often
L3  ○ verb         primitive  │   │   ├── 6.3  Variances without the inverse: selected inversion
L3  ○ adjective    model      │   │   ├── 6.4  Singular on purpose: grounding, and counting trees
L3  ○ verb         primitive  │   │   └── 6.5  Fix part of the answer: known values and constraints
L2    adjective               │   └── 7  It is the same everywhere
L3  ○ noun         structure  │       ├── 7.1  Toeplitz and circulant: solve and draw by FFT
L3  ○ verb         structure  │       ├── 7.2  Diagonalise once, then take any function of it
L3  ○ noun         structure  │       └── 7.3  Almost regular: masks, holes and interpolation
                              ├── III · Products only: the black box (9): what if all you can do is multiply?
L2    adverb                  │   ├── 8  Solve
L3  ◐ adverb       strategy   │   │   ├── 8.1  Conjugate gradients: how many steps, and many right-hand sides at once
L3  ◐ adverb       strategy   │   │   ├── 8.2  Preconditioners: solve an easier problem first
L3  ○ adverb       strategy   │   │   ├── 8.3  Not positive, not square: MINRES and LSMR
L3  ○ adverb       strategy   │   │   ├── 8.4  Coarse to fine: multigrid
L3  ○ adverb       strategy   │   │   └── 8.5  How wrong is the answer? BayesCG
L2    adverb                  │   └── 9  The other four questions
L3  ○ verb         primitive  │       ├── 9.1  Traces and diagonals from random probes, with error bars
L3  ◐ adverb       strategy   │       ├── 9.2  BBMM: solve, log-determinant and gradient from one run of CG
L3  ○ verb         primitive  │       ├── 9.3  Draws without a square root
L3  ○ verb         primitive  │       └── 9.4  A few eigenvectors: the directions that matter
                              ├── IV · Sketches (5): what if it is too big to keep?
L2    adverb                  │   ├── 10 Shrink the problem
L3  ○ noun         structure  │   │   ├── 10.1 A random matrix that keeps lengths
L3  ○ adverb       strategy   │   │   └── 10.2 Tall least squares: sketch and solve, or sketch and precondition
L2    noun                    │   └── 11 Shrink the matrix
L3  ○ verb         primitive  │       ├── 11.1 Randomised SVD: the patterns in a long record
L3  ○ noun         primitive  │       ├── 11.2 Nyström and pivoted Cholesky: a covariance from a few columns
L3  ○ verb         primitive  │       └── 11.3 Keep real columns: which stations tell you the rest?
                              ├── V · Move it (9): where does the covariance go next?
L2    verb                    │   ├── 12 Through a function
L3  ✓ adverb       strategy   │   │   ├── 12.1 Forward: linearise, sigma points, quadrature, Monte Carlo
L3  ○ verb         setup      │   │   └── 12.2 Backward: Gauss–Newton, and the posterior it leaves
L2    verb                    │   ├── 13 Through time
L3  ✓ verb         algorithm  │   │   ├── 13.1 Push, fuse, repeat: the Kalman filter and smoother
L3  ◐ noun         structure  │   │   ├── 13.2 The whole chain as one sparse matrix
L3  ○ adverb       primitive  │   │   ├── 13.3 Keep it positive: square-root filters
L3  ✓ adverb       algorithm  │   │   ├── 13.4 All times at once: the parallel filter
L3  ○ adverb       algorithm  │   │   ├── 13.5 When the gain settles: the steady state, by doubling
L3  ○ verb         primitive  │   │   └── 13.6 Between observations: discretise, interpolate, draw paths
L2    noun                    │   └── 14 From samples
L3  ◐ noun         setup      │       └── 14.1 A covariance from a few members: low rank and shrinkage
                              └── VI · Put it to work (3)
L1  ○ sentence     model          ├── 15 Land:       15.1 Filling the gaps in a gridded record
L1  ○ sentence     algorithm      ├── 16 Atmosphere: 16.1 An analysis with a million unknowns
L1  ○ sentence     primitive      └── 17 Ocean:      17.1 Patterns in a record too big for memory
```

(gx-course)=
## The series

**What it is.**
Courses on linear algebra teach algorithms, and courses on Gaussian models call them and hope.
This series sits between the two.
It starts from one Gaussian, lists the five things anyone ever asks of its matrix, and then answers the same five questions again and again as less and less is known or affordable.
First the whole matrix fits in memory, then its structure does the work, then you can only multiply by it, and in the end you keep a random summary of it.

**The essence.** A Gaussian is one matrix and five questions, and what you know about the matrix decides how to answer them.

**Objectives.** By the end of the series you can:
- look at any Gaussian model and say which of the five questions it asks;
- see the structure in a covariance or a precision, and write it down as an operator;
- choose between an exact, an iterative and a randomised answer, and say what the choice costs;
- take gradients through all of it without differentiating an algorithm;
- check an answer you could never compute exactly.

| Question | In symbols | What asks it |
| --- | --- | --- |
| Solve | $\mat{A}^{-1} \vect{b}$ | a prediction, a Kalman gain, a Newton step |
| Log-determinant | $\log \det \mat{A}$ | a likelihood, an entropy, a model comparison |
| Square root | $\mat{A}^{1/2} \vect{z}$ | a random draw, whitening |
| Diagonal of the inverse | $\mathrm{diag}(\mat{A}^{-1})$ | an error bar at every point |
| Eigenvectors | $\mat{A} \vect{u}_i = \gamma_i \vect{u}_i$ | the main patterns, a reduced model |

**Where the other series take over.**
The [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) asks what "alike" means and builds the matrix.
The [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) asks which form of the prior suits a problem and what else is unknown.
This one takes the matrix as given and asks how to compute with it.

(gx-part-1)=
## Part I · One Gaussian, five questions

*What do you need from a covariance?*

**What it is.**
The part starts with one Gaussian log-density, computed the slow way, and looks at where the time goes.
It then introduces the idea that the series is built on, a matrix as something you multiply by.
With that in hand it goes through what Gaussians are for, conditioning and combining evidence, and ends with what goes wrong on a computer that keeps sixteen digits, or seven.

**The essence.** You never need the inverse; you need the answers to five questions, and each has a better route.

**Objectives.** By the end of the part you can:
- name the question behind any formula with an inverse in it;
- write a covariance as an operator and let its properties choose the solver;
- condition, marginalise and fuse Gaussians by hand;
- recognise a numerical failure and repair it without hiding it.

(gx-ch1)=
### 1 · The matrix inside

**Level 1 · sentence.** The whole question on one Gaussian: what you ask of its matrix, and what each answer costs.

**ELI5.**
You have thermometers in a hundred towns, and you know that nearby towns tend to be warm together.
Someone shows you a list of a hundred temperatures and asks if it looks like a normal day.
You can't check each town alone, because it is the combination that is odd: two neighbours, one freezing and one hot.
So you need one score for the whole list, and that score has to untangle who depends on whom.
Untangling a hundred towns is quick, but a hundred thousand would keep a computer busy for hours, and nearly all of that time goes into one step.

**What it is.**
The first notebook computes one Gaussian log-density and times each part of it, as the number of variables grows.
The second asks what else a Gaussian model needs and finds only five things.
It answers each of them twice, once through the inverse and once directly, and compares the time and the digits that are left.

**The essence.** The cost of a Gaussian is the cost of its matrix, and the inverse is never the question.

**Objectives.** By the end of the chapter you can:
- split a log-density into a solve and a log-determinant;
- predict how time and memory grow with the number of variables;
- replace an inverse in a formula by the question it stands for.

**Key equations**
- Log-density: $\log \mathcal{N}(\vect{x}; \gvect{\mu}, \gmat{\Sigma}) = -\frac{1}{2} \vect{r}^\top \gmat{\Sigma}^{-1} \vect{r} - \frac{1}{2} \log \det \gmat{\Sigma} - \frac{N}{2} \log 2\pi$ with $\vect{r} = \vect{x} - \gvect{\mu}$
- One factor, two answers: with $\gmat{\Sigma} = \mat{L} \mat{L}^\top$, the first term is $-\frac{1}{2} {\Vert \mat{L}^{-1} \vect{r} \Vert}^2$ and $\log \det \gmat{\Sigma} = 2 \sum_n \log L_{nn}$
- A draw: $\vect{x} = \gvect{\mu} + \mat{L} \vect{z}$ with $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$
- The price: $\frac{1}{3} N^3$ operations and $8 N^2$ bytes in float64, so a million variables need 8 terabytes

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 1.1 | One log-density, and where the time goes | verb | `gaussian_log_prob` (primitive) | a joint score against one score per town, the solve and the log-determinant, time and memory against $N$ | exists in part, [quickstart](../quickstart.md), [sugar operations](sugar_ops.ipynb) + new |
| 1.2 | Five questions, and why none of them is "invert it" | noun | `solve` (primitive) | solve, log-determinant, square root, diagonal and eigenvectors, each with and without the inverse | new, on `solve`, `logdet`, `cholesky`, `diag_inv`, `eig` |

(gx-ch2)=
### 2 · A matrix is something you multiply by

**Level 2 · noun.** The operator, which is what every later chapter acts on.

**ELI5.**
You want to blur a photo.
You could write down, for every pixel, how much of every other pixel to mix in, and you would fill a library with the list.
Or you could keep the instruction: "mix each pixel with its neighbours".
The instruction does exactly the same thing and fits on a note.
If you also write on the note what you know, such as "this blur treats left and right the same", whoever undoes it later can take a shortcut.

**What it is.**
This is the chapter on [lineax](#gx-lineax).
A matrix becomes an object that can multiply a vector, say its size and say what is true about it.
The first notebook builds such operators from a diagonal, from blocks, from a function and from the Jacobian of a model.
The second adds tags, which are promises about the matrix, and shows how one call to solve uses them to pick an algorithm.
The third differentiates a solve and a log-determinant without going back through the steps that computed them.
The last writes a new operator in a few lines and gives it to every solver in the library.

**The essence.** Say what the matrix does and what you know about it, and leave the algorithm and the gradient to the library.

**Objectives.** By the end of the chapter you can:
- turn a function or a Jacobian into an operator and solve with it;
- tag an operator, and show what a missing or a false tag does;
- explain why the gradient of a solve costs one more solve and no extra memory;
- write an operator of your own that works with every solver here.

| You know | You write | A solve becomes |
| --- | --- | --- |
| nothing | a plain matrix | LU |
| symmetric and positive definite | a tag | Cholesky |
| triangular | a tag | one substitution |
| diagonal | a diagonal operator | one division |
| only how to multiply | a function with a tag | conjugate gradients, once it is large |

**Key equations**
- An operator: $\vect{v} \mapsto \mat{A} \vect{v}$, linear, with a known shape
- A Jacobian is one: $\mat{J} \vect{v} = \lim_{\epsilon \to 0} \frac{f(\vect{x} + \epsilon \vect{v}) - f(\vect{x})}{\epsilon}$, computed exactly by one forward pass and no matrix
- Derivative of a solve: $\mathrm{d}\vect{x} = \mat{A}^{-1} (\mathrm{d}\vect{b} - \mathrm{d}\mat{A} \vect{x})$ for $\mat{A} \vect{x} = \vect{b}$
- Backwards: the gradient in $\vect{b}$ is $\bar{\vect{b}} = \mat{A}^{-\top} \bar{\vect{x}}$, and the gradient in $\mat{A}$ is $-\bar{\vect{b}} \vect{x}^\top$
- Derivative of a log-determinant: $\mathrm{d} \log \det \mat{A} = \mathrm{tr}(\mat{A}^{-1} \mathrm{d}\mat{A})$
- Derivative of a function of a matrix (Daleckii–Krein): $\mathrm{d} f(\mat{A}) = \mat{U} (\mat{F} \circ \mat{U}^\top \mathrm{d}\mat{A} \mat{U}) \mat{U}^\top$ with $F_{ij} = \frac{f(\gamma_i) - f(\gamma_j)}{\gamma_i - \gamma_j}$, or $f'(\gamma_i)$ where the two are equal

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 2.1 | An operator, not an array: diagonals, blocks, Jacobians, functions | noun | `as_linear_operator` (setup) | one interface for a table, a rule and a derivative, lazy sums and products, memory against a dense array | exists in part, [basics](basics.ipynb), [operator zoo](operator_zoo.ipynb) + new, on `as_linear_operator`, `BlockDiag` |
| 2.2 | Say what you know: tags, and one solve that picks the algorithm | adjective | `linear_solve` (primitive) | a tag as a promise, what a false one does, the solver as an argument | exists in part, [solver strategies](solver_strategies.ipynb) + new, on `linear_solve`, `AutoSolver`, `LineaxSolver` |
| 2.3 | Differentiate the answer, not the algorithm | verb | `logdet` (primitive) | implicit gradients, the log-determinant and its inverse, repeated eigenvalues, memory against unrolling | exists in part, [differentiating through solve](differentiating_solve.ipynb) + new, on `logdet`, `matrix_function` |
| 2.4 | Write your own operator, and what gaussx adds | noun | — | the methods lineax asks for, telling it which properties hold, checking against a dense copy, where a fast path goes | new, on `lineax.AbstractLinearOperator` |

**Note on 2.3.** An iterative solver may take hundreds of steps, and plain automatic differentiation would store every one of them.
The answer doesn't depend on how it was reached, so its gradient needn't either.
The same idea returns in [6.3](#gx-ch6), where the gradient of a sparse log-determinant turns out to be a few entries of the inverse, and in [9.2](#gx-ch9), where it costs one solve per random probe.
[Gradients of functions of large matrices](https://arxiv.org/abs/2405.17277) carries it through Lanczos and Arnoldi iterations.

(gx-ch3)=
### 3 · The Gaussian as algebra

**Level 2 · verb.** What you do with Gaussians: condition, fuse and compare.

**ELI5.**
A weather forecast says ten degrees, give or take three.
Your thermometer says thirteen, give or take one.
The best guess is between the two, closer to the thermometer, and you are now surer than either of them was alone.
If another thermometer stands in the next valley, it helps a little too, because the two valleys are often alike.
Everything in this chapter is that small story, with a thousand valleys at once.

**What it is.**
Gaussians are closed under the things you want to do with them, and each operation is a piece of matrix algebra.
Dropping variables means dropping rows and columns, and learning the value of some variables leaves a Schur complement.
Combining independent evidence is a sum, as long as it is written in the right coordinates.
The last notebook measures how much a set of observations taught you, before you collect it.

**The essence.** In a covariance it is easy to forget, in a precision it is easy to learn.

**Objectives.** By the end of the chapter you can:
- marginalise and condition a Gaussian of any size, and say which is cheap in which form;
- combine several sources of evidence in any order and get the same posterior;
- move between a mean and covariance and the natural parameters;
- count how many independent things a set of observations measured.

| You want to | With $\gmat{\Sigma}$ | With $\gmat{\Lambda}$ |
| --- | --- | --- |
| drop variables | drop rows and columns | a Schur complement |
| fix variables | a Schur complement | drop rows and columns |
| add evidence | a solve | a sum |
| read an error bar | the diagonal | a diagonal of the inverse |

**Key equations**
- Condition on block $b$: $\gvect{\mu}_{a \mid b} = \gvect{\mu}_a + \gmat{\Sigma}_{ab} \gmat{\Sigma}_{bb}^{-1} (\vect{x}_b - \gvect{\mu}_b)$ and $\gmat{\Sigma}_{a \mid b} = \gmat{\Sigma}_{aa} - \gmat{\Sigma}_{ab} \gmat{\Sigma}_{bb}^{-1} \gmat{\Sigma}_{ba}$
- The same in the precision: $\gmat{\Sigma}_{a \mid b} = \gmat{\Lambda}_{aa}^{-1}$
- Fuse, for $\vect{y} = \mat{H} \vect{x} + \gvect{\varepsilon}$ with noise covariance $\gmat{\Sigma}_\varepsilon$: $\gmat{\Lambda}_{x \mid y} = \gmat{\Lambda}_x + \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H}$ and $\gmat{\Lambda}_{x \mid y} \gvect{\mu}_{x \mid y} = \gmat{\Lambda}_x \gvect{\mu}_x + \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \vect{y}$
- Natural parameters: $\gvect{\eta}_1 = \gmat{\Lambda} \gvect{\mu}$ and $\gmat{\eta}_2 = -\frac{1}{2} \gmat{\Lambda}$, which add when independent evidence about the same $\vect{x}$ is combined
- Entropy: $\frac{1}{2} \log \det (2 \pi e \gmat{\Sigma})$
- Divergence: $\mathrm{KL}(p \Vert q) = \frac{1}{2} \left[ \mathrm{tr}(\gmat{\Sigma}_q^{-1} \gmat{\Sigma}_p) + {(\gvect{\mu}_q - \gvect{\mu}_p)}^\top \gmat{\Sigma}_q^{-1} (\gvect{\mu}_q - \gvect{\mu}_p) - N + \log \frac{\det \gmat{\Sigma}_q}{\det \gmat{\Sigma}_p} \right]$
- Degrees of freedom for signal: $d_s = \mathrm{tr}(\gmat{\Sigma}_{x \mid y} \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H})$, between zero and the smaller of the numbers of unknowns and observations

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 3.1 | Marginalise and condition: the Schur complement | verb | `conditional` (primitive) | blocks of a joint Gaussian, prediction as conditioning, cheap and expensive directions in each form | exists in part, [conditional distributions](conditional_distributions.ipynb) + new, on `conditional`, `condition_linear`, `schur_complement` |
| 3.2 | Fuse evidence: natural parameters simply add | verb | `GaussianExpFam` (model) | one observation at a time against all at once, the same answer in any order, moments against natural parameters | exists, [Bayesian updates](bayesian_updates.ipynb), [exponential family](exponential_family.ipynb) |
| 3.3 | What did you learn? Entropy, KL, degrees of freedom | verb | `gaussian_kl` (primitive) | entropy before and after, the averaging kernel of a satellite retrieval, where to put the next instrument | exists in part, [sugar operations](sugar_ops.ipynb) + new, on `gaussian_kl`, `information_diagnostics` |

(gx-ch4)=
### 4 · On a real computer

**Level 2 · adverb.** How exactly any of it is carried out, in the digits a computer has.

**ELI5.**
Two weather stations stand ten metres apart, and they always agree.
You ask the computer to tell them apart, and it has to divide by the difference between them, which is almost nothing.
It keeps only so many digits, so "almost nothing" becomes zero, or even a little less than zero, and it gives up with an error.
You can help by admitting that no thermometer is perfect, which adds a little room between the two.
But add too much and you have quietly changed the question.

**What it is.**
The chapter is about the gap between the formula and the machine.
The first notebook takes two stations closer and closer together until the factorisation fails, and compares the repairs: more noise, a small jitter, or fewer unknowns.
The second repeats earlier notebooks with half the digits, which is the default on a graphics card, and finds which steps break first.

**The essence.** A matrix loses about as many digits as its condition number has, so know the number before you trust the answer.

**Objectives.** By the end of the chapter you can:
- estimate how many digits survive a solve;
- repair a failed factorisation, and say what the repair did to the model;
- compute distances and variances without subtracting nearly equal numbers;
- set a tolerance that single precision can reach.

**Key equations**
- Digits lost: a relative error of about $\kappa u$ in a solve, with $u \approx 10^{-16}$ in float64 and $6 \times 10^{-8}$ in float32
- Jitter: $\gmat{\Sigma} + \beta \mat{I}$ has condition number $\frac{\gamma_1 + \beta}{\gamma_N + \beta}$
- A fragile way to a distance: ${\Vert \vect{x} \Vert}^2 + {\Vert \vect{x}' \Vert}^2 - 2 \vect{x}^\top \vect{x}'$, which loses the digits of $\Vert \vect{x} - \vect{x}' \Vert$ when both are far from the origin
- A covariance update that stays positive (Joseph): $(\mat{I} - \mat{G}\mat{H}) \gmat{\Sigma} {(\mat{I} - \mat{G}\mat{H})}^\top + \mat{G} \gmat{\Sigma}_\varepsilon \mat{G}^\top$, for any gain $\mat{G}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 4.1 | When Cholesky fails: conditioning and jitter | adverb | `safe_cholesky` (primitive) | smooth kernels and close points, where the negative pivot comes from, jitter against noise, what it costs the fit | new, on `safe_cholesky`, `add_jitter`, `symmetrize` |
| 4.2 | Half the digits: what float32 breaks, and how to keep it | adverb | `stable_squared_distances` (primitive) | distances, log-determinants and subtractions in float32, reachable tolerances, mixed precision | new, on `stable_squared_distances`, `joseph_update`, `linear_solve_with_info` |

(gx-part-2)=
## Part II · Exact

*What does the matrix know about itself?*

**What it is.**
A covariance of a million variables has a trillion entries, and yet nobody ever typed a trillion numbers.
It came from a rule, and the rule left a structure behind.
This part goes through the three structures that matter most: the matrix is made of small pieces, or it only links neighbours, or it looks the same everywhere.
With any of them, all five questions have exact answers at a fraction of the price.

**The essence.** Structure is knowledge, and knowledge is free speed: the answer stays exact.

**Objectives.** By the end of the part you can:
- recognise the structure from the way the model was built;
- answer the five questions from the pieces, without forming the whole;
- say which small change to a model destroys its structure, and how to repair it.

| Structure | Where it comes from | Solve | Breaks when |
| --- | --- | --- | --- |
| Kronecker | a full grid, a separable model | one small solve per axis | one cell is missing |
| Low rank plus simple | a few shared causes, few observations | one small solve | the rank grows |
| Banded, sparse | neighbours in time or on a map | a sparse Cholesky factor | the graph has many long loops |
| Circulant | an even grid that wraps around | two FFTs | the grid is uneven |

(gx-ch5)=
### 5 · It is made of small pieces

**Level 2 · adjective.** A property of the matrix: it splits into small factors, or is something simple plus a few directions.

**ELI5.**
You have a map of the sea with a hundred rows and a hundred columns, and a temperature in every square.
To describe how all ten thousand squares go together you would need a hundred million numbers.
But perhaps going east always works the same way, and going north always works the same way.
Then two small tables are enough, one for each direction, and you can do the rows first and the columns afterwards.
Even when the map isn't quite that tidy, it is often tidy plus a little something, and the little something can be handled on the side.

**What it is.**
The first notebook takes a covariance that is a product of one matrix per axis and shows that solves, factors and eigenvectors all split.
The second adds a second term, such as noise or another direction, which breaks the product but not the trick: one small eigendecomposition per axis still does it.
The third is for a matrix that is easy except in a few directions, and moves all the work into a tiny matrix for those directions.

**The essence.** Work on the pieces, one axis or one direction at a time, and never build the whole.

**Objectives.** By the end of the chapter you can:
- multiply, solve and draw with a Kronecker product axis by axis;
- diagonalise the sum of two Kronecker products exactly, and say why three is different;
- choose between a solve in the space of the unknowns and one in the space of the observations.

**Key equations**
- One axis at a time: $(\mat{A} \otimes \mat{B}) \mathrm{vec}(\mat{X}) = \mathrm{vec}(\mat{A} \mat{X} \mat{B}^\top)$, with $\mathrm{vec}$ stacking the rows
- Log-determinant: $\log \det (\mat{A} \otimes \mat{B}) = N_B \log \det \mat{A} + N_A \log \det \mat{B}$
- Plus noise: $\mat{A} \otimes \mat{B} + \sigma^2 \mat{I}$ has eigenvalues $\gamma^A_i \gamma^B_j + \sigma^2$ and eigenvectors $\mat{U}_A \otimes \mat{U}_B$
- A Laplacian on a grid: $\mat{A} \oplus \mat{B} = \mat{A} \otimes \mat{I} + \mat{I} \otimes \mat{B}$ has eigenvalues $\gamma^A_i + \gamma^B_j$
- Two terms at once: whiten $\mat{A}_1 \otimes \mat{B}_1 + \mat{A}_2 \otimes \mat{B}_2$ by the second term, and solve two small generalised eigenproblems, $\mat{A}_1 \vect{u} = \gamma \mat{A}_2 \vect{u}$ and the same for $\mat{B}$
- Woodbury: ${(\mat{A} + \mat{U} \mat{D} \mat{U}^\top)}^{-1} = \mat{A}^{-1} - \mat{A}^{-1} \mat{U} \mat{C}^{-1} \mat{U}^\top \mat{A}^{-1}$ with the small $\mat{C} = \mat{D}^{-1} + \mat{U}^\top \mat{A}^{-1} \mat{U}$
- Its log-determinant: $\log \det (\mat{A} + \mat{U} \mat{D} \mat{U}^\top) = \log \det \mat{A} + \log \det \mat{D} + \log \det \mat{C}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 5.1 | Products: Kronecker | noun | `Kronecker` (structure) | rows then columns, factors of factors, eigenvectors per axis, what one missing cell does | exists, [Kronecker eigendecomposition](kronecker_eigen.ipynb) |
| 5.2 | Sums of products: noise, grid Laplacians, two terms at once | noun | `KroneckerSum` (structure) | noise on a grid, a heat equation on a map, whitening by one term and diagonalising the other, why a third term is harder | new, on `KroneckerSum`, `SumOfKroneckers`, `is_eigen_reducible` |
| 5.3 | Simple plus a few directions: Woodbury | noun | `low_rank_plus_diag` (setup) | a small matrix that does the work, few observations against few unknowns, when the formula loses digits | exists, [Woodbury solve](woodbury_solve.ipynb) |

(gx-ch6)=
### 6 · It only knows its neighbours

**Level 2 · adjective.** A property of the precision: it is sparse, because each unknown is linked only to its neighbours.

**ELI5.**
Tomorrow's weather depends on today's, and if you know today's, then last week's adds nothing.
A field on a map is similar: if you know the squares around one square, the far ones hardly matter.
So the list of who talks to whom is short, even though in the end everybody is related to everybody.
If you go through the squares in a clever order and tick them off one by one, the work stays small.
Do it in a silly order, and every square you tick off makes all its neighbours start talking to each other.

**What it is.**
The zeros of a precision matrix say who is directly linked, and this chapter computes with them.
It starts with a chain, where the factorisation is a loop from one end to the other, and moves to any graph, where the order matters and can be worked out once and reused.
It then gets error bars from the factor without ever forming the inverse.
The last two notebooks are about models that leave something open or fix something in advance: a field whose overall level is unknown, and a field whose values on the coast are given.

**The essence.** A zero in the precision means "no direct link", and a good elimination order keeps the zeros.

**Objectives.** By the end of the chapter you can:
- write a time series or a map as a sparse precision;
- factor once, then solve, draw, differentiate and read error bars;
- work with a precision that has no inverse, and say which question stays meaningful;
- impose known values or constraints without rebuilding the matrix.

**Key equations**
- Reading a zero: $\Lambda_{ij} = 0$ exactly when $x_i$ and $x_j$ are independent given all the others
- A chain with diagonal blocks $\mat{D}_t$ and lower blocks $\mat{E}_t$: $\hat{\mat{D}}_1 = \mat{D}_1$ and $\hat{\mat{D}}_t = \mat{D}_t - \mat{E}_t \hat{\mat{D}}_{t-1}^{-1} \mat{E}_t^\top$, in time linear in its length
- Its log-determinant: $\log \det \gmat{\Lambda} = \sum_t \log \det \hat{\mat{D}}_t$
- Any graph: $\mat{P} \gmat{\Lambda} \mat{P}^\top = \mat{L} \mat{L}^\top$ with an ordering $\mat{P}$ that limits the fill
- Selected inverse (Takahashi): the entries of $\gmat{\Sigma}$ on the pattern of $\mat{L}$, from one backward sweep
- And it is the gradient: $\mathrm{d} \log \det \gmat{\Lambda} = \mathrm{tr}(\gmat{\Sigma} \mathrm{d}\gmat{\Lambda})$ needs $\gmat{\Sigma}$ only where $\gmat{\Lambda}$ has entries
- Counting trees (matrix-tree theorem): for the Laplacian $\mat{R}$ of a connected graph, the product of its non-zero eigenvalues is $\det\nolimits_+ \mat{R} = N \det \mat{R}_{-n,-n}$, with the row and column of any one node $n$ removed
- Known values: with $\vect{x}_K = \vect{g}$ fixed, solve $\mat{A}_{EE} \vect{x}_E = \vect{b}_E - \mat{A}_{EK} \vect{g}$ on the others

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 6.1 | A chain: tridiagonal and block-tridiagonal | noun | `BlockTriDiag` (structure) | a random walk as a matrix, the factor as a loop in time, the Thomas algorithm, blocks for a state with several parts | new, on `BlockTriDiag`, `tridiagonal_solve`, `rw1_structure` |
| 6.2 | Any graph: sparse Cholesky, analyse once and factor often | verb | `sparse_cholesky` (primitive) | fill-in, good and bad orderings, one symbolic step for many parameter values, gradients | new, on `SparseOperator`, `symbolic_cholesky`, `sparse_cholesky` |
| 6.3 | Variances without the inverse: selected inversion | verb | `selected_inverse` (primitive) | error bars on a whole map, one sweep against $N$ solves, the same sweep as a gradient | new, on `diag_inv`, `selected_inverse`, `SparseCholeskyFactor` |
| 6.4 | Singular on purpose: grounding, and counting trees | adjective | `IntrinsicGMRF` (model) | a field with a free level, pinning one node per island, the pseudo-determinant and the number of spanning trees | new, on `pseudo_logdet`, `besag_structure`, `IntrinsicGMRF` |
| 6.5 | Fix part of the answer: known values and constraints | verb | `solve_with_known_values` (primitive) | a coastline with given values, a mask that can change inside a compiled function, a sum that must be zero | new, on `solve_with_known_values`, `CapacitanceSolver`, `ConstrainedGMRF` |

**Note on 6.4.** The number of ways to connect all the nodes of a graph without a loop is $\det \mat{R}_{-n,-n}$, for any node $n$ you remove.
A result about counting trees is therefore also the cheapest route to the normalising constant of a spatial model: pin one node per connected piece and run one sparse Cholesky.

**Note on 6.5.** The solver never sees a smaller matrix.
It multiplies by the full one and masks the known entries before and after, so the same compiled program serves every coastline.

(gx-ch7)=
### 7 · It is the same everywhere

**Level 2 · adjective.** A property of the matrix: it is stationary, the same from every point.

**ELI5.**
A long wall is covered with the same tile over and over.
To describe the wall you describe one tile and say "repeat".
Waves are good at this kind of thing: shift a wave a little and it is still the same wave.
So if you write the wall as a mix of waves, each wave can be treated alone, and that takes almost no time.
The trouble starts at the edge of the wall, or where somebody knocked a hole in it, and then you have to patch.

**What it is.**
If the covariance depends only on the distance between two points of an even grid, the Fourier transform diagonalises it, or nearly so.
The first notebook wraps a grid around into a circle, where this is exact, and then uses the circle to help with a grid that has ends.
The second generalises: once a matrix is diagonal in some basis you can take its root, its inverse or any other function of it.
The third deals with grids that have holes and with points that sit between the grid lines.

**The essence.** Sameness means waves, waves mean one number each, and a small patch takes care of the edges.

**Objectives.** By the end of the chapter you can:
- multiply by a stationary covariance and draw from it with FFTs;
- apply any function of an operator through its eigenvalues;
- handle an irregular domain by embedding it in a regular one, and check the price.

**Key equations**
- Circulant: $\mat{C} = \mat{F}^{-1} \mathrm{diag}(\mat{F} \vect{c}) \mat{F}$ with $\mat{F}$ the discrete Fourier transform and $\vect{c}$ the first column
- Toeplitz inside a circle: an $N \times N$ Toeplitz matrix is the corner of a circulant one of size at least $2N - 2$, so a product costs $O(N \log N)$
- A function of it: $f(\mat{A}) = \mat{U} \mathrm{diag}(f(\gamma_1), \dots, f(\gamma_N)) \mat{U}^\top$
- A Matérn-type field on a grid: $\gmat{\Lambda} \propto {(\kappa_s^2 \mat{I} + \mat{R}_1 \oplus \mat{R}_2)}^{\alpha}$, a function of one Kronecker sum, with $\mat{R}_d$ the Laplacian along axis $d$ and $\kappa_s$ an inverse length
- Holes: $\mat{M} \mat{A} \mat{M}^\top$ with $\mat{M}$ the rows of the identity for the cells that exist
- Between the grid lines: $\mat{W} \mat{A} \mat{W}^\top$ with a few interpolation weights in each row of $\mat{W}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 7.1 | Toeplitz and circulant: solve and draw by FFT | noun | `Toeplitz` (structure) | a circle against a line, embedding one in the other, exact draws, a circulant preconditioner | new, on `circulant`, `Toeplitz`, `toeplitz_sample` |
| 7.2 | Diagonalise once, then take any function of it | verb | `DiagonalizedOperator` (structure) | roots, inverses and heat flow from one eigenbasis, fractional powers, boundary conditions as a choice of wave | new, on `DiagonalizedOperator`, `SpectralFunction`, `spde_precision_grid` |
| 7.3 | Almost regular: masks, holes and interpolation | noun | `MaskedOperator` (structure) | a land mask, an orbit between the grid lines, what stays exact and what becomes iterative | new, on `MaskedOperator`, `InterpolatedOperator`, `create_grid` |

**Note on 7.1.** Only the circle has an exact solve by FFT.
A `Toeplitz` operator has fast products and fast draws, and its direct solve is a dense one, so the notebook solves it with the conjugate gradients of [8.1](#gx-ch8).
A circulant neighbour is then the natural preconditioner.
On a test with 400 points and an exponential covariance it cut the steps from 211 to 5.

(gx-part-3)=
## Part III · Products only: the black box

*What if all you can do is multiply?*

**What it is.**
Sometimes the matrix is too large to factor and has no structure that helps, but a product with it is still affordable.
It may be a kernel matrix computed on the fly, a weather model run forwards and backwards, or a sum of several good structures that together are not one.
This part treats the matrix as a black box: you put vectors in, you get vectors out, and you may look at nothing else.
That is enough for all five questions, to a tolerance that you choose.

**The essence.** A product is the only thing you need, and everything else is a matter of how many.

**Objectives.** By the end of the part you can:
- predict how many products a solve will take, and cut the number;
- get a log-determinant, a trace or a draw from products alone;
- put an error bar on an answer you could not compute exactly;
- say which parts of a Gaussian model can share their work.

| Question | Exact, with a factor | With products only |
| --- | --- | --- |
| Solve | two substitutions | conjugate gradients, MINRES, multigrid ([chapter 8](#gx-ch8)) |
| Log-determinant | the diagonal of the factor | random probes and Lanczos ([9.2](#gx-ch9)) |
| Square root | the factor | Lanczos, a contour integral, or a solve ([9.3](#gx-ch9)) |
| Diagonal | a selected inverse | random probes ([9.1](#gx-ch9)) |
| Eigenvectors | a dense decomposition | Lanczos, the leading few ([9.4](#gx-ch9)) |

**Note on black-box matrix multiplication.**
[BBMM](https://arxiv.org/abs/1809.11165), black-box matrix-matrix multiplication, is this part's idea turned into one method for Gaussian processes: the model supplies a product with a block of vectors, and one solver does the rest.
Its relatives are spread over three series, because each touches a different subject.

| Method | Taught in |
| --- | --- |
| Many right-hand sides at once | [8.1](#gx-ch8) |
| Pivoted Cholesky and Nyström preconditioners | [8.2](#gx-ch8) |
| Log-determinants from probes and Lanczos | [9.1](#gx-ch9), [9.2](#gx-ch9) |
| BBMM itself | [9.2](#gx-ch9) |
| Draws by a contour integral ([Pleiss et al., 2020](https://arxiv.org/abs/2006.11267)) | [9.3](#gx-ch9) |
| Interpolation onto a grid ([KISS-GP](https://arxiv.org/abs/1503.01057)) | the operator in [7.3](#gx-ch7), the model in 9.1 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) |
| Fast predictive variances ([LOVE](https://arxiv.org/abs/1803.06058)) | 8.3 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) |
| The evidence of a Gaussian process by iteration | 8.1 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) |
| Kernel products in batches, as for [a million points](https://arxiv.org/abs/1903.08114) | 16.1 of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) |
| Solvers made for kernels: Falkon, EigenPro | chapter 18 of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) |

(gx-ch8)=
### 8 · Solve

**Level 2 · adverb.** How a solve is done when you can only multiply.

**ELI5.**
You are in a valley in thick fog and want to reach the lowest point.
You can't see the map, but you can feel which way the ground slopes.
If the valley is round like a bowl, a few steps take you there.
If it is a long, narrow gorge, you bounce from wall to wall for hours.
So either you remember the directions you have tried and never undo them, or you find a way to make the gorge look like a bowl.
And when you stop early, it would be nice to know how far you still are.

**What it is.**
Solving a linear system is the same as finding the bottom of a bowl, and each step costs one product.
The first notebook builds conjugate gradients, counts its steps, and runs many right-hand sides at once.
The second changes the shape of the bowl with a preconditioner, which matters more than any other choice in this part.
The third is for matrices that are not positive, or not square.
The fourth uses a coarse copy of the problem to remove the large errors cheaply.
The last one stops early and asks for a probability distribution over the answer.

**The essence.** The number of steps depends on the spread of the eigenvalues, and a preconditioner squeezes it.

**Objectives.** By the end of the chapter you can:
- predict the number of steps from the eigenvalues, and not only from the condition number;
- build a preconditioner from what you know about the matrix;
- pick the right method for an indefinite system or a least-squares problem;
- stop early and say how wrong the answer may be.

| The matrix is | Method | It makes small |
| --- | --- | --- |
| symmetric and positive definite | conjugate gradients | the error, in the matrix's own norm |
| symmetric, any sign | MINRES | the residual |
| rectangular | LSMR | the residual of the least-squares problem |
| from a grid, smooth errors stay | multigrid | each scale of error on its own grid |

**Key equations**
- A bowl: solving $\mat{A} \vect{x} = \vect{b}$ is minimising $\frac{1}{2} \vect{x}^\top \mat{A} \vect{x} - \vect{b}^\top \vect{x}$
- Where the steps live: $\vect{x}_j - \vect{x}_0$ is a combination of $\vect{r}_0, \mat{A} \vect{r}_0, \dots, \mat{A}^{j-1} \vect{r}_0$, with $\vect{r}_0 = \vect{b} - \mat{A} \vect{x}_0$
- How fast: ${\Vert \vect{x} - \vect{x}_j \Vert}_{\mat{A}} \le 2 {\left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)}^j {\Vert \vect{x} - \vect{x}_0 \Vert}_{\mat{A}}$, and in exact arithmetic at most as many steps as there are distinct eigenvalues
- A preconditioner $\mat{P} \approx \mat{A}$: the eigenvalues of $\mat{P}^{-1} \mat{A}$ now count, so they should gather around one
- Low rank plus noise: $\mat{P} = \mat{L}_k \mat{L}_k^\top + \sigma^2 \mat{I}$ with a partial Cholesky factor of rank $k$, inverted by the Woodbury formula of [5.3](#gx-ch5)
- One multigrid cycle: smooth, then $\vect{u} \leftarrow \vect{u} + \mat{T} \mat{A}_c^{-1} \mat{T}^\top (\vect{b} - \mat{A} \vect{u})$ with $\mat{T}$ from the coarse grid to the fine one, then smooth again
- BayesCG: start from $\vect{x} \sim \mathcal{N}(\vect{x}_0, \gmat{\Sigma}_0)$ and condition on $\mat{S}^\top \mat{A} \vect{x} = \mat{S}^\top \vect{b}$ for the directions $\mat{S}$ tried so far, which is [3.1](#gx-ch3) again

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 8.1 | Conjugate gradients: how many steps, and many right-hand sides at once | adverb | `CGSolver` (strategy) | a bowl and its directions, clusters of eigenvalues, tolerances, blocks of vectors on a graphics card | exists in part, [solver comparison](solver_comparison.ipynb) + new, on `CGSolver`, `linear_solve_with_info` |
| 8.2 | Preconditioners: solve an easier problem first | adverb | `NystromPreconditioner` (strategy) | diagonal, partial Cholesky and Nyström, noise that differs per point, the cost of building one against the steps it saves | exists in part, [solver strategies](solver_strategies.ipynb) + new, on `PartialCholeskyPreconditioner`, `NystromPreconditioner` |
| 8.3 | Not positive, not square: MINRES and LSMR | adverb | `MINRESSolver` (strategy) | a constrained problem with a negative side, a tall regression, damping as a prior | new, on `MINRESSolver`, `LSMRSolver` |
| 8.4 | Coarse to fine: multigrid | adverb | `MultigridSolver` (strategy) | rough and smooth errors, a hierarchy of grids, steps that stop growing with the grid, as a preconditioner | new, on `MultigridSolver`, `galerkin_levels` |
| 8.5 | How wrong is the answer? BayesCG | adverb | `BayesCGSolver` (strategy) | a prior over the solution, the posterior after a few steps, whether its error bars can be trusted | new, on `bayes_cg`, `BayesCGSolver` |

**Note on 8.5.** With the prior covariance $\gmat{\Sigma}_0 = \mat{A}^{-1}$, [BayesCG](https://arxiv.org/abs/1801.05242) gives the steps of ordinary conjugate gradients.
That prior can't be used in practice, so the notebook compares priors that can, and checks how often the true error falls inside the error bars.

(gx-ch9)=
### 9 · The other four questions

**Level 2 · adverb.** How the other four questions are answered when you can only multiply.

**ELI5.**
You want to know the average height of a million trees, and you have no list.
You measure a few trees picked at random, and the average of those is a good guess, with an honest "give or take".
A huge matrix can be questioned in the same way: you send in random vectors and look at what comes back.
The nice surprise is that while you solve one problem by trial and improvement, the steps you take already tell you most of what you wanted to ask next.

**What it is.**
Solving was one question, and four are left.
Traces and diagonals come from random probes, and the estimate carries its own error bar.
The log-determinant needs a function of the matrix, and the numbers that conjugate gradients throws away are just what it takes.
Draws need a square root, and there are three ways to apply one that is never formed.
The last notebook gets a few eigenvectors, and shows how a naive iteration fails on a grid.

**The essence.** Random vectors ask, short recurrences answer, and the error bar says when to stop.

**Objectives.** By the end of the chapter you can:
- estimate a trace, a diagonal and a log-determinant, each with a standard error;
- compute a Gaussian log-likelihood and its gradient from products alone;
- draw from a covariance or a precision you can only multiply by;
- find the leading eigenvectors and check them by their residuals.

**Key equations**
- Trace (Hutchinson): $\mathrm{tr} \mat{A} \approx \frac{1}{P} \sum_p \vect{z}_p^\top \mat{A} \vect{z}_p$ with random signs in $\vect{z}_p$, and the diagonal is the average of $\vect{z}_p \circ \mat{A} \vect{z}_p$
- Remove the easy part first (Hutch++): $\mathrm{tr} \mat{A} = \mathrm{tr}(\mat{Q}^\top \mat{A} \mat{Q})$ exactly, plus a random estimate of what $\mat{Q}$ missed
- Log-determinant: $\log \det \mat{A} = \mathrm{tr} \log \mat{A} \approx \frac{1}{P} \sum_p {\Vert \vect{z}_p \Vert}^2 \vect{e}_1^\top \log(\mat{T}_p) \vect{e}_1$ with $\mat{T}_p$ the small Lanczos matrix started at $\vect{z}_p$
- Conjugate gradients already knows it: with step sizes $\alpha_j$ and direction weights $\beta_j$, $T_{jj} = \frac{1}{\alpha_j} + \frac{\beta_{j-1}}{\alpha_{j-1}}$ and $T_{j,j+1} = \frac{\sqrt{\beta_j}}{\alpha_j}$, without the second term for $j = 1$
- Let the preconditioner do most of it: $\log \det \mat{A} = \log \det \mat{P} + \mathrm{tr} \log(\mat{P}^{-1/2} \mat{A} \mat{P}^{-1/2})$, where only the second part is random, and small
- Its gradient: $\mathrm{d} \log \det \mat{A} \approx \frac{1}{P} \sum_p {(\mat{A}^{-1} \vect{z}_p)}^\top \mathrm{d}\mat{A} \vect{z}_p$, with solves that are already done
- A draw by Lanczos: $\mat{A}^{1/2} \vect{z} \approx \Vert \vect{z} \Vert \mat{V}_k \mat{T}_k^{1/2} \vect{e}_1$
- A draw by a contour integral: $\mat{A}^{-1/2} \vect{z} \approx \sum_j w_j {(\mat{A} + \sigma_j \mat{I})}^{-1} \vect{z}$, a few shifted solves
- A draw by perturbing: if $\gmat{\Lambda} = \sum_k \mat{F}_k^\top \mat{F}_k$, solve $\gmat{\Lambda} \vect{x} = \sum_k \mat{F}_k^\top \vect{z}_k$ and $\vect{x}$ has covariance $\gmat{\Lambda}^{-1}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 9.1 | Traces and diagonals from random probes, with error bars | verb | `trace_with_info` (primitive) | random signs against Gaussians, the standard error, probing until it is small enough, Hutch++ | new, on `trace_with_info`, `diag_with_info`, `trace_and_diag` |
| 9.2 | BBMM: solve, log-determinant and gradient from one run of CG | adverb | `BBMMSolver` (strategy) | the steps of a solve as a Lanczos matrix, a preconditioner for both terms, a control variate for the gradient, when sharing pays | exists in part, [solver strategies](solver_strategies.ipynb) + new, on `inv_quad_logdet`, `BBMMSolver`, `SLQLogdet` |
| 9.3 | Draws without a square root | verb | `sqrt_matmul` (primitive) | Lanczos, a contour integral, perturb and solve, which one suits a covariance and which a precision | new, on `matrix_function`, `sqrt_matmul`, `GaussianMRF` |
| 9.4 | A few eigenvectors: the directions that matter | verb | `eig_with_info` (primitive) | Lanczos and its residuals, repeated eigenvalues on a square map, starting again after a breakdown, a second matrix in the problem | new, on `eig_with_info`, `eigh_generalized` |

**Note on 9.2.** Sharing the pass is not always cheaper.
The shared run takes its random probes all the way, while a separate estimate may stop after a few Lanczos steps.
On a test with 600 points and 10 probes the shared run took 572 products, against 230 for a solve and a 20-step estimate done apart, and against 1,030 with 100 steps.
The notebook counts the products both ways and shows when each wins.
In gaussx the shared run is `inv_quad_logdet`; `BBMMSolver.solve_and_logdet` does the two separately.
The preconditioned estimate follows [Artemev et al.](https://arxiv.org/abs/2102.08314) and [Wenger et al.](https://arxiv.org/abs/2107.00243), and [Hutch++](https://arxiv.org/abs/2010.09649) belongs to 9.1.

**Note on 9.4.** A square map has pairs of patterns that are equally strong, one for each direction.
A Lanczos run from one starting vector finds one of each pair and then has nowhere to go, and a plain recurrence divides by zero there.
Starting again from a fresh direction finds the other one.

(gx-part-4)=
## Part IV · Sketches

*What if it is too big to keep?*

**What it is.**
A record of sea-surface temperature may have a billion numbers and perhaps twenty patterns worth naming.
This part multiplies such a matrix by a small random one and keeps only the result.
It sounds reckless, and it comes with guarantees: the sketch keeps lengths, and so it keeps the patterns.
The methods here look at the data once or a few times, which is what you need when the data don't fit in memory.

**The essence.** Most large matrices have little in them, and a few random mixtures find it.

**Objectives.** By the end of the part you can:
- choose a kind of sketch and a size for it;
- solve a least-squares problem with far more equations than unknowns;
- find the leading patterns of a matrix in one or a few passes;
- say when a random method should not be used.

(gx-ch10)=
### 10 · Shrink the problem

**Level 2 · adverb.** How a large problem is solved through a small random copy of it.

**ELI5.**
You have a million measurements and ten unknowns, so most of the measurements say the same thing again.
You could throw most of them away, but you might throw away the one that matters.
Instead you mix them: each new number is a random blend of many old ones, and a few hundred blends carry what the million did.
Then you solve the small problem.
If you need more digits, you use the small answer as a head start on the big one.

**What it is.**
The first notebook builds a random matrix that squeezes long vectors into short ones and checks that it keeps their lengths.
It compares dense, sparse and Fourier-like versions, which differ in speed.
The second uses them on a tall regression, first as a quick approximate answer and then as a preconditioner for an accurate one.

**The essence.** Mix before you drop, and use the small problem to speed up the big one.

**Objectives.** By the end of the chapter you can:
- predict how large a sketch must be for a given error;
- choose between a dense, a sparse and a structured sketch;
- decide whether an approximate answer is enough, and get an exact one if it isn't.

**Key equations**
- It keeps lengths: $(1 - \epsilon) \Vert \mat{A} \vect{x} \Vert \le \Vert \mat{S} \mat{A} \vect{x} \Vert \le (1 + \epsilon) \Vert \mat{A} \vect{x} \Vert$ for every $\vect{x}$, with a sketch $\mat{S}$ of $d$ rows and $d$ of the order of $N / \epsilon^2$ for $N$ columns
- Sketch and solve: $\min_{\vect{x}} \Vert \mat{S} (\mat{A} \vect{x} - \vect{b}) \Vert$, a problem with $d$ rows
- Sketch and precondition: $\mat{S} \mat{A} = \mat{Q} \mat{R}$, and then $\mat{A} \mat{R}^{-1}$ has a condition number of at most $\frac{1 + \epsilon}{1 - \epsilon}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 10.1 | A random matrix that keeps lengths | noun | `GaussianSketch` (structure) | how many rows, Gaussian, sparse and Hadamard sketches, why picking rows at random can fail | new, on `GaussianSketch`, `SparseSignSketch`, `SRHTSketch`, `RowSamplingSketch` |
| 10.2 | Tall least squares: sketch and solve, or sketch and precondition | adverb | `SketchAndPrecondLSMR` (strategy) | a quick answer and its error, a few steps to full accuracy, a trend fitted at every station | new, on `sketch_and_solve`, `SketchAndPrecondLSMR` |

(gx-ch11)=
### 11 · Shrink the matrix

**Level 2 · noun.** A smaller matrix that stands in for the one you have.

**ELI5.**
You film a lake every day for forty years.
Most days look like some mix of a few pictures: summer, winter, a windy day, a muddy river after rain.
If you knew those few pictures, you could throw the film away and keep a short list of numbers per day.
To find them you don't need the whole film at once; a few random mixtures of all the days already show them.
And sometimes you don't want a picture that never happened, you want real days, or real places, that stand for the rest.

**What it is.**
The first notebook finds the leading patterns of a long record by multiplying it with a few random vectors.
The second does the same for a covariance, where positivity allows something cheaper: a handful of its columns is enough.
The third keeps actual columns instead of mixtures, which turns a factorisation into a choice of stations.

**The essence.** Find the space the matrix lives in, and then do the exact algebra in that small space.

**Objectives.** By the end of the chapter you can:
- compute leading singular vectors without a full decomposition, and bound the error;
- approximate a covariance from a few columns, and pick them well;
- choose a subset of stations that reproduces the others.

**Key equations**
- Find the space: $\mat{Y} = {(\mat{A} \mat{A}^\top)}^q \mat{A} \gmat{\Omega}$ with a random $\gmat{\Omega}$ of $k + p$ columns, and $\mat{Q}$ an orthonormal basis of $\mat{Y}$
- Work inside it: $\mat{A} \approx \mat{Q} (\mat{Q}^\top \mat{A})$, and the small $\mat{Q}^\top \mat{A}$ gets an exact decomposition
- For a covariance (Nyström): $\mat{A} \approx (\mat{A} \gmat{\Omega}) {(\gmat{\Omega}^\top \mat{A} \gmat{\Omega})}^{+} {(\mat{A} \gmat{\Omega})}^\top$
- Pivoted Cholesky: pick the next column with a probability proportional to what is left on the diagonal, $\mathrm{diag}(\mat{A} - \mat{L}_k \mat{L}_k^\top)$
- Real columns: $\mat{A} \approx \mat{A}_{:,J} \mat{X}$ with $J$ a set of $k$ columns and $\mat{X}$ the recipe for the others

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 11.1 | Randomised SVD: the patterns in a long record | verb | `randomized_svd` (primitive) | a few extra columns, power iterations when the patterns fade slowly, passes over the data, error against rank | new, on `range_finder`, `randomized_svd`, `randomized_eigh` |
| 11.2 | Nyström and pivoted Cholesky: a covariance from a few columns | noun | `randomized_nystrom` (primitive) | random mixtures against chosen columns, the error as a covariance itself, adding the diagonal back | new, on `randomized_nystrom`, `rp_cholesky` |
| 11.3 | Keep real columns: which stations tell you the rest? | verb | `column_id` (primitive) | a network thinned to its useful members, weights to rebuild the others, columns and rows together | new, on `column_id`, `cur` |

**Note on 11.1 and 11.2.** The two papers to read are [Finding structure with randomness](https://arxiv.org/abs/0909.4061) and [Randomly pivoted Cholesky](https://arxiv.org/abs/2207.06503).
What a low-rank kernel does to a regression is a different question, and 17.5 and 17.6 of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) answer it.

(gx-part-5)=
## Part V · Move it

*Where does the covariance go next?*

**What it is.**
Until now the matrix stood still.
In practice a Gaussian goes into a model and something comes out: a retrieval, a forecast, the next time step.
This part follows the covariance through a function, through time, and through a set of samples, and each time the rules of [chapter 3](#gx-ch3) come back in a new form.

**The essence.** Moving a Gaussian is a product on each side, and fusing it is a solve.

**Objectives.** By the end of the part you can:
- push an uncertainty through a nonlinear model, and say how well that went;
- run a filter and a smoother, and recognise the block Cholesky inside them;
- keep a covariance symmetric and positive over millions of steps;
- use a covariance that you know only from a few samples.

(gx-ch12)=
### 12 · Through a function

**Level 2 · verb.** Push a Gaussian through a function, and pull an observation back.

**ELI5.**
You know the temperature to within a degree, and you need to know how much water the air can hold.
The rule is a curve, so one degree up is not the mirror of one degree down.
You can pretend the curve is a straight line near today's temperature.
Or you can try a few well-chosen temperatures and see where they land.
Sometimes you go the other way: you measured the humidity, and you want the temperature, with its own give or take.

**What it is.**
Forward, the question is what a cloud of possible inputs looks like after a nonlinear function.
The first notebook compares four answers on one curve: a straight line, a few chosen points, a quadrature grid and many random points.
Backward, the question is which inputs explain an output.
The second notebook fits by repeated linearisation, and the last linear system of the fit doubles as the uncertainty of the answer.

**The essence.** Replace the function by a straight line or a few points, and the algebra of Gaussians does the rest.

**Objectives.** By the end of the chapter you can:
- choose a rule from the number of inputs and the bend of the function;
- spot the cases where a Gaussian is the wrong shape for the output;
- fit a nonlinear model with Jacobian products only, and read the error bars from the last step.

**Key equations**
- A straight line: $\gvect{\mu}_y \approx g(\gvect{\mu}_x)$ and $\gmat{\Sigma}_y \approx \mat{J} \gmat{\Sigma}_x \mat{J}^\top$
- A few points: $\gvect{\mu}_y \approx \sum_i w_i g(\vect{x}_i)$ with $\vect{x}_i = \gvect{\mu}_x + \mat{L}_x \gvect{\xi}_i$ for fixed points $\gvect{\xi}_i$ and weights $w_i$
- Their spread: $\gmat{\Sigma}_y \approx \sum_i w_i (g(\vect{x}_i) - \gvect{\mu}_y) {(g(\vect{x}_i) - \gvect{\mu}_y)}^\top$
- One Gauss–Newton step: $(\gmat{\Lambda}_x + \mat{J}^\top \gmat{\Lambda}_\varepsilon \mat{J}) \mathrm{d}\vect{x} = \mat{J}^\top \gmat{\Lambda}_\varepsilon (\vect{y} - g(\vect{x})) - \gmat{\Lambda}_x (\vect{x} - \gvect{\mu}_x)$
- What it leaves: $\gmat{\Lambda}_{x \mid y} \approx \gmat{\Lambda}_x + \mat{J}^\top \gmat{\Lambda}_\varepsilon \mat{J}$ at the last $\vect{x}$, an operator you can only multiply by

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 12.1 | Forward: linearise, sigma points, quadrature, Monte Carlo | adverb | `TaylorIntegrator` (strategy) | one curve and four rules, points against dimension, skewed outputs | exists, [uncertainty propagation](uncertainty_propagation.ipynb) |
| 12.2 | Backward: Gauss–Newton, and the posterior it leaves | verb | `gauss_newton_operator` (setup) | Jacobian products both ways, conjugate gradients inside a Newton step, the curvature that was dropped, error bars by probing | new, on `gauss_newton_operator`, `hessian_operator`, `diag_inv_with_info` |

(gx-ch13)=
### 13 · Through time

**Level 2 · verb.** Push and fuse a Gaussian again and again along a chain.

**ELI5.**
You follow a ship in fog.
Every minute you guess where it must be by now, and your guess gets a little vaguer.
Then you hear its horn, which is not precise either, and you move your guess towards the sound.
Guess, listen, correct, and again, for as long as the ship sails.
Afterwards, with the whole trip on paper, you can go back and improve the early guesses with what you learned later.

**What it is.**
This is the linear Gaussian state-space model, and the chapter shows that it holds no new algebra.
The filter is the block Cholesky factorisation of [6.1](#gx-ch6) run through time, and the smoother is the substitution back.
Once that is clear, the variants are numerical choices: carry a square root to stay positive, combine steps in a tree to use a parallel machine, or freeze the gain when it stops changing.
The last notebook deals with times at which nothing was measured.

**The essence.** A filter is a factorisation of one long sparse matrix, done one step at a time.

**Objectives.** By the end of the chapter you can:
- write the filter and the smoother as a sparse solve, and get the same numbers;
- choose a form that stays positive in single precision;
- explain how a recursion can run in parallel;
- fill a gap, or draw a whole path, between two observations.

**Key equations**
- The model: $\vect{x}_t = \mat{F} \vect{x}_{t-1} + \gvect{\eta}_t$ and $\vect{y}_t = \mat{H} \vect{x}_t + \gvect{\varepsilon}_t$, with noise covariances $\gmat{\Sigma}_\eta$ and $\gmat{\Sigma}_\varepsilon$
- Push: $\gmat{\Sigma}_{t \mid t-1} = \mat{F} \gmat{\Sigma}_{t-1 \mid t-1} \mat{F}^\top + \gmat{\Sigma}_\eta$
- Fuse: $\mat{G}_t = \gmat{\Sigma}_{t \mid t-1} \mat{H}^\top {(\mat{H} \gmat{\Sigma}_{t \mid t-1} \mat{H}^\top + \gmat{\Sigma}_\varepsilon)}^{-1}$ and $\gvect{\mu}_{t \mid t} = \gvect{\mu}_{t \mid t-1} + \mat{G}_t (\vect{y}_t - \mat{H} \gvect{\mu}_{t \mid t-1})$
- All steps together: the posterior precision of $(\vect{x}_1, \dots, \vect{x}_T)$ is block-tridiagonal, with $\gmat{\Sigma}_\eta^{-1} + \mat{F}^\top \gmat{\Sigma}_\eta^{-1} \mat{F} + \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H}$ on the diagonal away from the ends and $-\gmat{\Sigma}_\eta^{-1} \mat{F}$ below it
- A square root through a step: the triangular factor of the QR decomposition of $\begin{bmatrix} \mat{F} \mat{L} & \mat{L}_\eta \end{bmatrix}^\top$, transposed, is a factor of $\mat{F} \mat{L} \mat{L}^\top \mat{F}^\top + \gmat{\Sigma}_\eta$
- In parallel: the steps combine with an associative rule, so $T$ of them take of the order of $\log T$ rounds
- The steady state: the $\gmat{\Sigma}_{t \mid t-1}$ that one more fuse and push leave unchanged (a Riccati equation)
- From a differential equation to a step: $\mat{F}_{2 \Delta t} = \mat{F}_{\Delta t}^2$ and $\gmat{\Sigma}_{\eta, 2 \Delta t} = \gmat{\Sigma}_{\eta, \Delta t} + \mat{F}_{\Delta t} \gmat{\Sigma}_{\eta, \Delta t} \mat{F}_{\Delta t}^\top$, so a long step is a short one doubled

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 13.1 | Push, fuse, repeat: the Kalman filter and smoother | verb | `kalman_filter` (algorithm) | predict and update as two rules from chapter 3, missing observations, the likelihood on the way | exists, [Kalman filter](kalman_filter.ipynb) |
| 13.2 | The whole chain as one sparse matrix | noun | `BlockTriDiag` (structure) | the precision of a whole path, the filter as a block Cholesky, the smoother as the way back | exists in part, [parallel Kalman filter](parallel_kalman.ipynb) + new, on `spingp_posterior`, `ssm_to_naturals`, `BlockTriDiag` |
| 13.3 | Keep it positive: square-root filters | adverb | `sqrt_kalman_update` (primitive) | where a covariance turns negative, stacking factors and one QR, float32 over a long record | new, on `sqrt_kalman_predict`, `sqrt_kalman_update`, `sqrt_rts_step` |
| 13.4 | All times at once: the parallel filter | adverb | `parallel_kalman_filter` (algorithm) | an associative rule, a tree instead of a chain, total work against waiting time | exists, [parallel Kalman filter](parallel_kalman.ipynb) |
| 13.5 | When the gain settles: the steady state, by doubling | adverb | `infinite_horizon_filter` (algorithm) | a gain that stops changing, reaching it in a few doublings, filtering with a constant gain, gradients through a fixed point | new, on `dare`, `infinite_horizon_filter` |
| 13.6 | Between observations: discretise, interpolate, draw paths | verb | `rts_interpolate` (primitive) | uneven time steps, a stiff equation, the state at any time, whole paths and not only error bars | new, on `discretize_mfd`, `rts_interpolate`, `rts_sample` |

**Note on the scope.** This chapter is the linear algebra of one linear filter.
Nonlinear, ensemble and particle filters, and everything about a real assimilation cycle, belong to a filtering series in [filterax](https://github.com/jejjohnson/filterax).
The parallel forms follow [Särkkä and García-Fernández](https://arxiv.org/abs/1905.13002) and, with square roots, [Yaghoobi et al.](https://arxiv.org/abs/2207.00426)

(gx-ch14)=
### 14 · From samples

**Level 2 · noun.** A covariance that comes from a few samples.

**ELI5.**
You ask thirty friends to draw tomorrow's weather map.
Where their maps agree you feel sure, and where they differ you don't.
But thirty friends are few: by pure chance, whoever drew rain in Spain may also have drawn sun in Norway, and it looks like a rule.
So you take what they agree on with a pinch of salt, and pull the strange coincidences back towards "probably nothing".

**What it is.**
Often nobody gives you a covariance, only some samples from it, and fewer samples than variables.
The estimate then has a low rank and is full of accidental links.
The notebook writes it as a low-rank operator that is never formed, shows how bad the accidents are, and pulls the estimate towards a simple one by an amount computed from the samples themselves.

**The essence.** A few samples give a low-rank matrix, and a pinch of something simple makes it usable.

**Objectives.** By the end of the chapter you can:
- use a covariance from samples without building it;
- predict how large accidental correlations are for a given number of samples;
- choose between shrinking and tapering.

**Key equations**
- From $M$ samples: $\hat{\gmat{\Sigma}} = \frac{1}{M-1} \tilde{\mat{X}}^\top \tilde{\mat{X}}$ with the centred samples as the rows of $\tilde{\mat{X}}$, of rank at most $M - 1$
- Accidents: the correlation of two unrelated variables scatters around zero by about $\frac{1}{\sqrt{M}}$
- Shrink (Ledoit–Wolf): $(1 - \rho) \hat{\gmat{\Sigma}} + \rho \bar{\sigma}^2 \mat{I}$ with $\bar{\sigma}^2$ the average variance and $\rho$ estimated from the samples, solved with the Woodbury formula of [5.3](#gx-ch5)

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 14.1 | A covariance from a few members: low rank and shrinkage | noun | `ensemble_covariance` (setup) | rank and null space, accidental links, the best amount of shrinking, a solve that never forms the matrix | exists in part, [ensemble Kalman filter](ensemble_kalman.ipynb) + new, on `ensemble_covariance`, `ledoit_wolf_shrinkage` |

**Note on 14.1.** The other repair is to taper the far correlations away, which is 12.5 of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/).

(gx-part-6)=
## Part VI · Put it to work

*Which of the five questions does your problem ask?*

**What it is.**
Three capstones, one for each of the middle parts.
Each starts from a question about the Earth, uses synthetic data with a known truth, and walks from the question to the matrix, from the matrix to its structure, and from there to a method.

**The essence.** Find the question, find the structure, and the method follows.

**Objectives.** By the end of the part you can:
- go from a scientific question to one of the five questions;
- defend the choice between exact, iterative and randomised;
- check a large answer against a small one that you can trust.

| Capstone | What you know about the matrix | Questions it asks | Method |
| --- | --- | --- | --- |
| 15 Land | it only knows its neighbours | solve, diagonal, log-determinant | exact, sparse Cholesky |
| 16 Atmosphere | how to multiply by it | solve, draw | conjugate gradients |
| 17 Ocean | it is large and simple inside | eigenvectors, real columns | sketches |

(gx-ch15)=
### 15 · Land

**Level 1 · sentence.** The whole method on one land record, with the structure in the precision.

**ELI5.**
A satellite maps how green the land is, every week, except where there were clouds.
You want a full map, and you want to know where you are guessing.
A square under a cloud is probably like the squares around it, and like itself last week.
Nobody has to say anything about squares far away, because the neighbours pass the message on.

**What it is.**
A gridded record with holes gets a prior that links each cell only to its neighbours.
The missing cells need no special treatment: they simply add no evidence.
The notebook fits the strength of the links by maximum likelihood, fills the map, and gives an error bar for every cell, all from one sparse factorisation per step.

**The essence.** Put the links in the precision, and a missing value is just a place where nothing is added.

**Objectives.** By the end of the chapter you can:
- build a sparse precision for a grid with a coastline;
- fit its parameters with exact gradients;
- fill the gaps and say where the map is a guess.

**Key equations**
- The posterior: $(\gmat{\Lambda}_x + \frac{1}{\sigma^2} \mat{H}^\top \mat{H}) \gvect{\mu}_{x \mid y} = \frac{1}{\sigma^2} \mat{H}^\top \vect{y}$, with one row in $\mat{H}$ per cell that was seen
- The likelihood needs two log-determinants: $\log \det \gmat{\Lambda}_x$ and $\log \det (\gmat{\Lambda}_x + \frac{1}{\sigma^2} \mat{H}^\top \mat{H})$, as in [6.2](#gx-ch6)
- The error bars: a selected inverse, as in [6.3](#gx-ch6)

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 15.1 | Filling the gaps in a gridded record | sentence | `GaussianMRF` (model) | a precision from a grid, clouds as missing rows, exact gradients, an error bar per cell, a check on hidden cells | new, on `spde_precision`, `sparse_cholesky`, `GaussianMRF` |

(gx-ch16)=
### 16 · Atmosphere

**Level 1 · sentence.** The whole method on one atmospheric analysis, with only products.

**ELI5.**
A forecast gives the wind and temperature everywhere, and it is a little wrong everywhere.
Then ten thousand balloons and satellites report what they saw.
You want to nudge the forecast towards the reports, smoothly, so that one balloon also corrects the air around it.
There are a million numbers to nudge, and the table that says how they go together would fill a building.
You never write that table; you only need to know what it does to a map, and that is "smooth it".

**What it is.**
This is the analysis step of weather forecasting on a toy atmosphere.
The prior covariance is an operator that smooths a field, the observations are sparse, and the only system to solve lives in the space of the observations.
The notebook solves it by conjugate gradients, cuts the steps with a preconditioner, and draws from the result to show its uncertainty.

**The essence.** With a covariance that smooths and a solve among the observations, the state can be as large as you like.

**Objectives.** By the end of the chapter you can:
- write a prior covariance as a recipe, and check that it is symmetric and positive;
- solve in the smaller of the two spaces;
- test the analysis against an exact one on a small grid.

**Key equations**
- The analysis: $\gvect{\mu}_{x \mid y} = \gvect{\mu}_x + \gmat{\Sigma}_x \mat{H}^\top \vect{v}$ with $(\mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon) \vect{v} = \vect{y} - \mat{H} \gvect{\mu}_x$
- The prior as a recipe: $\gmat{\Sigma}_x = \mat{D} \mat{C} \mat{D}$ with standard deviations on the diagonal of $\mat{D}$ and a smoother $\mat{C}$ from [chapter 5](#gx-ch5) or [7](#gx-ch7)
- A check on the result: $\vect{r}^\top {(\mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon)}^{-1} \vect{r}$ with $\vect{r} = \vect{y} - \mat{H} \gvect{\mu}_x$ is about the number of observations when the two covariances are right

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 16.1 | An analysis with a million unknowns | sentence | `linear_gaussian_update` (algorithm) | a covariance as a smoother, a solve among the observations, steps with and without a preconditioner, draws of the analysis | new, on `linear_gaussian_update`, `CGSolver`, `Kronecker` |

(gx-ch17)=
### 17 · Ocean

**Level 1 · sentence.** The whole method on one ocean record, with a random summary of it.

**ELI5.**
Satellites have measured the height of the sea for thirty years, and the files don't fit in your computer.
You suspect that a few slow patterns, like the warm water that sloshes across the Pacific, explain most of it.
You read the files one after the other and add each to a small random summary.
When you have read them all, the patterns are in the summary.
Then you ask which twenty tide gauges would have been enough to see the same thing.

**What it is.**
The capstone finds the leading patterns of a synthetic ocean record that is read in pieces and never held whole.
It checks them against an exact decomposition of a shorter record, and compares its errors with the patterns that were planted.
It ends by choosing a few real places whose series rebuild the rest.

**The essence.** Read the data once or a few times, keep a sketch, and do the exact algebra on that.

**Objectives.** By the end of the chapter you can:
- wrap a record on disk as an operator that only multiplies;
- say how many patterns the data support and how many passes they cost;
- pick stations, and test them on years you left out.

**Key equations**
- A product in pieces: $\mat{A}^\top \mat{Q} = \sum_c \mat{A}_c^\top \mat{Q}_c$ over chunks $c$ of time
- The patterns: $\mat{A} \approx \mat{U}_k \mathrm{diag}(\vect{s}) \mat{V}_k^\top$, with a map in each column of $\mat{V}_k$ and its history in $\mat{U}_k$
- The stations: $\mat{A} \approx \mat{A}_{:,J} \mat{X}$, as in [11.3](#gx-ch11)

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 17.1 | Patterns in a record too big for memory | sentence | `randomized_svd` (primitive) | an operator over files, passes over the data, variance explained, real stations that stand for the rest | new, on `as_linear_operator`, `randomized_svd`, `column_id` |

(gx-left-out)=
## What this page leaves out

These subjects touch gaussx and are taught elsewhere, or not at all, on purpose.

- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** inducing points and variational bounds, expectation propagation, natural gradients, prediction caches and cross-validation. The notebooks [GP on a 2D grid](gp_2d_grid.ipynb), [structured GP](structured_gp.ipynb), [sparse variational GP](sparse_variational_gp.ipynb), [whitened SVGP](whitened_svgp.ipynb), [LOVE cross-validation](love_crossval.ipynb), [expectation propagation](expectation_propagation.ipynb) and [natural-gradient VI](natural_gradient_vi.ipynb) are ported there.
- **Taught in the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/):** kernels, features, landmarks for a regression and gradient descent as a solver. The notebook [kernel regression](kernel_regression.ipynb) is ported there.
- **Left to a filtering series (filterax):** nonlinear, ensemble and particle filters, inflation and localisation.
- **Guides and reference pages, not tutorials:** which solver to use, in [solver strategies](solver_strategies.ipynb), and the [dispatch table](../architecture.md) of every operator and question.
- **Not planned:** direct solvers for unsymmetric sparse matrices, eigenvalues of unsymmetric matrices, tensor networks, and splitting one matrix over many machines.

(gx-issues)=
## Open issues that touch these notebooks

None of them stops a notebook, and each one either limits what a notebook can show or needs a workaround in it.

| For | What is open | Issue |
| --- | --- | --- |
| 5.2 | two Kronecker terms can lose accuracy in float32 when the noise term is a scaled operator | [gaussx#647](https://github.com/jejjohnson/gaussx/issues/647) |
| 7.1 | a Toeplitz covariance is made dense by `gaussian_log_prob` and `sample_mvn` | [gaussx#906](https://github.com/jejjohnson/gaussx/issues/906) |
| 13.4 | a square-root smoother to go with the square-root parallel filter | [gaussx#640](https://github.com/jejjohnson/gaussx/issues/640) |

(gx-examples)=
## Examples

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here.
The notebooks predate the contents, so one can cover a row only in part, and two can share a number.
A notebook that covers several rows is in the sidebar once, and each of those rows links to it.
The eight that [belong to other series](#gx-left-out) are under "Examples outside the series".
