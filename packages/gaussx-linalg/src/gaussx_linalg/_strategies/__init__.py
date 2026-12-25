"""Solver strategies: how A x = b and log det A are computed, never what.

A is a square N × N operator (M × N for least squares), b the right-hand side
and x the solution. A strategy pairs a solve with a log-determinant, so the
same model code runs with a direct factorisation, conjugate gradients (CG),
MINRES, LSMR or a stochastic Lanczos quadrature (SLQ) estimate.
"""

from gaussx_linalg._strategies._auto import AutoSolver
from gaussx_linalg._strategies._base import (
    AbstractLogdetStrategy,
    AbstractSolverStrategy,
    AbstractSolveStrategy,
)
from gaussx_linalg._strategies._bbmm import BBMMSolver
from gaussx_linalg._strategies._cg import CGSolver
from gaussx_linalg._strategies._compose import compose_solver
from gaussx_linalg._strategies._composed import ComposedSolver
from gaussx_linalg._strategies._dense import DenseSolver
from gaussx_linalg._strategies._dual_descent import (
    DualDescentResult,
    StochasticDualDescentSolver,
    stochastic_dual_descent,
)
from gaussx_linalg._strategies._keyed import KeyedSolver
from gaussx_linalg._strategies._lineax import LineaxSolver
from gaussx_linalg._strategies._lsmr import LSMRSolver
from gaussx_linalg._strategies._minres import MINRESSolver
from gaussx_linalg._strategies._multigrid import (
    AbstractSmoother,
    MultigridLevel,
    MultigridPreconditioner,
    MultigridSolver,
    WeightedJacobi,
    galerkin_levels,
)
from gaussx_linalg._strategies._nystrom_logdet import NystromLogdet
from gaussx_linalg._strategies._precond_cg import PreconditionedCGSolver
from gaussx_linalg._strategies._sketch_precond import (
    SketchAndPrecondLSMR,
    sketch_and_solve,
)
from gaussx_linalg._strategies._slq_logdet import (
    DenseLogdet,
    IndefiniteSLQLogdet,
    SLQLogdet,
)
from gaussx_linalg._strategies._sparse_cholesky import SparseCholeskySolver


__all__ = [
    "AbstractLogdetStrategy",
    "AbstractSmoother",
    "AbstractSolveStrategy",
    "AbstractSolverStrategy",
    "AutoSolver",
    "BBMMSolver",
    "CGSolver",
    "ComposedSolver",
    "DenseLogdet",
    "DenseSolver",
    "DualDescentResult",
    "IndefiniteSLQLogdet",
    "KeyedSolver",
    "LSMRSolver",
    "LineaxSolver",
    "MINRESSolver",
    "MultigridLevel",
    "MultigridPreconditioner",
    "MultigridSolver",
    "NystromLogdet",
    "PreconditionedCGSolver",
    "SLQLogdet",
    "SketchAndPrecondLSMR",
    "SparseCholeskySolver",
    "StochasticDualDescentSolver",
    "WeightedJacobi",
    "compose_solver",
    "galerkin_levels",
    "sketch_and_solve",
    "stochastic_dual_descent",
]
