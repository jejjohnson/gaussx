"""Preconditioners: approximate inverses M⁻¹ ≈ A⁻¹ for iterative solvers.

A conjugate-gradient (CG) solve of A x = b applies M⁻¹ to each residual r_j,
z_j = M⁻¹ r_j. Each preconditioner here builds M⁻¹ as a PSD lineax operator:
Jacobi (M = diag(A)), a rank-k randomized Nyström approximation, a rank-k
pivoted partial Cholesky factor, a FITC Nyström-plus-diagonal approximation,
the closed form of a full grid with even noise, or an approximate inverse
supplied by the caller.
"""

from gaussx_linalg._preconditioners._base import AbstractPreconditioner
from gaussx_linalg._preconditioners._fitc import FITCPreconditioner
from gaussx_linalg._preconditioners._jacobi import JacobiPreconditioner
from gaussx_linalg._preconditioners._kronecker_noise import KroneckerNoisePreconditioner
from gaussx_linalg._preconditioners._nystrom import NystromPreconditioner
from gaussx_linalg._preconditioners._operator import OperatorPreconditioner
from gaussx_linalg._preconditioners._partial_cholesky import (
    PartialCholeskyPreconditioner,
)


__all__ = [
    "AbstractPreconditioner",
    "FITCPreconditioner",
    "JacobiPreconditioner",
    "KroneckerNoisePreconditioner",
    "NystromPreconditioner",
    "OperatorPreconditioner",
    "PartialCholeskyPreconditioner",
]
