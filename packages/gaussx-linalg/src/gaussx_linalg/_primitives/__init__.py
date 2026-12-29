"""Layer 0 primitives: pure functions of an operator A with structural dispatch.

The structured primitives (solve A x = b, log det A, the Cholesky factor L
with A = L Lᵀ, diag(A), tr(A), ‖A‖_F, A^½, A⁻¹, the eigendecomposition
A = Q diag(γ) Qᵀ, the SVD and root decompositions A ≈ R Rᵀ) take the first
``isinstance`` rule that matches A's structure before any dense fallback.
The package also holds submatrix extraction.
"""

from gaussx_linalg._primitives._cholesky import DenseFallbackWarning, cholesky
from gaussx_linalg._primitives._curvature_diag import (
    ggn_diagonal,
    hutchinson_hessian_diag,
)
from gaussx_linalg._primitives._diag import diag, diag_with_info
from gaussx_linalg._primitives._eig import (
    EigInfo,
    eig,
    eig_with_info,
    eigh_generalized,
    eigvals,
)
from gaussx_linalg._primitives._estimate import EstimateInfo
from gaussx_linalg._primitives._frobenius import frobenius_norm
from gaussx_linalg._primitives._inv import InverseOperator, inv
from gaussx_linalg._primitives._inv_quad_logdet import inv_quad_logdet
from gaussx_linalg._primitives._logdet import cholesky_logdet, logdet, pseudo_logdet
from gaussx_linalg._primitives._matrix_function import (
    MatrixFunctionInfo,
    expm_multiply,
    matrix_function,
    matrix_function_with_info,
)
from gaussx_linalg._primitives._root import (
    RootDecomposition,
    root_decomposition,
    root_inv_decomposition,
)
from gaussx_linalg._primitives._solve import solve
from gaussx_linalg._primitives._sqrt import (
    SqrtOperator,
    SumOfKroneckersSqrt,
    sqrt,
)
from gaussx_linalg._primitives._sqrt_matmul import (
    estimate_spectral_bounds,
    sqrt_inv_matmul,
    sqrt_matmul,
)
from gaussx_linalg._primitives._submatrix import submatrix
from gaussx_linalg._primitives._svd import SVDInfo, svd, svd_with_info
from gaussx_linalg._primitives._trace import trace, trace_and_diag, trace_with_info


__all__ = [
    "DenseFallbackWarning",
    "EigInfo",
    "EstimateInfo",
    "InverseOperator",
    "MatrixFunctionInfo",
    "RootDecomposition",
    "SVDInfo",
    "SqrtOperator",
    "SumOfKroneckersSqrt",
    "cholesky",
    "cholesky_logdet",
    "diag",
    "diag_with_info",
    "eig",
    "eig_with_info",
    "eigh_generalized",
    "eigvals",
    "estimate_spectral_bounds",
    "expm_multiply",
    "frobenius_norm",
    "ggn_diagonal",
    "hutchinson_hessian_diag",
    "inv",
    "inv_quad_logdet",
    "logdet",
    "matrix_function",
    "matrix_function_with_info",
    "pseudo_logdet",
    "root_decomposition",
    "root_inv_decomposition",
    "solve",
    "sqrt",
    "sqrt_inv_matmul",
    "sqrt_matmul",
    "submatrix",
    "svd",
    "svd_with_info",
    "trace",
    "trace_and_diag",
    "trace_with_info",
]
