"""Layer-0 linear algebra built on the primitives: compound solves and products.

Woodbury, Schur-complement, tridiagonal, Lyapunov and Kronecker-sum solves,
covariance sandwiches, traces of products, the (selected) diagonal of an
inverse and a jittered Cholesky. The functions are generic: A and B are
square operators, L a lower Cholesky factor, D a diagonal, I the identity,
U and V low-rank factors, and Σ a covariance; each module says which letters
it uses.
"""

from gaussx_linalg._linalg._cholesky_append import PaddedCholesky, cholesky_append
from gaussx_linalg._linalg._diag_inv import (
    diag_inv,
    diag_inv_structured,
    diag_inv_with_info,
)
from gaussx_linalg._linalg._eigen_factorization import (
    EigenDecomposition,
    kronecker_sum_solve,
)
from gaussx_linalg._linalg._gauss_newton import (
    gauss_newton_operator,
    gauss_newton_precision,
)
from gaussx_linalg._linalg._hadamard import hadamard_product
from gaussx_linalg._linalg._hessian import hessian_operator
from gaussx_linalg._linalg._linalg import (
    cov_transform,
    diag_conditional_variance,
    sandwich,
    solve_columns,
    solve_matrix,
    solve_rows,
    trace_product,
)
from gaussx_linalg._linalg._lyapunov import discrete_lyapunov_solve
from gaussx_linalg._linalg._mixed_precision import stable_squared_distances
from gaussx_linalg._linalg._project import project
from gaussx_linalg._linalg._quadratic import add_jitter, quadratic_form
from gaussx_linalg._linalg._safe_cholesky import (
    SafeCholeskyInfo,
    safe_cholesky,
    safe_cholesky_with_info,
)
from gaussx_linalg._linalg._schur import conditional_variance, schur_complement
from gaussx_linalg._linalg._selected_inverse import selected_inverse
from gaussx_linalg._linalg._symmetrize import symmetrize
from gaussx_linalg._linalg._tridiagonal import (
    tridiagonal_solve,
    tridiagonal_solve_batched,
)
from gaussx_linalg._linalg._udl import UDLDecomposition, udl_decomposition
from gaussx_linalg._linalg._woodbury import woodbury_solve


__all__ = [
    "EigenDecomposition",
    "PaddedCholesky",
    "SafeCholeskyInfo",
    "UDLDecomposition",
    "add_jitter",
    "cholesky_append",
    "conditional_variance",
    "cov_transform",
    "diag_conditional_variance",
    "diag_inv",
    "diag_inv_structured",
    "diag_inv_with_info",
    "discrete_lyapunov_solve",
    "gauss_newton_operator",
    "gauss_newton_precision",
    "hadamard_product",
    "hessian_operator",
    "kronecker_sum_solve",
    "project",
    "quadratic_form",
    "safe_cholesky",
    "safe_cholesky_with_info",
    "sandwich",
    "schur_complement",
    "selected_inverse",
    "solve_columns",
    "solve_matrix",
    "solve_rows",
    "stable_squared_distances",
    "symmetrize",
    "trace_product",
    "tridiagonal_solve",
    "tridiagonal_solve_batched",
    "udl_decomposition",
    "woodbury_solve",
]
