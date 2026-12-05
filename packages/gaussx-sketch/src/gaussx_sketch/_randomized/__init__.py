"""GaussX randomized linear algebra: range finders, low-rank factorisations, CUR.

Each method reaches an M × N operator A only through matvecs, or a PSD matrix only
through its diagonal and some columns, so A is never materialised to sketch it.
"""

from gaussx_sketch._randomized._interpolative import CUR, ColumnID, column_id, cur
from gaussx_sketch._randomized._nystrom import nystrom_factors
from gaussx_sketch._randomized._range_finder import qb, range_finder
from gaussx_sketch._randomized._rpcholesky import pivoted_cholesky, rp_cholesky
from gaussx_sketch._randomized._svd import randomized_eigh, randomized_svd


__all__ = [
    "CUR",
    "ColumnID",
    "column_id",
    "cur",
    "nystrom_factors",
    "pivoted_cholesky",
    "qb",
    "randomized_eigh",
    "randomized_svd",
    "range_finder",
    "rp_cholesky",
]
