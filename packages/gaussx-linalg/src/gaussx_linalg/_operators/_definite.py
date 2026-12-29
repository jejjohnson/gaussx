"""What a sum or a scalar multiple of tagged operators says about its sign.

lineax derives the positive semidefinite tag of c A and A + B from their parts,
but it reads the sign of a Python scalar only, and a scalar that went through
``c * A`` is an array. This module reads concrete arrays too. A traced value is
never assumed to have a sign: whoever knows that a noise variance σ² is
non-negative says so with a tag, or with `gaussx_linalg.add_jitter`.
"""

from __future__ import annotations

import jax
import lineax as lx
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, ArrayLike

from gaussx_linalg._operators._block_diag import BlockDiag
from gaussx_linalg._operators._kronecker import Kronecker
from gaussx_linalg._operators._low_rank_update import _safe_query


def concretely_at_least_zero(
    values: ArrayLike | Array, *, negated: bool = False
) -> bool:
    """Whether every entry is known to be ≥ 0, or ≤ 0 when ``negated``.

    ``False`` for a traced array, and for a complex one.
    """
    if isinstance(values, Tracer) or np.iscomplexobj(values):
        return False
    values = np.asarray(values)
    return bool(np.all(values <= 0 if negated else values >= 0))


def is_known_definite(
    operator: lx.AbstractLinearOperator, *, negative: bool = False
) -> bool:
    """Whether A ⪰ 0 follows from the tags and concrete scalars inside it.

        c A ⪰ 0 for A ⪰ 0, c ≥ 0 or A ⪯ 0, c ≤ 0;   A + B ⪰ 0 for A, B ⪰ 0

    Args:
        operator: Any lineax operator A.
        negative: Ask for A ⪯ 0 instead.

    Returns:
        ``True`` when it follows, ``False`` when nothing is known.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from gaussx_linalg._operators._definite import is_known_definite
        >>> K = lx.MatrixLinearOperator(jnp.eye(2), lx.positive_semidefinite_tag)
        >>> noise = 0.1 * lx.IdentityLinearOperator(K.in_structure())
        >>> is_known_definite(K + noise), is_known_definite(K - noise)
        (True, False)
    """
    known = lx.is_negative_semidefinite if negative else lx.is_positive_semidefinite
    if _safe_query(known, operator):
        return True
    if isinstance(operator, lx.TaggedLinearOperator):
        return is_known_definite(operator.operator, negative=negative)
    if isinstance(operator, lx.NegLinearOperator):
        return is_known_definite(operator.operator, negative=not negative)
    if isinstance(operator, lx.MulLinearOperator | lx.DivLinearOperator):
        inner, scalar = operator.operator, operator.scalar
        if concretely_at_least_zero(scalar):
            return is_known_definite(inner, negative=negative)
        if concretely_at_least_zero(scalar, negated=True):
            return is_known_definite(inner, negative=not negative)
        return False
    if isinstance(operator, lx.AddLinearOperator):
        return is_known_definite(
            operator.operator1, negative=negative
        ) and is_known_definite(operator.operator2, negative=negative)
    if isinstance(operator, lx.DiagonalLinearOperator):
        return all(
            concretely_at_least_zero(part, negated=negative)
            for part in jax.tree.leaves(operator.diagonal)
        )
    if isinstance(operator, BlockDiag) or (
        isinstance(operator, Kronecker) and not negative
    ):
        return all(
            is_known_definite(part, negative=negative) for part in operator.operators
        )
    return False


def with_definite_tag(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    """A, tagged as definite when `is_known_definite` holds and lineax misses it.

    lineax's CG refuses an operator without a definite tag.

    Args:
        operator: The operator A.

    Returns:
        A itself, or A in a `lineax.TaggedLinearOperator`.
    """
    for known, tag, negative in (
        (lx.is_positive_semidefinite, lx.positive_semidefinite_tag, False),
        (lx.is_negative_semidefinite, lx.negative_semidefinite_tag, True),
    ):
        if _safe_query(known, operator):
            return operator
        if is_known_definite(operator, negative=negative):
            return lx.TaggedLinearOperator(operator, tag)
    return operator
