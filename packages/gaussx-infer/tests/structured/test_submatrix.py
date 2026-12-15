"""Tests for the structured submatrix primitive."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_infer import conditional
from gaussx_linalg import LowRankUpdate
from gaussx_linalg._testing import tree_allclose


def _low_rank(key, *, general=False):
    k1, k2, k3 = jr.split(key, 3)
    U = jr.normal(k1, (9, 3))
    V = jr.normal(k2, (9, 3)) if general else None
    base = lx.DiagonalLinearOperator(jr.uniform(k3, (9,)) + 0.1)
    return LowRankUpdate(base, U, jnp.array([1.0, 0.5, 2.0]), V)


def _forbid_as_matrix(monkeypatch, *classes):
    for cls in classes:

        def _forbidden(self, cls=cls):
            raise AssertionError(f"{cls.__name__}.as_matrix called")

        monkeypatch.setattr(cls, "as_matrix", _forbidden)


@pytest.mark.slow
def test_conditional_low_rank_does_not_materialise(monkeypatch):
    op = _low_rank(jr.key(0))
    loc = jnp.zeros(9)
    obs_idx, obs_values = jnp.array([3, 6]), jnp.array([0.5, -0.5])
    dense = lx.MatrixLinearOperator(op.as_matrix(), lx.positive_semidefinite_tag)
    mean_ref, cov_ref = conditional(loc, dense, obs_idx, obs_values)
    _forbid_as_matrix(monkeypatch, LowRankUpdate)
    mean, cov = conditional(loc, op, obs_idx, obs_values)
    monkeypatch.undo()
    assert tree_allclose(mean, mean_ref)
    assert tree_allclose(cov.as_matrix(), cov_ref.as_matrix())
