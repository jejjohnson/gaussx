"""Tests for gaussx_linalg.diag with structural dispatch."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from gaussx_linalg._operators import (
    DiagonalizedOperator,
    Toeplitz,
    circulant,
    circulant_from_symbol,
)
from gaussx_linalg._primitives import diag
from gaussx_linalg._testing import tree_allclose


def test_diag_diagonal(getkey):
    d = jr.normal(getkey(), (4,))
    op = lx.DiagonalLinearOperator(d)
    assert tree_allclose(diag(op), d)


def _forbid_as_matrix(monkeypatch, cls):
    def _forbidden(self):
        raise AssertionError(f"{cls.__name__}.as_matrix called")

    monkeypatch.setattr(cls, "as_matrix", _forbidden)


def test_diag_toeplitz_is_constant(monkeypatch):
    """A symmetric Toeplitz matrix has the constant diagonal c[0] (gh-373)."""
    op = Toeplitz(jnp.array([2.0, 0.5, 0.25, 0.125]))
    expected = jnp.diag(op.as_matrix())
    _forbid_as_matrix(monkeypatch, Toeplitz)
    result = diag(op)
    monkeypatch.undo()
    assert jnp.array_equal(result, expected)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda: circulant(jnp.array([3.0, 1.0, 0.5, 1.0]), symmetric=True),
            id="circulant_even",
        ),
        pytest.param(
            lambda: circulant(jnp.array([3.0, 1.0, 0.5, 0.2, -0.4])), id="circulant"
        ),
        pytest.param(
            lambda: circulant_from_symbol(jnp.fft.fftn(jr.normal(jr.key(0), (3, 4)))),
            id="symbol_2d",
        ),
    ],
)
def test_diag_fft_diagonalised_is_constant(monkeypatch, build):
    """``F⁻¹ diag(λ) F`` has the constant diagonal ``mean(λ)`` (gh-373)."""
    op = build()
    expected = jnp.diag(op.as_matrix())
    _forbid_as_matrix(monkeypatch, DiagonalizedOperator)
    result = diag(op)
    monkeypatch.undo()
    assert tree_allclose(result, expected)
