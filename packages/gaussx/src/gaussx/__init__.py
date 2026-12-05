"""Structured linear algebra and Gaussian primitives for JAX.

The names of `gaussx_sketch`, `gaussx_linalg` and `gaussx_infer` under one
import. This package holds no code of its own.
"""

import gaussx_infer as _infer
import gaussx_linalg as _linalg
import gaussx_sketch as _sketch
from gaussx_infer import *
from gaussx_linalg import *
from gaussx_sketch import *


__version__ = "0.10.0"  # x-release-please-version

__all__ = [*_sketch.__all__, *_linalg.__all__, *_infer.__all__]


# The NumPyro distribution classes moved to the pyrox-gauss package;
# accessing one raises an AttributeError that says where it went.
_MOVED_TO_PYROX_GAUSS = frozenset(
    {
        "AbstractMultivariateNormal",
        "MultivariateNormal",
        "MultivariateNormalPrecision",
        "MarkovGaussian",
        "LGSSM",
        "MaskedLGSSM",
        "LGSSMFactory",
    }
)


def __getattr__(name: str):
    if name in _MOVED_TO_PYROX_GAUSS:
        raise AttributeError(
            f"module 'gaussx' has no attribute {name!r}: it moved to the "
            f"pyrox-gauss package. Use `from pyrox_gauss import {name}` "
            f"(pip install pyrox-gauss)."
        )
    raise AttributeError(f"module 'gaussx' has no attribute {name!r}")
