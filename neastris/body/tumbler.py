#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rigid-body inertia and rotation with angular momentum along model +z."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .base import Body

__all__ = ['TumblingBody']


@dataclass(frozen=True, eq=False)
class TumblingBody(Body):
    """Immutable body with a full, body-fixed inertia tensor.

    The tensor is taken about the center of mass and expressed in the
    same initial coordinates as the facets. Initial body and model
    coordinates coincide. Angular momentum points along model +z.

    Arguments:
        facets (Sequence[Facet]):
            Initial surface geometry, as for Body.
        material (BaseMaterial):
            Surface material, as for Body.
        rotation_period (float):
            Finite, positive period in seconds.
        inertia_tensor (ArrayLike):
            Physical symmetric, positive-definite matrix with shape
            (3, 3), about the center of mass. Its overall scale does
            not affect the rotational motion. Keyword-only.
    """

    inertia_tensor: ArrayLike = field(kw_only=True)

    def __post_init__(self) -> None:
        """Initialize immutable geometry and body-fixed inertia."""

        super().__post_init__()
        tensor = np.array(self.inertia_tensor, dtype=np.float64, copy=True)
        if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
            raise ValueError('inertia_tensor must be a finite (3, 3) matrix')
        if not np.allclose(tensor, tensor.T, rtol=1e-12, atol=0.0):
            raise ValueError('inertia_tensor must be symmetric')
        tensor = (tensor + tensor.T) / 2.0
        moments = np.linalg.eigvalsh(tensor)
        if moments[0] <= 0.0:
            raise ValueError('inertia_tensor must be positive definite')
        if moments[2] > moments[0] + moments[1] + 1e-12 * moments[2]:
            raise ValueError('principal moments must satisfy triangle bounds')
        tensor.setflags(write=False)
        object.__setattr__(self, 'inertia_tensor', tensor)
