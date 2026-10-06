#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scenes for general surface meshes with mutual facet occultation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .base import BaseScene

__all__ = ['Scene']


def _solar_fourier_parameters(
    m: int, visibility: NDArray, cosmu: NDArray
) -> tuple[NDArray, NDArray]:
    """Return amplitudes and phases of visibility-weighted solar heating.

    The sampled illumination is visibility * max(cosmu, 0). Its series
    is a_0 / 2 + sum(a_k * cos(k * spin_phase - delta_k), k=1,...,m).
    Samples cover one rotation at spin_phase = 2*pi*j/P for j=0,...,P-1,
    excluding the repeated endpoint. The zeroth coefficient is twice
    the mean illumination.

    Arguments:
        m (int):
            Nonnegative maximum harmonic order.
        visibility (NDArray):
            Finite visible fractions in [0, 1] with shape (N, P), as
            returned by Raycaster.evaluate. P must be at least 2*m + 1.
        cosmu (NDArray):
            Finite signed solar-incidence cosines with shape (N, P), as
            returned by solar_cosmu at the same spin phases and in the
            same facet order. Negative cosines contribute no heating.

    Returns:
        tuple[NDArray, NDArray]:
            Nonnegative dimensionless amplitudes and phases in radians,
            each with shape (N, m + 1). Columns are orders 0 through m.
            Phases lie in [-pi, pi] and are independent for each order.
            Order zero and zero-amplitude terms have phase zero.
    """
    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise TypeError('m must be an integer')
    if m < 0:
        raise ValueError('m must be nonnegative')
    m = int(m)

    visibility = np.asarray(visibility, dtype=np.float64)
    cosmu = np.asarray(cosmu, dtype=np.float64)
    if visibility.ndim != 2 or cosmu.shape != visibility.shape:
        raise ValueError(
            'visibility and cosmu must have the same shape (N, P)'
        )
    if not np.all(np.isfinite(visibility)) or np.any(
        (visibility < 0.0) | (visibility > 1.0)
    ):
        raise ValueError('visibility must contain finite fractions in [0, 1]')
    if not np.all(np.isfinite(cosmu)):
        raise ValueError('cosmu must contain only finite cosines')
    if visibility.shape[1] < 2 * m + 1:
        raise ValueError('at least 2*m + 1 samples are required')

    illumination = visibility * np.maximum(cosmu, 0.0)
    spectrum = np.fft.rfft(illumination, axis=1, norm='forward')[:, :m + 1]
    amplitude = 2.0 * np.abs(spectrum)
    # cos(k*phase - delta) has complex coefficient a_k * exp(-i*delta) / 2.
    phase = np.where(amplitude == 0.0, 0.0, -np.angle(spectrum))
    phase[:, 0] = 0.0
    return amplitude, phase


@dataclass(frozen=True, eq=False)
class Scene(BaseScene):
    """Abstract scene for a general surface mesh.

    Heating harmonics and observer visibility must be supplied before
    this class can be instantiated. Arguments are the same as BaseScene.
    """
