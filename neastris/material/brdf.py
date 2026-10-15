#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""BRDF mixins for surface reflection laws."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import NDArray

__all__ = ['LambertBRDF', 'LommelSeeligerBRDF', 'LSLBRDF']


# Hemispherical–hemispherical reflectance of LS with coefficient one.
_LS_MEAN_REFLECTANCE = 2.0 * (1.0 - np.log(2.0)) / 3.0


def _warn_ls_reflectance(albedo: float, lambert_fraction: float = 0.0) -> None:
    """Warn if the grazing-incidence reflectance exceeds one."""

    limit = 1.0 / (
        lambert_fraction
        + (1.0 - lambert_fraction) / (2.0 * _LS_MEAN_REFLECTANCE)
    )
    if albedo > limit:
        warnings.warn(
            f'albedo exceeds {limit} for this reflection law; '
            'directional–hemispherical reflectance can exceed one',
            UserWarning,
            stacklevel=4,
        )


class LambertBRDF:
    """Mixin providing a constant Lambert BRDF of albedo / pi.

    Uses the material's validated albedo.
    """

    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return albedo / pi, independent of the incident and outgoing angles.

        Arguments:
            μ_in (NDArray):
                Cosines of the incidence angles.
            μ_out (NDArray):
                Cosines of the emergence angles. Must broadcast with μ_in.
            φ (NDArray):
                Signed relative azimuths in radians, ignored by this law.
                Must broadcast with μ_in and μ_out.

        Returns:
            NDArray:
                Constant BRDF values in sr⁻¹, with the broadcast shape
                of all three inputs.
        """

        return np.full(
            np.broadcast_shapes(μ_in.shape, μ_out.shape, φ.shape),
            self.albedo / np.pi,
        )


class LommelSeeligerBRDF:
    """Mixin providing a normalized Lommel-Seeliger reflection law.

    Uses the material's validated albedo. The LS coefficient is albedo / C,
    where C = 2 * (1 - ln(2)) / 3. Albedo values above 2 * C emit UserWarning
    because directional–hemispherical reflectance can exceed one.
    """

    def __post_init__(self) -> None:
        """Check directional reflectance after shared material validation."""

        super().__post_init__()
        _warn_ls_reflectance(self.albedo)

    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return albedo / (4 pi C (μ_in + μ_out)) in sr⁻¹.

        C = 2 * (1 - ln(2)) / 3 normalizes the hemispherical–hemispherical
        reflectance to albedo.

        Arguments:
            μ_in (NDArray):
                Nonnegative cosines of the incidence angles.
            μ_out (NDArray):
                Nonnegative cosines of the emergence angles. Must
                broadcast with μ_in, with μ_in + μ_out > 0.
            φ (NDArray):
                Signed relative azimuths in radians, ignored by this law.
                Must broadcast with μ_in and μ_out.

        Returns:
            NDArray:
                BRDF values with the broadcast shape of all three inputs.
        """

        μ_in, μ_out, _ = np.broadcast_arrays(μ_in, μ_out, φ)
        coefficient = self.albedo / _LS_MEAN_REFLECTANCE
        return np.asarray(coefficient / (4.0 * np.pi) / (μ_in + μ_out))


@dataclass(frozen=True)
class LSLBRDF:
    """Mixin providing mixed Lambert and Lommel-Seeliger reflection.

    Both components have hemispherical–hemispherical reflectance equal
    to the material's validated albedo. Albedo values above
    1 / (f + (1 - f) / (2 * C)) emit UserWarning because
    directional–hemispherical reflectance can exceed one.
    Here f is lambert_fraction and C = 2 * (1 - ln(2)) / 3.

    Arguments:
        lambert_fraction (float):
            Weight of the normalized Lambert BRDF in [0, 1]. The
            normalized Lommel-Seeliger weight is 1 - lambert_fraction.
            Defaults to 0.1.
    """

    lambert_fraction: float = 0.1

    def __post_init__(self) -> None:
        """Validate the mixing fraction and check directional reflectance."""

        super().__post_init__()
        fraction = np.asarray(self.lambert_fraction, dtype=np.float64)
        if fraction.ndim != 0:
            raise ValueError('lambert_fraction must be a scalar')
        object.__setattr__(self, 'lambert_fraction', float(fraction))
        if not 0.0 <= self.lambert_fraction <= 1.0:
            raise ValueError('lambert_fraction must lie in [0, 1]')
        _warn_ls_reflectance(self.albedo, self.lambert_fraction)

    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return f * Lambert + (1 - f) * Lommel-Seeliger, in sr⁻¹.

        Both components have hemispherical–hemispherical reflectance
        equal to albedo. The mixing weight f is lambert_fraction.

        Arguments:
            μ_in (NDArray):
                Nonnegative cosines of the incidence angles.
            μ_out (NDArray):
                Nonnegative cosines of the emergence angles. Must
                broadcast with μ_in. Their sum must be positive unless
                lambert_fraction is 1.
            φ (NDArray):
                Signed relative azimuths in radians, ignored by this law.
                Must broadcast with μ_in and μ_out.

        Returns:
            NDArray:
                Mixed BRDF values with the broadcast shape of all
                three inputs.
        """

        μ_in, μ_out, _ = np.broadcast_arrays(μ_in, μ_out, φ)
        fraction = self.lambert_fraction
        if fraction == 1.0:
            return np.full(
                np.broadcast_shapes(μ_in.shape, μ_out.shape),
                self.albedo / np.pi,
            )
        return np.asarray(
            (self.albedo / np.pi / 4.0)
            * (
                4.0 * fraction
                + (1.0 - fraction) / _LS_MEAN_REFLECTANCE / (μ_in + μ_out)
            )
        )
