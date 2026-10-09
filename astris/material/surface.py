#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Surface roughness models."""

from dataclasses import dataclass
from math import sin

import numpy as np
from numpy.typing import NDArray

__all__ = ['SmoothSurface', 'CraterSurface']


class SmoothSurface:
    """Mixin representing a smooth surface."""

    @property
    def effective_emissivity(self) -> float:
        """Return the material's intrinsic emissivity."""

        return self.emissivity

    def beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return unit angular thermal-beaming factors.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun.
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians. All inputs must broadcast.

        Returns:
            NDArray:
                Ones with the broadcast shape of all inputs.
        """

        shape = np.broadcast_shapes(
            np.shape(solar_mu),
            np.shape(observer_mu),
            np.shape(relative_azimuth),
        )
        return np.ones(shape, dtype=np.float64)


@dataclass(frozen=True, kw_only=True)
class CraterSurface:
    """Mixin representing spherical-section crater roughness.

    Uses the material's validated emissivity.

    Arguments:
        opening_angle (float):
            Opening half-angle of spherical-section craters in radians,
            in [0, pi/2]. Zero is flat and pi/2 is hemispherical.
            Defaults to 0.0.
        covering_factor (float):
            Fraction of the facet's projected area covered by crater
            openings, in [0, 1]. Defaults to 0.0.
            Both arguments are keyword-only.
    """

    opening_angle: float = 0.0
    covering_factor: float = 0.0

    def __post_init__(self) -> None:
        """Validate crater opening and coverage parameters."""

        super().__post_init__()
        for name in ('opening_angle', 'covering_factor'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar')
            object.__setattr__(self, name, float(value))
        if not 0.0 <= self.opening_angle <= np.pi / 2.0:
            raise ValueError('opening_angle must lie in [0, pi/2] radians')
        if not 0.0 <= self.covering_factor <= 1.0:
            raise ValueError('covering_factor must lie in [0, 1]')

    @property
    def effective_emissivity(self) -> float:
        """Return the cratered surface's effective emissivity.

        This is emissivity * (1 - fc + fc * (1 - beta) / (1 - S)),
        where fc is covering_factor, S = sin(opening_angle / 2)**2,
        and beta = emissivity * S / (1 - (1 - emissivity) * S) is the
        crater's self-absorption ratio. The result lies in [emissivity, 1].
        """

        s = sin(self.opening_angle / 2.0) ** 2
        reflected_fraction = (1.0 - self.emissivity) * s
        # (1 - beta) / (1 - S) = 1 / (1 - reflected_fraction).
        return self.emissivity * (
            1.0
            + self.covering_factor
            * reflected_fraction
            / (1.0 - reflected_fraction)
        )

    def beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return unit angular thermal-beaming factors.

        A unit factor is used as a temporary approximation for craters.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun.
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians. All inputs must broadcast.

        Returns:
            NDArray:
                Ones with the broadcast shape of all inputs.
        """

        shape = np.broadcast_shapes(
            np.shape(solar_mu),
            np.shape(observer_mu),
            np.shape(relative_azimuth),
        )
        return np.ones(shape, dtype=np.float64)
