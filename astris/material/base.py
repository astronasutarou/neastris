#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared thermal properties and the abstract reflection interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import isfinite, sin

import numpy as np
from numpy.typing import NDArray

__all__ = ['BaseMaterial']


@dataclass(frozen=True)
class BaseMaterial(ABC):
    """Immutable abstract surface material with thermal properties and a BRDF.

    The BRDF takes incidence and emergence cosines and a relative azimuth.

    Arguments:
        thermal_inertia (float):
            Finite, positive thermal inertia in J/(m²·K·s^0.5).
        specific_heat_capacity (float):
            Specific heat capacity of the material in units of J/(kg·K).
            Defaults to 2000.0 J/(kg·K).
        density (float):
            Density of the material in units of kg/m³.
            Defaults to 700.0 kg/m³.
        albedo (float):
            Dimensionless hemispherical–hemispherical reflectance in
            [0, 1). Defaults to 0.3.
        emissivity (float):
            Dimensionless thermal emissivity in (0, 1].
            Defaults to 0.7.
        opening_angle (float):
            Opening half-angle of spherical-section craters in radians,
            in [0, pi/2]. Zero is flat and pi/2 is hemispherical.
            Keyword-only; defaults to 0.0.
        covering_factor (float):
            Fraction of the facet's projected area covered by crater
            openings, in [0, 1]. Keyword-only; defaults to 0.0.
    """

    thermal_inertia: float
    specific_heat_capacity: float = 2000.0
    density: float = 700.0
    albedo: float = 0.3
    emissivity: float = 0.7
    opening_angle: float = field(default=0.0, kw_only=True)
    covering_factor: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        """Validate the surface thermal and optical properties."""

        for name in (
            'thermal_inertia', 'specific_heat_capacity', 'density',
            'albedo', 'emissivity', 'opening_angle', 'covering_factor',
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar')
            object.__setattr__(self, name, float(value))
        if not isfinite(self.thermal_inertia) or self.thermal_inertia <= 0.0:
            raise ValueError('thermal_inertia must be finite and positive')
        if not 0.0 <= self.albedo < 1.0:
            raise ValueError('albedo must lie in [0, 1)')
        if not 0.0 < self.emissivity <= 1.0:
            raise ValueError('emissivity must lie in (0, 1]')
        if not 0.0 <= self.opening_angle <= np.pi / 2.0:
            raise ValueError('opening_angle must lie in [0, pi/2] radians')
        if not 0.0 <= self.covering_factor <= 1.0:
            raise ValueError('covering_factor must lie in [0, 1]')

    @property
    def effective_emissivity(self) -> float:
        """Return the rough surface's effective emissivity.

        This is emissivity * (1 - fc + fc * (1 - beta) / (1 - S)),
        where fc is covering_factor, S = sin(opening_angle / 2)**2,
        and beta = emissivity * S / (1 - (1 - emissivity) * S) is the
        crater's self-absorption ratio. The result lies in [emissivity, 1].
        """

        s = sin(self.opening_angle / 2.0)**2
        reflected_fraction = (1.0 - self.emissivity) * s
        # (1 - beta) / (1 - S) = 1 / (1 - reflected_fraction).
        return self.emissivity * (
            1.0 + self.covering_factor * reflected_fraction
            / (1.0 - reflected_fraction)
        )

    def beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return dimensionless angular thermal-beaming factors.

        Smooth surfaces have unit beaming factors.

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
                Beaming factors with the broadcast shape of all inputs.

        Raises:
            NotImplementedError:
                Nonzero crater roughness requires a beaming law.
        """

        if self.opening_angle > 0.0 and self.covering_factor > 0.0:
            raise NotImplementedError(
                'a beaming law for crater roughness is not implemented'
            )
        shape = np.broadcast_shapes(
            np.shape(solar_mu), np.shape(observer_mu),
            np.shape(relative_azimuth),
        )
        return np.ones(shape, dtype=np.float64)

    @abstractmethod
    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return the bidirectional reflectance distribution in sr⁻¹.

        Arguments:
            μ_in (NDArray):
                Cosines of the angles between the surface normal and
                the direction toward the incident light source.
            μ_out (NDArray):
                Cosines of the angles between the surface normal and
                the outgoing direction. Must broadcast with μ_in.
            φ (NDArray):
                Signed incident-to-outgoing azimuth differences around
                the surface normal, in [-pi, pi] radians. Must broadcast
                with μ_in and μ_out.

        Returns:
            NDArray:
                BRDF values with the broadcast shape of all three inputs.
        """

        raise NotImplementedError

    @property
    def thermal_conductivity(self) -> float:
        """Return the thermal conductivity in W/(m·K)."""

        return self.thermal_inertia**2 / (
            self.specific_heat_capacity * self.density
        )

    @property
    def thermal_diffusivity(self) -> float:
        """Return the thermal diffusivity in m²/s."""

        return self.thermal_conductivity / (
            self.specific_heat_capacity * self.density
        )

    @property
    def Γ(self) -> float:
        """Alias for thermal_inertia, in J/(m²·K·s^0.5)."""

        return self.thermal_inertia

    @property
    def κ(self) -> float:
        """Alias for thermal_conductivity, in W/(m·K)."""

        return self.thermal_conductivity

    @property
    def cp(self) -> float:
        """Alias for specific_heat_capacity, in J/(kg·K)."""

        return self.specific_heat_capacity

    @property
    def ρ(self) -> float:
        """Alias for density, in kg/m³."""

        return self.density
