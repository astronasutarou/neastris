#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared thermal properties and abstract surface interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite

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
            [0, 1). Defaults to 0.15.
        emissivity (float):
            Dimensionless thermal emissivity in (0, 1].
            Defaults to 0.85.
    """

    thermal_inertia: float
    specific_heat_capacity: float = 2000.0
    density: float = 700.0
    albedo: float = 0.15
    emissivity: float = 0.85

    def __post_init__(self) -> None:
        """Validate the surface thermal and optical properties."""

        for name in (
            'thermal_inertia',
            'specific_heat_capacity',
            'density',
            'albedo',
            'emissivity',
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

    @property
    @abstractmethod
    def effective_emissivity(self) -> float:
        """Return the surface model's dimensionless effective emissivity."""

        raise NotImplementedError

    @property
    @abstractmethod
    def covering_factor(self) -> float:
        """Return the crater covering factor."""

        raise NotImplementedError

    @abstractmethod
    def shadowing_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return the shadowing factor for the given geometry."""

        raise NotImplementedError

    @abstractmethod
    def projected_beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        normalized_thermal_parameter: NDArray,
        wavelength: NDArray,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return dimensionless projected thermal-beaming factors."""

        raise NotImplementedError

    @abstractmethod
    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return the bidirectional reflectance distribution in sr⁻¹."""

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
