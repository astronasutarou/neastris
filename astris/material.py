#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Surface thermal properties and reflection models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

__all__ = [
    'BaseMaterial',
    'LambertMaterial',
    'LommelSeeligerMaterial',
    'LSLMaterial',
]


@dataclass(frozen=True)
class BaseMaterial(ABC):
    """Immutable abstract surface material with thermal properties and a BRDF.

    Reflection depends on incidence and emergence cosines; azimuthal
    dependence is omitted.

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
            Dimensionless single-scattering reflectivity in [0, 1).
            Defaults to 0.3.
        emissivity (float):
            Dimensionless thermal emissivity in (0, 1].
            Defaults to 0.7.
    """

    thermal_inertia: float
    specific_heat_capacity: float = 2000.0
    density: float = 700.0
    albedo: float = 0.3
    emissivity: float = 0.7

    def __post_init__(self) -> None:
        """Validate the surface thermal and optical properties."""

        for name in (
            'thermal_inertia', 'specific_heat_capacity', 'density',
            'albedo', 'emissivity',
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

    @abstractmethod
    def brdf(self, μ_in: NDArray, μ_out: NDArray) -> NDArray:
        """Return the bidirectional reflectance distribution in sr⁻¹.

        Arguments:
            μ_in (NDArray):
                Cosines of the angles between the surface normal and
                the direction toward the incident light source.
            μ_out (NDArray):
                Cosines of the angles between the surface normal and
                the outgoing direction. Must broadcast with μ_in.

        Returns:
            NDArray:
                BRDF values with the broadcast shape of μ_in and μ_out.
                Azimuthal dependence is omitted.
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


@dataclass(frozen=True)
class LambertMaterial(BaseMaterial):
    """Surface material with a constant Lambert BRDF of albedo / pi.

    Thermal properties and constructor arguments follow BaseMaterial.
    """

    def brdf(self, μ_in: NDArray, μ_out: NDArray) -> NDArray:
        """Return albedo / pi, independent of the incident and outgoing angles.

        Arguments:
            μ_in (NDArray):
                Cosines of the incidence angles.
            μ_out (NDArray):
                Cosines of the emergence angles. Must broadcast with μ_in.

        Returns:
            NDArray:
                Constant BRDF values in sr⁻¹, with the broadcast shape
                of μ_in and μ_out.
        """

        return np.full(
            np.broadcast_shapes(μ_in.shape, μ_out.shape), self.albedo / np.pi
        )


@dataclass(frozen=True)
class LommelSeeligerMaterial(BaseMaterial):
    """Surface material with a Lommel-Seeliger reflection law.

    Thermal properties and constructor arguments follow BaseMaterial.
    """

    def brdf(self, μ_in: NDArray, μ_out: NDArray) -> NDArray:
        """Return albedo / (4 pi (μ_in + μ_out)) in sr⁻¹.

        Arguments:
            μ_in (NDArray):
                Nonnegative cosines of the incidence angles.
            μ_out (NDArray):
                Nonnegative cosines of the emergence angles. Must
                broadcast with μ_in, with μ_in + μ_out > 0.

        Returns:
            NDArray:
                BRDF values with the broadcast shape of μ_in and μ_out.
        """

        return np.asarray(self.albedo / (4.0 * np.pi) / (μ_in + μ_out))


@dataclass(frozen=True)
class LSLMaterial(BaseMaterial):
    """Surface material mixing Lambert and Lommel-Seeliger reflection.

    Other constructor arguments follow BaseMaterial.

    Arguments:
        lambert_fraction (float):
            Weight of the Lambert BRDF in [0, 1]. The Lommel-Seeliger
            weight is 1 - lambert_fraction. Defaults to 0.025.
    """

    lambert_fraction: float = 0.025

    def __post_init__(self) -> None:
        """Validate thermal properties and the reflection mixing fraction."""

        super().__post_init__()
        fraction = np.asarray(self.lambert_fraction, dtype=np.float64)
        if fraction.ndim != 0:
            raise ValueError('lambert_fraction must be a scalar')
        object.__setattr__(self, 'lambert_fraction', float(fraction))
        if not 0.0 <= self.lambert_fraction <= 1.0:
            raise ValueError('lambert_fraction must lie in [0, 1]')

    def brdf(self, μ_in: NDArray, μ_out: NDArray) -> NDArray:
        """Return f * Lambert + (1 - f) * Lommel-Seeliger, in sr⁻¹.

        The mixing weight f is lambert_fraction.

        Arguments:
            μ_in (NDArray):
                Nonnegative cosines of the incidence angles.
            μ_out (NDArray):
                Nonnegative cosines of the emergence angles. Must
                broadcast with μ_in. Their sum must be positive unless
                lambert_fraction is 1.

        Returns:
            NDArray:
                Mixed BRDF values with the broadcast shape of μ_in and
                μ_out.
        """

        fraction = self.lambert_fraction
        if fraction == 1.0:
            return np.full(
                np.broadcast_shapes(μ_in.shape, μ_out.shape),
                self.albedo / np.pi,
            )
        return np.asarray(
            (self.albedo / np.pi / 4.0)
            * (4.0 * fraction + (1.0 - fraction) / (μ_in + μ_out))
        )
