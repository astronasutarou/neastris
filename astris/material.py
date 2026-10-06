#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Definition of the Material class"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

__all__ = [
    'Material',
]


@dataclass
class Material:
    """Physical properties shared by a body's surface facets.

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
            Dimensionless reflectivity in [0, 1).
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

    def __setattr__(self, name: str, value: float) -> None:
        """Set a material property within its allowed range.

        Arguments:
            name (str):
                Property name.
            value (float):
                New value within the range defined by Material.
        """

        if name == 'thermal_inertia':
            if not isfinite(value) or value <= 0.0:
                raise ValueError('thermal_inertia must be finite and positive')
        elif name == 'albedo':
            if not (0.0 <= value < 1.0):
                raise ValueError('albedo must lie in [0, 1)')
        elif name == 'emissivity':
            if not (0.0 < value <= 1.0):
                raise ValueError('emissivity must lie in (0, 1]')
        super().__setattr__(name, value)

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
