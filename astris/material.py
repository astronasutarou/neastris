#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Definition of the Material class"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """Physical constants for the material class

    Attributes:
        thermal_inertia (float):
            Thermal inertia of the material.

        specific_heat_capacity (float):
            Specific heat capacity of the material in units of J/(kg·K).
            Defaults to 2000.0 J/(kg·K).

        density (float):
            Density of the material in units of kg/m³.
            Defaults to 700.0 kg/m³.
    """

    thermal_inertia: float
    specific_heat_capacity: float = 2000.0
    density: float = 700.0

    @property
    def thermal_conductivity(self) -> float:
        return self.thermal_inertia**2 / (
            self.specific_heat_capacity * self.density
        )

    @property
    def thermal_diffusivity(self) -> float:
        return self.thermal_conductivity / (
            self.specific_heat_capacity * self.density
        )

    @property
    def Γ(self) -> float:
        return self.thermal_inertia

    @property
    def κ(self) -> float:
        return self.thermal_conductivity

    @property
    def cp(self) -> float:
        return self.specific_heat_capacity

    @property
    def ρ(self) -> float:
        return self.density
