#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared thermal properties and abstract surface interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from math import isfinite
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ..emission import Blackbody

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

    def with_updated_params(self, **options) -> Self:
        """Return a material with updated constructor parameters.

        Arguments:
            **options:
                Constructor parameters of the concrete material class,
                including fields provided by mixins. None leaves a
                parameter unchanged. Unknown names are rejected.

        Returns:
            BaseMaterial:
                A validated instance of the same type with other
                properties preserved. Returns this instance if no
                non-None updates are supplied.
        """

        accepted = {
            parameter.name for parameter in fields(self) if parameter.init
        }
        unexpected = options.keys() - accepted
        if unexpected:
            names = ', '.join(sorted(unexpected))
            raise TypeError(f'unexpected material parameter(s): {names}')
        updates = {
            name: value for name, value in options.items() if value is not None
        }
        return replace(self, **updates) if updates else self

    @property
    @abstractmethod
    def effective_emissivity(self) -> float:
        """Return the surface model's dimensionless effective emissivity."""

    @abstractmethod
    def reflected_radiance(
        self,
        irradiance: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return reflected radiance including surface effects."""

    @abstractmethod
    def thermal_radiance(
        self,
        temperature: NDArray,
        wavelength: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        angular_frequency: float,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return thermal radiance toward the observer."""

    @abstractmethod
    def brdf(self, μ_in: NDArray, μ_out: NDArray, φ: NDArray) -> NDArray:
        """Return the bidirectional reflectance distribution in sr⁻¹."""

    def isotropic_thermal_radiance(
        self,
        temperature: NDArray,
        wavelength: NDArray,
    ) -> NDArray:
        """Return direction-independent thermal radiance.

        Arguments:
            temperature (NDArray):
                Surface temperatures in kelvin. Scalars and arrays with
                facet and optional sampling-time axes are accepted.
                Nonpositive temperatures produce zero radiance.
            wavelength (NDArray):
                Shared wavelengths in meters, as a scalar or a
                one-dimensional array.

        Returns:
            NDArray:
                Effective emissivity times the Planck radiance, in
                W/(sr·m²·μm), with a trailing wavelength axis.
                Temperatures of shape (N, T) give shape (N, T, L).
                Scalar temperatures give shape (1, L).
        """

        temperature = np.asarray(temperature, dtype=np.float64)
        return self.effective_emissivity * Blackbody(
            temperature[..., np.newaxis]
        )(wavelength)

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
