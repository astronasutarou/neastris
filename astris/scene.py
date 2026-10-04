#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Solar heating and subsurface thermal-profile helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .body import Body
from .emission import Blackbody


SOLAR_CONSTANT = 1361.1664  # Solar constant in W/m²
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant in W/m²K⁴


def _normalized_thermal_profile(z, ds, L):
    """Return the dimensionless depth factor of the thermal profile.

    All three arguments use the same length unit and follow NumPy
    broadcasting. The profile is normalized to one at the surface z = 0.

    Arguments:
        z (float or NDArray):
            Depth below the surface.
        ds (float or NDArray):
            Thermal skin depth.
        L (float or NDArray):
            Thickness of the substrate.

    Returns:
        float or NDArray:
            Dimensionless profile values with the broadcast shape of
            z, ds, and L.
    """

    u = np.clip(L / ds, a_min=-1e2, a_max=1e2)
    v = np.clip((L - z) / ds, a_min=-1e2, a_max=1e2)
    D = np.cosh(2 * u) + np.cos(2 * u)
    C = 2 * np.cosh(u) * np.cos(u) * np.cosh(v) * np.cos(v)
    S = 2 * np.sinh(u) * np.sin(u) * np.sinh(v) * np.sin(v)
    return (C + S) / D


def _thermal_parameter(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the dimensionless thermal parameter."""

    return Γ * np.sqrt(ω / 2) / (4 * ε * SIGMA_SB * T0**3)


def _thermal_amplitude(Γ: float, ε: float, T0: NDArray, ω: float):
    hr = 4 * ε * SIGMA_SB * T0**3
    Θ = _thermal_parameter(Γ, ε, T0, ω)
    return 1.0 / hr / np.sqrt(1 + 2 * Θ + 2 * Θ**2)


def _thermal_delay(Γ: float, ε: float, T0: NDArray, ω: float):
    Θ = _thermal_parameter(Γ, ε, T0, ω)
    return np.arctan2(Θ, Θ + 1)


@dataclass
class Scene:
    """Thermal simulation context for a body at a heliocentric distance.

    Arguments:
        body (Body):
            Body whose surface receives solar heating.
        distance (float):
            Heliocentric distance in astronomical units.
        phase_angle (float):
            Observation phase angle in radians.
            Defaults to +π/2.
        depth (float):
            Bottom depth of the thermal profile.
            Defaults to 1.0 m.
    """

    body: Body
    distance: float
    phase_angle: float = np.pi / 2.0
    subsurface_depth: float = 1.0

    @property
    def solar_flux(self) -> float:
        """Return the solar flux at the scene's distance in W/m²."""

        return SOLAR_CONSTANT / self.distance**2

    @property
    def thermal_input(self) -> float:
        """Return absorbed solar flux before incidence weighting, in W/m²."""

        return self.solar_flux * (1.0 - self.body.material.albedo)

    @property
    def equilibrium_temperature(self) -> NDArray:
        """Return each facet's temperature derived from its q0 coefficient.

        Returns:
            NDArray:
                Equilibrium temperatures for a DC component in kelvin.
        """

        return (self.thermal_input * self.body.q0 / 2.0 / SIGMA_SB) ** 0.25

    def projected_area(self, t: NDArray) -> NDArray:
        """Return the projected area of each facet at the given times.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry.

        Returns:
            NDArray:
                Signed projected areas with shape (N, t.size), preserving
                the initial facet order and sampling-time order.
        """
        return np.maximum(
            self.body.observer_cosmu(t, self.phase_angle)
            * self.body.areas[..., np.newaxis],
            0.0,
        )

    def thermal_profile(self, t: NDArray, z: NDArray):
        t = np.atleast_1d(t)[np.newaxis, :, np.newaxis]
        z = np.atleast_1d(z)[np.newaxis, np.newaxis, :]

        t0 = self.equilibrium_temperature
        ω = self.body.angular_frequency
        Γ = self.body.material.thermal_inertia
        ε = self.body.material.emissivity

        coeff, phase = self.body._fourier_parameters()
        α = self.body.material.thermal_diffusivity

        temp = np.broadcast_to(
            t0[:, np.newaxis], (t0.size, t.size, z.size)
        ).copy()

        for n in range(1, coeff.shape[1]):
            amplitude = (
                coeff[:, n][:, np.newaxis, np.newaxis]
                * self.thermal_input
                * _thermal_amplitude(Γ, ε, t0, n * ω)
            )
            φ = phase[:, np.newaxis, np.newaxis]
            δ = _thermal_delay(Γ, ε, t0, n * ω)
            sn = np.sqrt(n * ω / 2 / α)

            temp += (
                amplitude
                * _normalized_thermal_profile(
                    z, 1.0 / sn, self.subsurface_depth
                )
                * np.cos(n * ω * t - φ - δ)
            )

        return temp

    def surface_temperature(self, t: NDArray) -> NDArray:
        """Return the surface temperature for each facet at the given times.

        Arguments:
            t (NDArray):
                Times at which to evaluate the surface temperature.

        Returns:
            NDArray:
                Surface temperatures for each facet at the given times.
        """
        z = np.zeros(1)
        return self.thermal_profile(t, z)[:, :, 0]

    def intensity(self, t: NDArray, wavelength: NDArray) -> NDArray:

        areas = self.projected_area(t)[..., np.newaxis]
        temperature = self.surface_temperature(t)[..., np.newaxis]
        wavelength = np.atleast_1d(wavelength)[np.newaxis, ...]

        return areas * Blackbody(temperature)(wavelength)
