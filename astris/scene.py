#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Solar heating and subsurface thermal-profile helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .body import Body
from .emission import Blackbody

__all__ = [
    'Scene',
]


SOLAR_CONSTANT = 1361.1664  # Solar constant in W/m²
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant in W/m²K⁴


def _normalized_thermal_profile(z, ds, L):
    """Return the dimensionless depth factor of the thermal profile.

    All three arguments use the same length unit and follow NumPy
    broadcasting. The profile is normalized to one at the surface z = 0.
    The ratios L / ds and (L - z) / ds are clipped to [-100, 100] before
    evaluating the hyperbolic functions.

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
    """Return Γ * sqrt(ω / 2) / (4 * ε * SIGMA_SB * T0**3).

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin, for example with shape (N,)
            or (N, 1, 1) when broadcasting over time and depth.
        ω (float):
            Angular frequency in radians per second. Use the harmonic's
            angular frequency when evaluating a particular harmonic.

    Returns:
        NDArray:
            Dimensionless thermal parameters with the shape of T0.
            Scalar T0 produces a scalar result.
    """

    return Γ * np.sqrt(ω / 2) / (4 * ε * SIGMA_SB * T0**3)


def _thermal_amplitude(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the temperature-response amplitude per unit heating flux.

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin, for example with shape (N,)
            or (N, 1, 1) when broadcasting over time and depth.
        ω (float):
            Angular frequency of the heating harmonic in radians per
            second.

    Returns:
        NDArray:
            Response amplitudes in K·m²/W, with the shape of T0. Scalar
            T0 produces a scalar result. Multiplying by a heating-flux
            amplitude in W/m² gives a temperature amplitude in kelvin.
    """
    hr = 4 * ε * SIGMA_SB * T0**3
    Θ = _thermal_parameter(Γ, ε, T0, ω)
    return 1.0 / hr / np.sqrt(1 + 2 * Θ + 2 * Θ**2)


def _thermal_delay(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the thermal phase delay arctan2(Θ, Θ + 1).

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin, for example with shape (N,)
            or (N, 1, 1) when broadcasting over time and depth.
        ω (float):
            Angular frequency of the heating harmonic in radians per
            second.

    Returns:
        NDArray:
            Phase delays in radians, with the shape of T0. Scalar T0
            produces a scalar result. Θ is the thermal parameter returned
            by _thermal_parameter for the same arguments.
    """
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
        subsurface_depth (float):
            Bottom depth of the thermal profile in meters.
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

        The definition is
        ``(thermal_input * body.q0 / (2 * SIGMA_SB))**0.25``.
        The mean solar-incidence contribution is body.q0 / 2.

        Returns:
            NDArray:
                Baseline temperatures in kelvin with shape (N,), in
                initial facet order.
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
                Nonnegative projected areas with shape (N, t.size),
                preserving the initial facet order and sampling-time
                order. Facets pointing away from the observer have zero
                projected area.
        """
        return np.maximum(
            self.body.observer_cosmu(t, self.phase_angle)
            * self.body.areas[..., np.newaxis],
            0.0,
        )

    def lambert_reflection(self, t: NDArray) -> NDArray:
        """Return the albedo-weighted geometric reflection factor.

        The definition is
        ``body.solar_cosmu(t) * projected_area(t) * body.material.albedo``.
        It uses the truncated solar-incidence Fourier series.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry.

        Returns:
            NDArray:
                Reflection factors with shape (N, t.size), in initial
                facet order and sampling-time order. Units are the square
                of the units used for vertex coordinates, as for facet
                areas.
        """

        return (
            self.body.solar_cosmu(t)
            * self.projected_area(t)
            * self.body.material.albedo
        )

    def thermal_profile(self, t: NDArray, z: NDArray) -> NDArray:
        """Evaluate the temperature series at sampling times and depths.

        The baseline is equilibrium_temperature. Harmonic n uses the
        nth solar Fourier coefficient and the response amplitude and
        delay evaluated at n * body.angular_frequency. Its cosine
        argument is ``n * (angular_frequency * t - phase) - delay``.
        The fundamental phase from Body._fourier_parameters is multiplied
        by n; the thermal delay is evaluated at the harmonic's frequency.
        The depth factor is supplied by _normalized_thermal_profile.

        Per-facet temperatures, response amplitudes, and phase delays use
        shape (N, 1, 1) and broadcast over the time and depth axes.

        Arguments:
            t (NDArray):
                Sampling times in seconds, as a one-dimensional array.
                Scalar input is evaluated as one sampling time.
            z (NDArray):
                Depths below the surface in meters, as a one-dimensional
                array. Scalar input is evaluated as one sampling depth.

        Returns:
            NDArray:
                Temperatures in kelvin with shape (N, T, Z) for N facets,
                T sampling times, and Z sampling depths. Axes follow the
                input facet, time, and depth order, including singleton
                axes and empty time or depth axes.
        """
        t = np.atleast_1d(t)[np.newaxis, :, np.newaxis]
        z = np.atleast_1d(z)[np.newaxis, np.newaxis, :]

        t0 = self.equilibrium_temperature[:, np.newaxis, np.newaxis]
        ω = self.body.angular_frequency
        Γ = self.body.material.thermal_inertia
        ε = self.body.material.emissivity

        coeff, phase = self.body._fourier_parameters()
        α = self.body.material.thermal_diffusivity

        temp = np.broadcast_to(t0, (t0.size, t.size, z.size)).copy()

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
                * np.cos(n * (ω * t - φ) - δ)
            )

        return temp

    def surface_temperature(self, t: NDArray) -> NDArray:
        """Return the surface temperature for each facet at the given times.

        This evaluates thermal_profile(t, z=0).

        Arguments:
            t (NDArray):
                Sampling times in seconds, as a one-dimensional array.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Surface temperatures in kelvin with shape (N, T), in
                initial facet order and sampling-time order, preserving
                singleton facet and time axes.
        """
        z = np.zeros(1)
        return self.thermal_profile(t, z)[:, :, 0]

    def intensity(self, t: NDArray, wavelength: NDArray) -> NDArray:
        """Return each facet's blackbody spectral radiant intensity.

        This multiplies the nonnegative projected area by the Planck
        radiance evaluated at surface_temperature(t).

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry.
            wavelength (NDArray):
                Wavelengths in meters, as a one-dimensional array.
                Scalar input is evaluated as one wavelength.

        Returns:
            NDArray:
                Per-facet spectral radiant intensities with shape
                (N, t.size, L) for L wavelengths, preserving the facet,
                time, and wavelength axes. Units are W/(sr·μm) when
                vertex coordinates are in meters. Facet contributions
                are returned individually.
        """

        areas = self.projected_area(t)[..., np.newaxis]
        temperature = self.surface_temperature(t)[..., np.newaxis]
        wavelength = np.atleast_1d(wavelength)[np.newaxis, ...]

        return areas * Blackbody(temperature)(wavelength)
