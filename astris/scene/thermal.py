#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Thermal response amplitudes, delays, and depth profiles."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


_SIGMA_SB = np.asarray(5.670374419e-8)  # Stefan-Boltzmann constant in W/m²K⁴
_SIGMA_SB.setflags(write=False)


def _normalized_thermal_profile(z, ds, L):
    """Return the dimensionless depth factor of the thermal profile.

    All arguments use the same length unit. The profile equals one at
    the surface z = 0.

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

    # Bound hyperbolic-function arguments to avoid overflow.
    u = np.clip(L / ds, a_min=-1e2, a_max=1e2)
    v = np.clip((L - z) / ds, a_min=-1e2, a_max=1e2)
    D = np.cosh(2 * u) + np.cos(2 * u)
    C = 2 * np.cosh(u) * np.cos(u) * np.cosh(v) * np.cos(v)
    S = 2 * np.sinh(u) * np.sin(u) * np.sinh(v) * np.sin(v)
    return (C + S) / D


def _thermal_parameter(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the dimensionless thermal parameter Θ.

    For positive T0, Θ = Γ * sqrt(ω / 2) / (4 * ε * SIGMA_SB * T0**3).

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float):
            Heating harmonic's angular frequency in radians per second.

    Returns:
        NDArray:
            Dimensionless thermal parameters with the shape of T0.
            Zero for nonpositive T0; scalar T0 gives a scalar result.
    """
    # Use a safe denominator for inactive, nonpositive T0 entries.
    hr = np.where(T0 > 0, 4 * ε * _SIGMA_SB * T0**3, 1.0)

    return np.where(
        T0 > 0,
        Γ * np.sqrt(ω / 2) / hr,
        0.0,
    )


def _thermal_amplitude(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the temperature-response amplitude per unit heating flux.

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float):
            Heating harmonic's angular frequency in radians per second.

    Returns:
        NDArray:
            Response amplitudes in K·m²/W, with the shape of T0.
            Zero for nonpositive T0; scalar T0 gives a scalar result.
    """
    hr = np.where(T0 > 0, 4 * ε * _SIGMA_SB * T0**3, 1.0)
    Θ = _thermal_parameter(Γ, ε, T0, ω)
    return np.where(
        T0 > 0,
        1.0 / hr / np.sqrt(1 + 2 * Θ + 2 * Θ**2),
        0.0,
    )


def _thermal_delay(Γ: float, ε: float, T0: NDArray, ω: float):
    """Return the thermal phase delay arctan2(Θ, Θ + 1).

    Θ is the dimensionless thermal parameter.

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float):
            Heating harmonic's angular frequency in radians per second.

    Returns:
        NDArray:
            Phase delays in radians, with the shape of T0.
            Zero for nonpositive T0; scalar T0 gives a scalar result.
    """
    Θ = _thermal_parameter(Γ, ε, T0, ω)
    return np.arctan2(Θ, Θ + 1)
