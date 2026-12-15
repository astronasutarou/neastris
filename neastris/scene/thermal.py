#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Facet radiative coupling, thermal responses, and depth profiles."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..body import Body
from ..constants import SIGMA_SB


def _normalized_thermal_profile(z: NDArray, ds: float, L: float) -> NDArray:
    """Return the complex depth transfer of a thermal harmonic.

    The transfer is cosh((1+i)*(L-z)/ds) / cosh((1+i)*L/ds).
    All arguments use the same length unit. The transfer equals one
    at the surface z = 0.

    Arguments:
        z (float or NDArray):
            Depth below the surface, between zero and L.
        ds (float):
            Positive thermal skin depth.
        L (float):
            Positive thickness of the substrate.

    Returns:
        NDArray:
            Complex dimensionless coefficients with the broadcast shape
            of z, ds, and L, preserving attenuation and phase.
    """

    z = np.atleast_1d(z)

    u = (1.0 + 1.0j) * L / ds
    v = (1.0 + 1.0j) * (L - z) / ds
    d = (1.0 + 1.0j) * z / ds

    # Decaying terms may underflow harmlessly to zero.
    with np.errstate(under='ignore'):
        return np.exp(-d) * (1.0 + np.exp(-2.0 * v)) / (1.0 + np.exp(-2.0 * u))


def _normalized_thermal_parameter(
    Γ: float,
    ε: float,
    T0: NDArray,
    ω: float | NDArray,
):
    """Return the normalized dimensionless thermal parameter Θ.

    For positive T0, Θ = Γ * sqrt(ω / 2) / (4 * ε * SIGMA_SB * T0**3).

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float or NDArray):
            Heating harmonics' angular frequencies in radians per second.

    Returns:
        NDArray:
            Dimensionless thermal parameters with the broadcast shape of
            T0 and ω. Zero for nonpositive T0.
    """

    # Use a safe denominator for inactive, nonpositive T0 entries.
    hr = np.where(T0 > 0, 4 * ε * SIGMA_SB * T0**3, 1.0)

    return np.where(
        T0 > 0,
        Γ * np.sqrt(ω / 2) / hr,
        0.0,
    )


def _thermal_amplitude(Γ: float, ε: float, T0: NDArray, ω: float | NDArray):
    """Return the temperature-response amplitude per unit heating flux.

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float or NDArray):
            Heating harmonics' angular frequencies in radians per second.

    Returns:
        NDArray:
            Response amplitudes in K·m²/W, with the broadcast shape of
            T0 and ω. Zero for nonpositive T0.
    """

    hr = np.where(T0 > 0, 4 * ε * SIGMA_SB * T0**3, 1.0)
    normalized_thermal_parameter = _normalized_thermal_parameter(Γ, ε, T0, ω)
    return np.where(
        T0 > 0,
        1.0
        / hr
        / np.sqrt(
            1
            + 2 * normalized_thermal_parameter
            + 2 * normalized_thermal_parameter**2
        ),
        0.0,
    )


def _thermal_delay(Γ: float, ε: float, T0: NDArray, ω: float | NDArray):
    """Return the thermal phase delay arctan2(Θ, Θ + 1).

    Θ is the normalized dimensionless thermal parameter.

    Arguments:
        Γ (float):
            Thermal inertia in J/(m²·K·s^0.5).
        ε (float):
            Dimensionless thermal emissivity.
        T0 (NDArray):
            Baseline temperatures in kelvin.
        ω (float or NDArray):
            Heating harmonics' angular frequencies in radians per second.

    Returns:
        NDArray:
            Phase delays in radians, with the broadcast shape of
            T0 and ω. Zero for nonpositive T0.
    """

    normalized_thermal_parameter = _normalized_thermal_parameter(Γ, ε, T0, ω)
    return np.arctan2(
        normalized_thermal_parameter,
        normalized_thermal_parameter + 1,
    )


def _compute_thermal_coupling(
    body: Body, visibility: NDArray, *, batch_size: int = 65536
) -> NDArray:
    """Return centroid-approximated radiative coupling between facets.

    lambda[i, j] multiplies the outgoing flux density of facet j
    to give its contribution to the irradiance on facet i, assuming
    Lambertian emission. For centroid separation r and direction
    e from i to j, lambda[i, j] = V[i, j] * area[j] *
    max(normal[i] @ e, 0) * max(-normal[j] @ e, 0) / (pi * r**2).
    Material properties are excluded.

    Arguments:
        body (Body):
            Facet geometry in the initial model frame.
        visibility (NDArray):
            Symmetric boolean array with shape (N, N), in facet order,
            as returned by Raycaster.facet_visibility. Visibility uses
            the centroid-to-centroid segment; partial occultation is
            not represented.
        batch_size (int):
            Target number of facet pairs per batch. Each batch covers
            at least one row of the visibility matrix.

    Returns:
        NDArray:
            Nonnegative, dimensionless coefficients with shape (N, N),
            in facet order. Rows receive flux from columns. Self-coupling,
            coincident centroids, blocked pairs, and facets that do not
            face each other have zero coupling. The matrix obeys
            area[i] * lambda[i, j] = area[j] * lambda[j, i].
    """

    centroids = body.vertices().mean(axis=1)
    normals = body.normals()
    areas = body.areas
    n = areas.size
    coupling = np.zeros((n, n), dtype=np.float64)

    # Align each block with the diagonal to visit each pair only once.
    rows = max(1, batch_size // n)
    for start in range(0, n - 1, rows):
        block = visibility[start : start + rows, start:]
        i, j = np.nonzero(np.triu(block, k=1))
        if i.size == 0:
            continue
        i += start
        j += start

        direction = centroids[j] - centroids[i]
        distance = np.linalg.norm(direction, axis=1)
        distinct = distance > 0.0
        if not np.all(distinct):
            i, j = i[distinct], j[distinct]
            direction = direction[distinct]
            distance = distance[distinct]
        direction /= distance[..., np.newaxis]
        mu_i = np.maximum(np.sum(normals[i] * direction, axis=1), 0.0)
        mu_j = np.maximum(-np.sum(normals[j] * direction, axis=1), 0.0)
        kernel = mu_i * mu_j / (np.pi * distance**2)

        coupling[i, j] = areas[j] * kernel
        coupling[j, i] = areas[i] * kernel
    return coupling


def _coupled_equilibrium_temperature(
    emissivity: float, coupling: NDArray, absorbed_flux: NDArray
) -> NDArray:
    """Return equilibrium temperatures including radiative coupling.

    The balance is emissivity * SIGMA_SB * (I - emissivity * coupling)
    @ T0**4 = absorbed_flux. Thermal absorptivity equals emissivity;
    reflected thermal radiation is omitted.

    Arguments:
        emissivity (float):
            Shared thermal emissivity in (0, 1].
        coupling (NDArray):
            Geometric radiative coupling with shape (N, N).
            Rows receive flux from columns.
        absorbed_flux (NDArray):
            Mean absorbed solar fluxes in W/m² with shape (N,).

    Returns:
        NDArray:
            Nonnegative equilibrium temperatures in kelvin with shape
            (N,), in facet order.
    """

    balance = np.eye(coupling.shape[0]) - emissivity * coupling
    emitted_flux = np.linalg.solve(balance, absorbed_flux)
    if not np.all(np.isfinite(emitted_flux)) or np.any(emitted_flux < 0.0):
        raise ValueError(
            'thermal coupling yields nonfinite or negative emitted fluxes'
        )
    return (emitted_flux / (emissivity * SIGMA_SB)) ** 0.25


def _coupled_thermal_response(
    inertia: float,
    emissivity: float,
    t0: NDArray,
    frequency: NDArray,
    coupling: NDArray,
    forcing: NDArray,
    phase: NDArray,
) -> tuple[NDArray, NDArray]:
    """Return coupled harmonic temperature amplitudes and phase delays.

    For column k, the complex surface-temperature response u obeys
    (R + (1+i)*inertia*sqrt(frequency[k]/2)*I) @ u
    = forcing[:, k] * exp(-i*phase[:, k]), where
    R = (I - emissivity*coupling)
    @ diag(4*emissivity*SIGMA_SB*t0**3).
    The temperature contribution is
    amplitude[:, k] * cos(frequency[k]*t - phase[:, k] - delay[:, k]).

    Arguments:
        inertia (float):
            Thermal inertia in J/(m²·K·s^0.5).
        emissivity (float):
            Shared dimensionless thermal emissivity.
        t0 (NDArray):
            Equilibrium temperatures in kelvin with shape (N,).
        frequency (NDArray):
            Harmonic angular frequencies in rad/s with shape (M,),
            corresponding to orders 1 through M.
        coupling (NDArray):
            Geometric radiative coupling with shape (N, N).
            Rows receive flux from columns.
        forcing (NDArray):
            Heating amplitudes in W/m² with shape (N, M).
        phase (NDArray):
            Heating phases in radians with shape (N, M).

    Returns:
        tuple[NDArray, NDArray]:
            Nonnegative amplitudes in kelvin and delays in radians, each
            with shape (N, M), in facet and harmonic order. Delays are
            relative to heating phases and can be positive or negative.
            Phase is undefined when the amplitude is zero.
    """

    n = t0.size
    radiative_coefficient = 4 * emissivity * SIGMA_SB * t0**3
    conduction = inertia * np.sqrt(frequency / 2)
    amplitude = np.empty(forcing.shape, dtype=np.float64)
    delay = np.empty_like(amplitude)

    matrix = np.empty((n, n), dtype=np.complex128)
    diagonal = np.diag_indices(n)
    np.multiply(-emissivity, coupling, out=matrix)
    matrix[diagonal] += 1.0
    matrix *= radiative_coefficient
    radiative_diagonal = matrix[diagonal]

    for k, coefficient in enumerate(conduction):
        matrix[diagonal] = radiative_diagonal + (1.0 + 1.0j) * coefficient
        heating_phase = phase[:, k]
        rhs = forcing[:, k] * np.exp(-1.0j * heating_phase)
        response = np.linalg.solve(matrix, rhs)
        amplitude[:, k] = np.abs(response)
        delay[:, k] = -np.angle(response) - heating_phase

    return amplitude, delay
