#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analytic illumination of convex asteroid models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .base import BaseScene
from .fourier import _mu_fourier_coefficients
from .thermal import _SIGMA_SB, _thermal_amplitude, _thermal_delay

__all__ = ['ConvexScene']


@dataclass(frozen=True, eq=False)
class ConvexScene(BaseScene):
    """Immutable scene with analytic illumination for a convex body.

    Facets are assumed to have no mutual occultation. Heating uses the
    Fourier series of max(solar_mu, 0), with harmonic k taking k times
    the fundamental phase. Arguments are the same as BaseScene.
    """

    _thermal_input_coefficients: NDArray = field(init=False, repr=False)
    _thermal_input_phase: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize placement, convex illumination, and thermal response."""

        super().__post_init__()
        amplitude, phase, offset = self._solar_mu()
        coefficients = _mu_fourier_coefficients(
            self.expansion_order, amplitude, offset
        )
        coefficients.setflags(write=False)
        phase.setflags(write=False)
        object.__setattr__(self, '_thermal_input_coefficients', coefficients)
        object.__setattr__(self, '_thermal_input_phase', phase)
        self._thermal_response_parameters()

    def _solar_mu(self) -> tuple[NDArray, NDArray, NDArray]:
        """Return amplitude, phase, and offset for signed solar incidence.

        The signed incidence cosine is
        amplitude * cos(body.angular_frequency * t - phase) + offset.
        The offset is the model normal's z component times pole_vector[0].

        Returns:
            tuple[NDArray, NDArray, NDArray]:
                Arrays with shape (N,), in facet order. Amplitudes are
                nonnegative, phases are radians, and offsets are
                dimensionless. Zero amplitude has phase zero.
        """

        cos_coeff, sin_coeff, offset = self._incidence_coefficients(
            self.sun_direction
        )
        amplitude = np.hypot(cos_coeff, sin_coeff)
        phase = np.where(
            amplitude == 0.0, 0.0, np.arctan2(sin_coeff, cos_coeff)
        )
        return amplitude, phase, offset

    def _fourier_parameters(self) -> tuple[NDArray, NDArray]:
        """Return solar-heating coefficients and fundamental phases.

        Harmonic k uses k * phase; the constant term is coeff[:, 0] / 2.

        Returns:
            tuple[NDArray, NDArray]:
                Read-only coefficients with shape (N, expansion_order + 1)
                and fundamental phases with shape (N,), in facet order.
                Coefficients are dimensionless and phases are radians.
        """

        return self._thermal_input_coefficients, self._thermal_input_phase

    def _harmonic_parameters(self, order: int) -> tuple[NDArray, NDArray]:
        """Return the coefficient and phase of one solar-heating harmonic.

        Arguments:
            order (int):
                Harmonic order in [0, expansion_order].

        Returns:
            tuple[NDArray, NDArray]:
                Dimensionless coefficients and phases in radians, each
                with shape (N,). Phase is order times the fundamental
                phase; order zero has constant contribution a_0 / 2.
        """

        return (
            self._thermal_input_coefficients[:, order],
            order * self._thermal_input_phase,
        )

    def _thermal_input_factor(self, t: float | NDArray) -> NDArray:
        """Return solar-heating factors for unoccluded convex facets.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Nonnegative solar incidence cosines with shape (N, T)
                for T sampling times, in facet and time order. Facets
                pointing away from the Sun contribute zero.
                Scalar input gives shape (N, 1), and empty input gives
                shape (N, 0).
        """

        return np.maximum(self.solar_mu(t), 0.0)

    def _observer_visibility(self, t: float | NDArray) -> NDArray:
        """Return observer projection factors for unoccluded convex facets.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Positive observer incidence cosines with shape (N, T)
                for T sampling times, in facet and time order. Facets
                pointing away from the observer contribute zero.
                Scalar input gives shape (N, 1).
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.ndim != 1 or not np.all(np.isfinite(t)):
            raise ValueError(
                't must be a finite scalar or one-dimensional array'
            )
        return np.maximum(self.observer_mu(t), 0.0)

    @property
    def equilibrium_temperature(self) -> NDArray:
        """Return each facet's temperature derived from its q0 coefficient.

        The definition is
        ``(thermal_input * q0 / (2 * emissivity * SIGMA_SB))**0.25``.
        The mean illumination contribution is q0 / 2.

        Returns:
            NDArray:
                Baseline temperatures in kelvin with shape (N,), in
                initial facet order.
        """

        emissivity = self.body.material.emissivity
        return (
            self.thermal_input * self.q0 / (2.0 * emissivity * _SIGMA_SB)
        ) ** 0.25

    def _thermal_response_parameters(self) -> tuple[NDArray, NDArray]:
        """Return facet-by-harmonic temperature amplitudes and phase delays.

        Amplitudes include the absorbed solar flux and heating Fourier
        coefficients. The response is evaluated at equilibrium_temperature.

        Returns:
            tuple[NDArray, NDArray]:
                Read-only amplitudes in kelvin and delays in radians,
                each with shape (N, expansion_order). Columns correspond
                to harmonic orders 1 through expansion_order. Nonpositive
                equilibrium temperatures have zero amplitude and delay.
        """

        material = self.body.material
        key = (
            material.thermal_inertia,
            material.emissivity,
            material.albedo,
        )
        cache = self._thermal_response_cache
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]

        if self.expansion_order > 0:
            coefficients = np.column_stack([
                self._harmonic_parameters(order)[0]
                for order in range(1, self.expansion_order + 1)
            ])
            frequency = self.body.angular_frequency * np.arange(
                1, self.expansion_order + 1
            )
            t0 = self.equilibrium_temperature[..., np.newaxis]
            inertia, emissivity, albedo = key
            amplitude = (
                coefficients
                * self.thermal_input
                * _thermal_amplitude(inertia, emissivity, t0, frequency)
            )
            delay = _thermal_delay(inertia, emissivity, t0, frequency)
        else:
            shape = (len(self.body.facets), 0)
            amplitude = np.empty(shape, dtype=np.float64)
            delay = np.empty(shape, dtype=np.float64)

        amplitude.setflags(write=False)
        delay.setflags(write=False)
        object.__setattr__(
            self,
            '_thermal_response_cache',
            (
                key,
                amplitude,
                delay,
            ),
        )
        return amplitude, delay
