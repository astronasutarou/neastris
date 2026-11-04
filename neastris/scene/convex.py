#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analytic illumination of convex asteroid models."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ..body import Body
from ..constants import SIGMA_SB
from .base import BaseScene
from .fourier import _mu_fourier_coefficients
from .thermal import _thermal_amplitude, _thermal_delay

__all__ = ['ConvexScene']


@dataclass(frozen=True, eq=False)
class ConvexScene(BaseScene):
    """Immutable scene with analytic illumination for a convex body.

    The body is assumed to rotate uniformly about model +z, and facets
    have no mutual occultation. Heating uses the
    Fourier series of max(solar_mu, 0), with harmonic k taking k times
    the fundamental phase. Arguments are the same as BaseScene.
    """

    _thermal_input_coefficients: NDArray = field(init=False, repr=False)
    _thermal_input_phase: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize placement, convex illumination, and thermal response."""

        super().__post_init__()
        self._initialize_illumination()
        _ = self.equilibrium_temperature
        self._thermal_response_parameters()

    def _initialize_illumination(self) -> None:
        """Initialize the analytic solar-heating coefficients and phases."""

        amplitude, phase, offset = self._solar_mu()
        coefficients = _mu_fourier_coefficients(
            self.expansion_order, amplitude, offset
        )
        coefficients.setflags(write=False)
        phase.setflags(write=False)
        object.__setattr__(self, '_thermal_input_coefficients', coefficients)
        object.__setattr__(self, '_thermal_input_phase', phase)

    def _with_updated_params(
        self,
        *,
        phase_angle: float,
        pole: tuple[float, float],
        body: Body,
    ) -> Self:
        """Return a convex scene with updated parameters and thermal values."""

        if body._vertices is not self.body._vertices:
            return replace(self, body=body, pole=pole, phase_angle=phase_angle)

        updated = copy(self)
        object.__setattr__(updated, 'phase_angle', phase_angle)
        object.__setattr__(updated, 'pole', pole)
        object.__setattr__(updated, 'body', body)

        pole_changed = pole != self.pole
        if pole_changed:
            BaseScene.__post_init__(updated)
            updated._initialize_illumination()

        material = body.material
        previous = self.body.material
        equilibrium_changed = pole_changed or (
            material.albedo != previous.albedo
            or material.effective_emissivity != previous.effective_emissivity
        )
        if equilibrium_changed:
            object.__setattr__(updated, '_equilibrium_cache', None)
        if (
            equilibrium_changed
            or material.thermal_inertia != previous.thermal_inertia
            or body.rotation_period != self.body.rotation_period
        ):
            object.__setattr__(updated, '_thermal_response_cache', None)
        _ = updated.equilibrium_temperature
        updated._thermal_response_parameters()
        return updated

    def _incidence_coefficients(
        self, direction: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return cosine, sine, and constant terms for signed incidence.

        Arguments:
            direction (NDArray):
                External-frame unit direction with shape (3,).

        Returns:
            tuple[NDArray, NDArray, NDArray]:
                Cosine coefficient, sine coefficient, and offset, each
                with shape (N,), for C*cos(omega*t) + S*sin(omega*t) + B.
        """

        dx, dy, dz = self._rotation_matrix.T @ direction
        vx, vy, vz = self.body._normals.T
        return vx * dx + vy * dy, vx * dy - vy * dx, vz * dz

    def _direction_mu(self, t: float | NDArray, direction: NDArray) -> NDArray:
        """Return signed incidence cosines toward an external-frame direction.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.
            direction (NDArray):
                External-frame unit direction with shape (3,).

        Returns:
            NDArray:
                Signed cosines with shape (N, T) for T sampling times, in
                facet and time order, including singleton and empty time
                axes. Scalar input gives shape (N, 1).
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.ndim != 1:
            raise ValueError('t must be a scalar or one-dimensional array')
        if not np.all(np.isfinite(t)):
            raise ValueError('t must contain only finite times in seconds')
        cos_coeff, sin_coeff, offset = self._incidence_coefficients(direction)
        phase = self.body.angular_frequency * t[np.newaxis, ...]
        return (
            cos_coeff[..., np.newaxis] * np.cos(phase)
            + sin_coeff[..., np.newaxis] * np.sin(phase)
            + offset[..., np.newaxis]
        )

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

    def thermal_input_factor(self, t: float | NDArray) -> NDArray:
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

    def observer_visibility(self, t: float | NDArray) -> NDArray:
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
                Read-only baseline temperatures in kelvin with shape (N,),
                in initial facet order.
        """

        temperature = self._equilibrium_cache
        if temperature is None:
            emissivity = self.body.material.effective_emissivity
            temperature = (
                self.thermal_input * self.q0 / (2.0 * emissivity * SIGMA_SB)
            ) ** 0.25
            temperature.setflags(write=False)
            object.__setattr__(self, '_equilibrium_cache', temperature)
        return temperature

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

        cache = self._thermal_response_cache
        if cache is not None:
            return cache

        material = self.body.material
        if self.expansion_order > 0:
            coefficients = np.column_stack([
                self._harmonic_parameters(order)[0]
                for order in range(1, self.expansion_order + 1)
            ])
            frequency = self.body.angular_frequency * np.arange(
                1, self.expansion_order + 1
            )
            t0 = self.equilibrium_temperature[..., np.newaxis]
            inertia = material.thermal_inertia
            emissivity = material.effective_emissivity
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
            (amplitude, delay),
        )
        return amplitude, delay
