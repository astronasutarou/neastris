#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scenes for general surface meshes with mutual facet occultation."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ..body import Body, TumblingBody
from ..geometry import Raycaster
from . import thermal
from .base import BaseScene
from .fourier import _evaluate_fourier_series, _visibility_fourier_parameters

__all__ = ['Scene']


def _same_rotation(body: Body, previous: Body) -> bool:
    """Return whether normalized rotation can share directional spectra."""

    if body is previous:
        return True
    if type(body) is Body and type(previous) is Body:
        return True
    if type(body) is TumblingBody and type(previous) is TumblingBody:
        return (
            body._attitude_function is previous._attitude_function
            and body._dimensionless_period == previous._dimensionless_period
        )
    return False


def _compute_directional_parameters(
    scene: BaseScene, raycaster: Raycaster, directions: NDArray
) -> tuple[NDArray, NDArray]:
    """Return visibility-weighted incidence Fourier parameters.

    Arguments:
        scene (BaseScene):
            Body and maximum harmonic order.
        raycaster (Raycaster):
            Raycaster for the body's initial model geometry.
        directions (NDArray):
            Model-frame unit directions at uniformly spaced sampling times,
            with shape (P, 3). P must be at least 2*expansion_order + 1.

    Returns:
        tuple[NDArray, NDArray]:
            Read-only dimensionless coefficients and phases in radians,
            each with shape (N, expansion_order + 1), in facet order.
    """

    visibility = np.column_stack([
        raycaster._eval(direction) for direction in directions
    ])
    coeff, phase = _visibility_fourier_parameters(
        scene.expansion_order,
        visibility,
        scene.body.normals() @ directions.T,
    )
    coeff.setflags(write=False)
    phase.setflags(write=False)
    return coeff, phase


@dataclass(frozen=True, eq=False)
class Scene(BaseScene):
    """Immutable scene with sampled illumination of a general surface mesh.

    Solar and observer visibility are facet-averaged. Heating and
    observer projection use visibility times the positive incidence
    cosine, with independent Fourier phases for each harmonic.
    Solar and observer projections use truncated Fourier series bounded
    to [0, 1].
    Thermal coupling uses facet centroids and binary mutual visibility.
    Body rotation is sampled over body.rotation_period; for TumblingBody
    this is the common period of its rotation components. Its accepted
    closing-angle mismatch makes the periodic forcing an approximation.
    Other arguments are the same as BaseScene.

    Arguments:
        n_sampling (int):
            Positive number of uniformly spaced times over one body
            period, excluding the repeated endpoint. Must be at least
            2 * expansion_order + 1. Keyword-only; defaults to 360.
    """

    n_sampling: int = field(default=360, kw_only=True)
    _thermal_coupling: NDArray = field(init=False, repr=False)
    _observer_visibility_coefficients: NDArray = field(init=False, repr=False)
    _observer_visibility_phase: NDArray = field(init=False, repr=False)
    _thermal_input_coefficients: NDArray = field(init=False, repr=False)
    _thermal_input_phase: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize placement, visibility spectra, and thermal response."""

        super().__post_init__()
        if not isinstance(self.n_sampling, (int, np.integer)) or isinstance(
            self.n_sampling, (bool, np.bool_)
        ):
            raise TypeError('n_sampling must be an integer')
        if self.n_sampling < 2 * self.expansion_order + 1:
            raise ValueError(
                'n_sampling must be at least 2*expansion_order + 1'
            )

        object.__setattr__(self, 'n_sampling', int(self.n_sampling))

        raycaster = Raycaster(self.body.vertices())
        coupling = thermal._compute_thermal_coupling(
            self.body, raycaster.facet_visibility()
        )
        coupling.setflags(write=False)
        object.__setattr__(self, '_thermal_coupling', coupling)
        self._initialize_directional_parameters(raycaster, include_solar=True)
        del raycaster
        _ = self.equilibrium_temperature
        self._thermal_response_parameters()

    def _model_directions(
        self, t: float | NDArray, directions: NDArray
    ) -> NDArray:
        """Transform external directions into the initial body frame.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds, as a scalar or a
                one-dimensional array.
            directions (NDArray):
                External-frame unit directions with shape (D, 3).

        Returns:
            NDArray:
                Body-frame directions with shape (T, D, 3), where T is
                the number of sampling times. Scalar input gives T = 1.
        """

        times = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if times.ndim != 1 or not np.all(np.isfinite(times)):
            raise ValueError(
                't must be a finite scalar or one-dimensional array'
            )
        rotations = np.asarray([
            self.body._rotation_matrix(time) for time in times
        ]).reshape(times.size, 3, 3)
        return np.einsum(
            'di,tij->tdj', directions @ self._rotation_matrix, rotations
        )

    def _direction_mu(self, t: float | NDArray, direction: NDArray) -> NDArray:
        """Return signed incidence cosines toward an external direction."""

        directions = self._model_directions(t, direction[np.newaxis, ...])
        return self.body._normals @ directions[:, 0, :].T

    def _initialize_directional_parameters(
        self, raycaster: Raycaster, *, include_solar: bool
    ) -> None:
        """Initialize observer projection and optional solar-heating spectra.

        Arguments:
            raycaster (Raycaster):
                Raycaster for the body's initial model geometry.
            include_solar (bool):
                Whether to initialize solar heating as well as observer
                projection.
        """

        times = (
            self.body.rotation_period
            * np.arange(self.n_sampling)
            / self.n_sampling
        )
        directions = self._model_directions(
            times, np.array([self.sun_direction, self.observer_direction])
        )
        if include_solar:
            coeff, phase = _compute_directional_parameters(
                self, raycaster, directions[:, 0, :]
            )
            object.__setattr__(self, '_thermal_input_coefficients', coeff)
            object.__setattr__(self, '_thermal_input_phase', phase)
        coeff, phase = _compute_directional_parameters(
            self,
            raycaster,
            directions[:, 1, :],
        )
        object.__setattr__(self, '_observer_visibility_coefficients', coeff)
        object.__setattr__(self, '_observer_visibility_phase', phase)

    def _with_updated_params(
        self,
        *,
        phase_angle: float,
        pole: tuple[float, float],
        body: Body,
    ) -> Self:
        """Return a sampled scene with updated spectra and thermal values."""

        if body._vertices is not self.body._vertices:
            return replace(self, body=body, pole=pole, phase_angle=phase_angle)

        updated = copy(self)
        object.__setattr__(updated, 'phase_angle', phase_angle)
        object.__setattr__(updated, 'pole', pole)
        object.__setattr__(updated, 'body', body)

        pole_changed = pole != self.pole
        heating_changed = pole_changed or not _same_rotation(body, self.body)
        if pole_changed:
            BaseScene.__post_init__(updated)
        if heating_changed or phase_angle != self.phase_angle:
            raycaster = Raycaster(updated.body.vertices())
            updated._initialize_directional_parameters(
                raycaster, include_solar=heating_changed
            )
            del raycaster

        material = body.material
        previous = self.body.material
        equilibrium_changed = heating_changed or (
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

    def _fourier_parameters(self) -> tuple[NDArray, NDArray]:
        """Return the cached visibility-weighted solar-heating spectrum.

        Returns:
            tuple[NDArray, NDArray]:
                Read-only dimensionless coefficients and phases in
                radians, each with shape (N, expansion_order + 1).
                Harmonic k uses its own phase; order zero contributes
                coeff[:, 0] / 2.
        """

        return self._thermal_input_coefficients, self._thermal_input_phase

    def _harmonic_parameters(self, order: int) -> tuple[NDArray, NDArray]:
        """Return one cached solar-heating harmonic's coefficient and phase.

        Arguments:
            order (int):
                Harmonic order in [0, expansion_order].

        Returns:
            tuple[NDArray, NDArray]:
                Read-only dimensionless coefficients and phases in
                radians, each with shape (N,), in facet order.
        """

        return (
            self._thermal_input_coefficients[:, order],
            self._thermal_input_phase[:, order],
        )

    def thermal_input_factor(self, t: float | NDArray) -> NDArray:
        """Return Fourier-approximated solar-heating factors.

        The expanded quantity is the facet-averaged unoccluded fraction
        times max(solar_mu, 0).

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Dimensionless heating factors with shape (N, T) for
                T sampling times, in facet and time order. Scalar input
                gives shape (N, 1), and empty input gives shape (N, 0).
                The truncated series is bounded to [0, 1]; expansion
                order zero gives the mean heating factor q0 / 2.
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.ndim != 1 or not np.all(np.isfinite(t)):
            raise ValueError(
                't must be a finite scalar or one-dimensional array'
            )
        visibility = _evaluate_fourier_series(
            self._thermal_input_coefficients,
            self._thermal_input_phase,
            self.body.angular_frequency * t,
        )
        return np.clip(visibility, 0.0, 1.0)

    def observer_visibility(self, t: float | NDArray) -> NDArray:
        """Return Fourier-approximated observer projection factors.

        The expanded quantity is the facet-averaged unoccluded fraction
        times max(observer_mu, 0).

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Dimensionless projection factors with shape (N, T) for
                T sampling times, in facet and time order. Scalar input
                gives shape (N, 1). The truncated series is bounded to
                [0, 1].
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.ndim != 1 or not np.all(np.isfinite(t)):
            raise ValueError(
                't must be a finite scalar or one-dimensional array'
            )
        visibility = _evaluate_fourier_series(
            self._observer_visibility_coefficients,
            self._observer_visibility_phase,
            self.body.angular_frequency * t,
        )
        return np.clip(visibility, 0.0, 1.0)

    @property
    def equilibrium_temperature(self) -> NDArray:
        """Return facet equilibrium temperatures including thermal coupling.

        The balance is emissivity * SIGMA_SB * (I - emissivity * lambda)
        @ T0**4 = thermal_input * q0 / 2, with elementwise powers.
        Thermal absorptivity equals emissivity. Reflected thermal
        radiation is omitted.

        Returns:
            NDArray:
                Read-only, nonnegative baseline temperatures in kelvin
                with shape (N,), in initial facet order. Unilluminated
                facets can receive heat from other facets.
        """

        temperature = self._equilibrium_cache
        if temperature is None:
            emissivity = self.body.material.effective_emissivity
            absorbed_flux = self.thermal_input * self.q0 / 2.0
            temperature = thermal._coupled_equilibrium_temperature(
                emissivity,
                self._thermal_coupling,
                absorbed_flux,
            )
            temperature.setflags(write=False)
            object.__setattr__(self, '_equilibrium_cache', temperature)
        return temperature

    def _thermal_response_parameters(self) -> tuple[NDArray, NDArray]:
        """Return harmonic temperature amplitudes and delays with coupling.

        The response is linearized about equilibrium_temperature.
        The surface contribution for order n is
        amplitude * cos(n*body.angular_frequency*t - heating_phase - delay).

        Returns:
            tuple[NDArray, NDArray]:
                Read-only, nonnegative amplitudes in kelvin and phase
                delays in radians, each with shape (N, expansion_order),
                in facet order. Columns correspond to orders 1 through
                expansion_order. For expansion_order = 0, both arrays
                have shape (N, 0). Delays are relative to each facet's
                heating phase and can be positive or negative. Phase
                is undefined when the amplitude is zero.
        """

        cache = self._thermal_response_cache
        if cache is not None:
            return cache

        material = self.body.material
        if self.expansion_order > 0:
            frequency = self.body.angular_frequency * np.arange(
                1, self.expansion_order + 1
            )
            forcing = np.column_stack([
                self._harmonic_parameters(order)[0] * self.thermal_input
                for order in range(1, self.expansion_order + 1)
            ])
            phase = np.column_stack([
                self._harmonic_parameters(order)[1]
                for order in range(1, self.expansion_order + 1)
            ])
            amplitude, delay = thermal._coupled_thermal_response(
                material.thermal_inertia,
                material.effective_emissivity,
                self.equilibrium_temperature,
                frequency,
                self._thermal_coupling,
                forcing,
                phase,
            )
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
