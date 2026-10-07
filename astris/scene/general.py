#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scenes for general surface meshes with mutual facet occultation."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..coordinate import observer_direction, sun_direction
from ..geometry import Raycaster
from . import thermal
from .base import BaseScene
from .fourier import _evaluate_fourier_series, _visibility_fourier_parameters

__all__ = ['Scene']


def _compute_radiative_parameters(
    scene: BaseScene, spin_phase: NDArray
) -> dict[str, NDArray]:
    """Return radiative coupling and directional Fourier parameters.

    Arguments:
        scene (BaseScene):
            Body, pole, observer phase angle, and maximum harmonic order.
        spin_phase (NDArray):
            Uniform phases 2*pi*j/P for j=0,...,P-1 in radians, with
            shape (P,). P must be at least 2*expansion_order + 1.

    Returns:
        dict[str, NDArray]:
            Parameters keyed by Scene attribute names: radiative coupling
            with shape (N, N), and observer projection and heating spectra
            with shape (N, expansion_order + 1).
            Coupling and Fourier coefficients are dimensionless; Fourier
            phases are in radians. All arrays are in facet order.
    """

    raycaster = Raycaster(scene.body.vertices())
    coupling = thermal._compute_thermal_coupling(
        scene.body, raycaster.facet_visibility()
    )
    solar = sun_direction(spin_phase, scene.pole)
    solar_visibility = np.column_stack([
        raycaster._eval(direction) for direction in solar
    ])
    coeff, phase = _visibility_fourier_parameters(
        scene.expansion_order,
        solar_visibility,
        scene.body.normals() @ solar.T,
    )
    observer = observer_direction(spin_phase, scene.pole, scene.phase_angle)
    observer_visibility = np.column_stack([
        raycaster._eval(direction) for direction in observer
    ])
    observer_coeff, observer_phase = _visibility_fourier_parameters(
        scene.expansion_order,
        observer_visibility,
        scene.body.normals() @ observer.T,
    )
    return {
        '_thermal_coupling': coupling,
        '_observer_visibility_coefficients': observer_coeff,
        '_observer_visibility_phase': observer_phase,
        '_thermal_input_coefficients': coeff,
        '_thermal_input_phase': phase,
    }


@dataclass(frozen=True, eq=False)
class Scene(BaseScene):
    """Immutable scene with sampled illumination of a general surface mesh.

    Solar and observer visibility are facet-averaged. Heating and
    observer projection use visibility times the positive incidence
    cosine, with independent Fourier phases for each harmonic.
    Solar and observer projections use truncated Fourier series bounded
    to [0, 1].
    Thermal coupling uses facet centroids and binary mutual visibility.
    Other arguments are the same as BaseScene.

    Arguments:
        n_sampling (int):
            Positive number of uniformly spaced spin phases over one
            rotation, excluding the repeated endpoint. Must be at least
            2 * expansion_order + 1. Keyword-only; defaults to 360.
    """

    n_sampling: int = field(default=360, kw_only=True)
    _thermal_coupling: NDArray = field(init=False, repr=False)
    _observer_visibility_coefficients: NDArray = field(init=False, repr=False)
    _observer_visibility_phase: NDArray = field(init=False, repr=False)
    _thermal_input_coefficients: NDArray = field(init=False, repr=False)
    _thermal_input_phase: NDArray = field(init=False, repr=False)
    _equilibrium_cache: tuple[tuple[float, float], NDArray] | None = field(
        default=None,
        init=False,
        repr=False,
    )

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

        spin_phase = np.linspace(0, 2 * np.pi, self.n_sampling, endpoint=False)
        parameters = _compute_radiative_parameters(self, spin_phase)
        for name, values in parameters.items():
            values.setflags(write=False)
            object.__setattr__(self, name, values)

        # cache the thermal response parameters
        self._thermal_response_parameters()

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

    def _thermal_input_factor(self, t: float | NDArray) -> NDArray:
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

    def _observer_visibility(self, t: float | NDArray) -> NDArray:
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
                with shape (N,), in initial facet order, using the current
                material properties. Unilluminated facets can receive
                heat from other facets.

        Raises:
            numpy.linalg.LinAlgError:
                The radiative balance matrix is singular.
            ValueError:
                The balance has nonfinite or negative emitted fluxes.
        """

        material = self.body.material
        key = (material.albedo, material.emissivity)
        cache = self._equilibrium_cache
        if cache is not None and cache[0] == key:
            return cache[1]

        albedo, emissivity = key
        absorbed_flux = self.solar_flux * (1.0 - albedo) * self.q0 / 2.0
        temperature = thermal._coupled_equilibrium_temperature(
            emissivity, self._thermal_coupling, absorbed_flux
        )
        temperature.setflags(write=False)
        object.__setattr__(self, '_equilibrium_cache', (key, temperature))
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
            inertia, emissivity, albedo = key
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
                inertia, emissivity, self.equilibrium_temperature,
                frequency, self._thermal_coupling, forcing, phase,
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
            (
                key,
                amplitude,
                delay,
            ),
        )
        return amplitude, delay
