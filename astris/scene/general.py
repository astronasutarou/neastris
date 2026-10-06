#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scenes for general surface meshes with mutual facet occultation."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..geometry import Raycaster, observer_direction, sun_direction
from .base import BaseScene
from .thermal import _SIGMA_SB

__all__ = ['Scene']


def _sampled_fourier_parameters(
    m: int, samples: NDArray
) -> tuple[NDArray, NDArray]:
    """Return cosine amplitudes and phases of a sampled periodic series.

    The series is a_0 / 2 + sum(a_k * cos(k * spin_phase - delta_k)).
    Samples cover one rotation at spin_phase = 2*pi*j/P for j=0,...,P-1,
    excluding the repeated endpoint.

    Arguments:
        m (int):
            Nonnegative maximum harmonic order.
        samples (NDArray):
            Finite dimensionless real samples with shape (N, P), in
            facet and phase order. P must be at least 2*m + 1.

    Returns:
        tuple[NDArray, NDArray]:
            Dimensionless coefficients and phases in radians, each
            with shape (N, m + 1). The zeroth coefficient is twice the
            mean; higher-order amplitudes are nonnegative. Phases lie
            in [-pi, pi], independently for each order. Order zero
            and zero-amplitude terms have phase zero.
    """

    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise TypeError('m must be an integer')
    if m < 0:
        raise ValueError('m must be nonnegative')
    m = int(m)
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or not np.all(np.isfinite(samples)):
        raise ValueError('samples must be a finite array with shape (N, P)')
    if samples.shape[1] < 2 * m + 1:
        raise ValueError('at least 2*m + 1 samples are required')

    spectrum = np.fft.rfft(samples, axis=1, norm='forward')[:, :m + 1]
    amplitude = 2.0 * np.abs(spectrum)
    # cos(k*phase - delta) has complex coefficient a_k * exp(-i*delta) / 2.
    phase = np.where(amplitude == 0.0, 0.0, -np.angle(spectrum))
    amplitude[:, 0] = 2.0 * spectrum[:, 0].real
    phase[:, 0] = 0.0
    return amplitude, phase


def _solar_fourier_parameters(
    m: int, visibility: NDArray, mu: NDArray
) -> tuple[NDArray, NDArray]:
    """Return amplitudes and phases of visibility-weighted solar heating.

    The sampled illumination is visibility * max(mu, 0). Its series
    is a_0 / 2 + sum(a_k * cos(k * spin_phase - delta_k), k=1,...,m).
    Samples cover one rotation at spin_phase = 2*pi*j/P for j=0,...,P-1,
    excluding the repeated endpoint. The zeroth coefficient is twice
    the mean illumination.

    Arguments:
        m (int):
            Nonnegative maximum harmonic order.
        visibility (NDArray):
            Finite visible fractions in [0, 1] with shape (N, P), as
            returned by Raycaster.evaluate. P must be at least 2*m + 1.
        mu (NDArray):
            Finite signed solar-incidence cosines with shape (N, P), as
            returned by solar_mu at the same spin phases and in the
            same facet order. Negative cosines contribute no heating.

    Returns:
        tuple[NDArray, NDArray]:
            Nonnegative dimensionless amplitudes and phases in radians,
            each with shape (N, m + 1). Columns are orders 0 through m.
            Phases lie in [-pi, pi] and are independent for each order.
            Order zero and zero-amplitude terms have phase zero.
    """

    visibility = np.asarray(visibility, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    if visibility.ndim != 2 or mu.shape != visibility.shape:
        raise ValueError(
            'visibility and mu must have the same shape (N, P)'
        )
    if not np.all(np.isfinite(visibility)) or np.any(
        (visibility < 0.0) | (visibility > 1.0)
    ):
        raise ValueError('visibility must contain finite fractions in [0, 1]')
    if not np.all(np.isfinite(mu)):
        raise ValueError('mu must contain only finite cosines')
    illumination = visibility * np.maximum(mu, 0.0)
    return _sampled_fourier_parameters(m, illumination)


@dataclass(frozen=True, eq=False)
class Scene(BaseScene):
    """Immutable scene with sampled illumination of a general surface mesh.

    Solar and observer visibility are facet-averaged. Heating uses
    solar visibility times positive solar_mu, with independent Fourier
    phases for each harmonic. Observer visibility uses a truncated
    Fourier series bounded to [0, 1].
    Thermal coupling uses facet centroids and binary mutual visibility.
    Other arguments are the same as BaseScene.

    Arguments:
        n_sampling (int):
            Positive number of uniformly spaced spin phases over one
            rotation, excluding the repeated endpoint. Must be at least
            2 * expansion_order + 1. Keyword-only; defaults to 3600.
    """

    n_sampling: int = field(default=3600, kw_only=True)
    _raycaster: Raycaster = field(init=False, repr=False)
    _thermal_coupling: NDArray = field(init=False, repr=False)
    _solar_visibility_coefficients: NDArray = field(init=False, repr=False)
    _solar_visibility_phase: NDArray = field(init=False, repr=False)
    _observer_visibility_coefficients: NDArray = field(init=False, repr=False)
    _observer_visibility_phase: NDArray = field(init=False, repr=False)
    _coefficients: NDArray = field(init=False, repr=False)
    _phase: NDArray = field(init=False, repr=False)
    _equilibrium_cache: tuple[tuple[float, float], NDArray] | None = field(
        default=None, init=False, repr=False,
    )
    _thermal_response_cache: (
        tuple[tuple[float, float, float], NDArray, NDArray] | None
    ) = field(default=None, init=False, repr=False)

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
        solar = sun_direction(spin_phase, self.pole)
        observer = observer_direction(spin_phase, self.pole, self.phase_angle)
        object.__setattr__(self, '_raycaster', Raycaster(self.body.vertices()))
        coupling = self._compute_thermal_coupling()
        solar_visibility = np.column_stack([
            self._raycaster._eval(direction) for direction in solar
        ])
        observer_visibility = np.column_stack([
            self._raycaster._eval(direction) for direction in observer
        ])
        solar_coeff, solar_phase = _sampled_fourier_parameters(
            self.expansion_order, solar_visibility
        )
        observer_coeff, observer_phase = _sampled_fourier_parameters(
            self.expansion_order, observer_visibility
        )
        coeff, phase = _solar_fourier_parameters(
            self.expansion_order, solar_visibility,
            self.body.normals() @ solar.T,
        )
        for name, values in (
            ('_thermal_coupling', coupling),
            ('_solar_visibility_coefficients', solar_coeff),
            ('_solar_visibility_phase', solar_phase),
            ('_observer_visibility_coefficients', observer_coeff),
            ('_observer_visibility_phase', observer_phase),
            ('_coefficients', coeff),
            ('_phase', phase),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)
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

        return self._coefficients, self._phase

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

        return self._coefficients[:, order], self._phase[:, order]

    def _observer_visibility(self, t: NDArray) -> NDArray:
        """Return Fourier-approximated observer visibility at sampling times.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds as a one-dimensional
                array, measured from the initial geometry.

        Returns:
            NDArray:
                Visible fractions with shape (N, t.size), in facet
                and time order. The truncated series is bounded to
                [0, 1]; facet orientation is accounted for by observer_mu.
        """

        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1 or not np.all(np.isfinite(t)):
            raise ValueError('t must be a finite one-dimensional array')
        spin_phase = self.body.angular_frequency * t[np.newaxis, ...]
        coeff = self._observer_visibility_coefficients
        phase = self._observer_visibility_phase
        visibility = np.broadcast_to(
            coeff[..., 0, np.newaxis] / 2, (len(self.body.facets), t.size)
        ).copy()
        for order in range(1, self.expansion_order + 1):
            visibility += coeff[..., order, np.newaxis] * np.cos(
                order * spin_phase - phase[..., order, np.newaxis]
            )
        return np.clip(visibility, 0.0, 1.0)

    def _compute_thermal_coupling(self) -> NDArray:
        """Return centroid-approximated radiative coupling between facets.

        lambda[i, j] multiplies the outgoing flux density of facet j
        to give its contribution to the irradiance on facet i, assuming
        Lambertian emission. For centroid separation r and direction
        e from i to j, lambda[i, j] = V[i, j] * area[j] *
        max(normal[i] @ e, 0) * max(-normal[j] @ e, 0) / (pi * r**2).
        V uses the centroid-to-centroid segment; partial occultation
        is not represented. Material properties are excluded.

        Returns:
            NDArray:
                Nonnegative, dimensionless coefficients with shape
                (N, N), in facet order. Rows receive flux from columns.
                Self-coupling, coincident centroids, blocked pairs, and
                facets that do not face each other have zero coupling.
                The matrix obeys area[i] * lambda[i, j] =
                area[j] * lambda[j, i].
        """

        centroids = self.body.vertices().mean(axis=1)
        normals = self.body.normals()
        areas = self.body.areas
        visibility = self._raycaster.facet_visibility()
        i, j = np.nonzero(np.triu(visibility, k=1))
        direction = centroids[j] - centroids[i]
        distance = np.linalg.norm(direction, axis=1)
        distinct = distance > 0.0
        i, j = i[distinct], j[distinct]
        direction = direction[distinct] / distance[distinct, np.newaxis]
        mu_i = np.maximum(np.sum(normals[i] * direction, axis=1), 0.0)
        mu_j = np.maximum(-np.sum(normals[j] * direction, axis=1), 0.0)
        kernel = mu_i * mu_j / (np.pi * distance[distinct]**2)

        coupling = np.zeros((areas.size, areas.size), dtype=np.float64)
        coupling[i, j] = areas[j] * kernel
        coupling[j, i] = areas[i] * kernel
        return coupling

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
        balance = np.eye(len(self.body.facets)) - (
            emissivity * self._thermal_coupling
        )
        absorbed_flux = self.solar_flux * (1.0 - albedo) * self.q0 / 2.0
        emitted_flux = np.linalg.solve(balance, absorbed_flux)
        if not np.all(np.isfinite(emitted_flux)) or np.any(emitted_flux < 0.0):
            raise ValueError(
                'thermal coupling yields nonfinite or negative emitted fluxes'
            )
        temperature = (emitted_flux / (emissivity * _SIGMA_SB))**0.25
        temperature.setflags(write=False)
        object.__setattr__(self, '_equilibrium_cache', (key, temperature))
        return temperature

    def _thermal_response_parameters(self) -> tuple[NDArray, NDArray]:
        """Return harmonic temperature amplitudes and delays with coupling.

        The response is linearized about T0 = equilibrium_temperature.
        For harmonic n, the complex surface-temperature response u_n obeys
        (R + (1+i)*Gamma*sqrt(n*omega/2)*I) @ u_n
        = thermal_input * a_n * exp(-i*phi_n), where
        R = (I - emissivity*lambda)
        @ diag(4*emissivity*SIGMA_SB*T0**3).
        Here lambda is the radiative coupling matrix, omega is the body's
        angular frequency, Gamma is thermal inertia, and a_n and phi_n
        are the heating Fourier coefficient and phase. The surface
        contribution is amplitude * cos(n*omega*t - phi_n - delay).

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
            N = len(self.body.facets)
            inertia, emissivity, albedo = key
            t0 = self.equilibrium_temperature[..., np.newaxis]

            frequency = (
                self.body.angular_frequency
                * np.arange(1, self.expansion_order + 1)[
                    ..., np.newaxis, np.newaxis
                ]
            )

            hr = 4 * emissivity * _SIGMA_SB * t0**3
            λ = (np.eye(N) - emissivity * self._thermal_coupling) * hr.T
            Φ = inertia * np.sqrt(frequency / 2) * np.eye(N)
            Σ = Φ + λ

            b = np.column_stack([
                self._harmonic_parameters(order)[0] * self.thermal_input
                for order in range(1, self.expansion_order + 1)
            ]).T[..., np.newaxis]
            φ = np.column_stack([
                self._harmonic_parameters(order)[1]
                for order in range(1, self.expansion_order + 1)
            ]).T[..., np.newaxis]

            q = np.linalg.solve(
                np.block([[Σ, -Φ], [Φ, Σ]]),
                np.concatenate([b * np.cos(φ), -b * np.sin(φ)], axis=1),
            )
            qx, qy = np.split(q, 2, axis=1)

            amplitude = np.hypot(qx, qy).T.reshape(N, -1)
            delay = np.arctan2(-qy, qx).T.reshape(N, -1) - φ[..., 0].T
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
