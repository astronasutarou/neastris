#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared asteroid placement, observation, and thermal response."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Self

from matplotlib.cbook import normalize_kwargs
from matplotlib.pyplot import get_cmap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..body import Body
from ..emission import Blackbody
from ..material import BaseMaterial
from .thermal import _normalized_thermal_profile

__all__ = ['BaseScene']


_SOLAR_CONSTANT = np.array(1361.1664)  # Solar constant in W/m²
_SOLAR_CONSTANT.setflags(write=False)


def _normalize_phase_angle(phase_angle: float) -> float:
    """Return a finite scalar observer phase angle in [-pi, pi]."""

    angle = np.asarray(phase_angle, dtype=np.float64)
    if (
        angle.ndim != 0
        or not np.isfinite(angle)
        or not -np.pi <= angle <= np.pi
    ):
        raise ValueError('phase_angle must lie in [-pi, pi] radians')
    return float(angle)


def _normalize_pole(pole: ArrayLike) -> tuple[float, float]:
    """Return finite pole coordinates with latitude in [-pi/2, pi/2]."""

    angles = np.asarray(pole, dtype=np.float64)
    if angles.shape != (2,) or not np.all(np.isfinite(angles)):
        raise ValueError('pole must contain a finite longitude and latitude')
    if not -np.pi / 2 <= angles[1] <= np.pi / 2:
        raise ValueError('pole latitude must lie in [-pi/2, pi/2] radians')
    return float(angles[0]), float(angles[1])


@dataclass(frozen=True, eq=False)
class BaseScene(ABC):
    """Abstract scene for a spinning model in an external observation frame.

    The external Sun direction is +x. The observer lies in the external
    xy plane, whose normal is +z. All angles are radians. Ecliptic positions
    can be converted to this frame with coordinate.ecliptic_to_scene_angles.

    Model +z is aligned with pole using the fixed active rotation
    Q = Rz(longitude) @ Ry(pi / 2 - latitude). At time t, the model spins
    first, so the full transform is Q @ Rz(body.angular_frequency * t).
    At the north pole, longitude still sets the initial orientation of
    model +x and +y.

    Scene, body, facet, and material attributes are immutable.
    Subclasses provide heating harmonics, incidence-weighted
    observer visibility, equilibrium temperatures, and thermal responses.
    Incidence cosines are signed geometric values.

    Arguments:
        body (Body):
            Body whose surface receives solar heating.
        distance (float):
            Heliocentric distance in astronomical units.
        phase_angle (float):
            Finite observation phase angle in [-pi, pi] radians.
            Defaults to +π/2.
        pole (tuple[float, float]):
            Finite spin-axis longitude and latitude in the external frame.
            Latitude must lie in [-pi / 2, pi / 2]. Keyword-only;
            defaults to (0.0, np.pi / 2.0).
        subsurface_depth (float):
            Bottom depth of the thermal profile in meters.
            Keyword-only; defaults to 1.0 m.
        expansion_order (int):
            Nonnegative maximum Fourier harmonic order. Keyword-only;
            defaults to 16.
    """

    body: Body
    distance: float
    phase_angle: float = np.pi / 2.0
    subsurface_depth: float = field(default=1.0, kw_only=True)
    pole: tuple[float, float] = field(default=(0.0, np.pi / 2.0), kw_only=True)
    expansion_order: int = field(default=16, kw_only=True)
    _rotation_matrix: NDArray = field(init=False, repr=False)
    _equilibrium_cache: NDArray | None = field(
        default=None, init=False, repr=False
    )
    _thermal_response_cache: tuple[NDArray, NDArray] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Validate the body, observation angles, and Fourier order."""

        if not isinstance(self.body, Body):
            raise TypeError('body must be a Body instance')
        for name in ('distance', 'subsurface_depth'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar')
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, 'pole', _normalize_pole(self.pole))
        object.__setattr__(
            self, 'phase_angle', _normalize_phase_angle(self.phase_angle)
        )
        if not isinstance(
            self.expansion_order, (int, np.integer)
        ) or isinstance(self.expansion_order, (bool, np.bool_)):
            raise TypeError('expansion_order must be an integer')
        if self.expansion_order < 0:
            raise ValueError('expansion_order must be nonnegative')
        object.__setattr__(self, 'expansion_order', int(self.expansion_order))

        longitude, latitude = self.pole
        cos_lon, sin_lon = np.cos(longitude), np.sin(longitude)
        cos_lat, sin_lat = np.cos(latitude), np.sin(latitude)
        rotation_matrix = np.array([
            [cos_lon * sin_lat, -sin_lon, cos_lon * cos_lat],
            [sin_lon * sin_lat, cos_lon, sin_lon * cos_lat],
            [-cos_lat, 0.0, sin_lat],
        ])
        rotation_matrix.setflags(write=False)
        object.__setattr__(self, '_rotation_matrix', rotation_matrix)

    def with_updated_params(
        self,
        *,
        phase_angle: float | None = None,
        pole: ArrayLike | None = None,
        thermal_inertia: float | None = None,
        opening_angle: float | None = None,
        covering_factor: float | None = None,
        material: BaseMaterial | None = None,
    ) -> Self:
        """Return a new scene with updated observation or material values.

        Arguments:
            phase_angle (float or None):
                Finite observer phase angle in [-pi, pi] radians.
            pole (ArrayLike or None):
                Finite spin-axis longitude and latitude in radians.
                Latitude must lie in [-pi/2, pi/2].
            thermal_inertia (float or None):
                Finite, positive thermal inertia in J/(m²·K·s^0.5).
                Preserves the material type and its other properties.
            opening_angle (float or None):
                Crater opening half-angle in [0, pi/2] radians.
                Preserves the material type and its other properties.
            covering_factor (float or None):
                Fraction of projected facet area covered by craters,
                in [0, 1]. Preserves the material type and other properties.
            material (BaseMaterial or None):
                Immutable material instance for all facets. Cannot be
                specified together with thermal_inertia, opening_angle,
                or covering_factor.
                All arguments are keyword-only. Omitted arguments and
                None preserve their current values.

        Returns:
            BaseScene:
                A new instance of the same concrete class. Other scene
                settings and the body's geometry and spin are preserved.
        """

        material_updates = {
            name: value for name, value in (
                ('thermal_inertia', thermal_inertia),
                ('opening_angle', opening_angle),
                ('covering_factor', covering_factor),
            ) if value is not None
        }
        if material is not None and material_updates:
            raise ValueError(
                f'material and {", ".join(material_updates)} '
                'cannot both be specified'
            )
        if material is not None and not isinstance(material, BaseMaterial):
            raise TypeError('material must be a BaseMaterial instance')
        if phase_angle is None:
            phase_angle = self.phase_angle
        phase_angle = _normalize_phase_angle(phase_angle)
        pole = _normalize_pole(self.pole if pole is None else pole)
        if material is None:
            material = self.body.material
        for name, value in material_updates.items():
            scalar = np.asarray(value, dtype=np.float64)
            if scalar.ndim != 0:
                raise ValueError(f'{name} must be a finite scalar')
            material_updates[name] = float(scalar)
        if material_updates:
            material = replace(material, **material_updates)
        return self._with_updated_params(
            phase_angle=phase_angle, pole=pole, material=material
        )

    @abstractmethod
    def _with_updated_params(
        self,
        *,
        phase_angle: float,
        pole: tuple[float, float],
        material: BaseMaterial,
    ) -> Self:
        """Return a scene with normalized parameters and valid cached values.

        Arguments:
            phase_angle (float):
                Validated observer phase angle in radians.
            pole (tuple[float, float]):
                Validated spin-axis longitude and latitude in radians.
            material (BaseMaterial):
                Immutable material for the new scene.

        Returns:
            BaseScene:
                A new instance of the same concrete class.
        """

        raise NotImplementedError

    @property
    def pole_vector(self) -> NDArray:
        """Return the spin-axis unit direction in the external frame.

        Returns:
            NDArray:
                Direction [cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat)]
                with shape (3,).
        """

        return self._rotation_matrix[:, 2]

    @property
    def sun_direction(self) -> NDArray:
        """Return the common direction toward the Sun for parallel light.

        Returns:
            NDArray:
                External-frame unit direction [1, 0, 0] with shape (3,).
                Incoming photons travel in the opposite direction.
        """

        return np.array([1.0, 0.0, 0.0])

    @property
    def observer_direction(self) -> NDArray:
        """Return the external observer direction at this Scene's phase angle.

        Phase is measured from external +x toward +y, with the observer
        on +y at pi / 2. The angle must be finite and lie in [-pi, pi].

        Returns:
            NDArray:
                External-frame unit direction with shape (3,).
        """

        phase_angle = self.phase_angle
        return np.array([np.cos(phase_angle), np.sin(phase_angle), 0.0])

    def normals(self, t: float) -> NDArray:
        """Return external-frame facet normals after model spin and placement.

        Arguments:
            t (float):
                Finite scalar time in seconds from the initial model
                geometry. Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                External-frame unit normals with shape (N, 3), in facet
                order, using Q @ Rz(body.angular_frequency * t).
        """

        return self.body.normals(t) @ self._rotation_matrix.T

    def vertices(self, t: float = 0.0) -> NDArray:
        """Return external-frame facet vertices after model spin and placement.

        Arguments:
            t (float):
                Finite scalar time in seconds from the initial model
                geometry. Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                External-frame vertices with shape (N, 3, 3), in facet
                order, using Q @ Rz(body.angular_frequency * t).
        """

        return self.body.vertices(t) @ self._rotation_matrix.T

    def patches(
        self,
        t: float = 0.0,
        mode: str = 'normal',
        cmap: str = 'inferno',
        wavelength: float = 5.0,
        percentile: tuple[float, float] = (2.0, 98.0),
        **options,
    ) -> Poly3DCollection:
        """Return colored facet polygons in the external coordinate frame.

        In normal mode, RGB channels encode external-frame unit normal
        components n as 1 / (1 + exp(-n)). Scalar modes use the specified
        percentiles across facets at time t as color limits. Temperature
        modes also accept explicit limits through vmin and vmax.

        Arguments:
            t (float):
                Finite scalar time in seconds from the initial model
                geometry. Negative times rotate in the opposite direction.
                Defaults to 0.0.
            mode (str):
                Face color quantity. Following options are available:

                - Surface normal: unit normal in the external frame.
                  [normal]
                - Surface temperature: temperature at zero depth in kelvin.
                  [temp, temperature]
                - Solar heating factor: visible fraction times the positive
                  solar-incidence cosine.
                  [solar, irradiation, reflect, lambert]
                - Observer projection factor: visible fraction times the
                  positive observer-incidence cosine.
                  [observer, visibility]
                - Spectral radiance: blackbody emission per unit surface
                  area, solid angle, and wavelength.
                  [thermal, radiance]
                - Spectral radiant intensity: spectral radiance times the
                  visible projected area.
                  [intensity]
                - Reflected radiant intensity: reflected solar power per
                  unit solid angle, integrated over wavelength.
                  [visible]

                Defaults to 'normal'.

            cmap (str):
                Matplotlib colormap name for scalar modes. Ignored for
                'normal'. Defaults to 'inferno'.
            wavelength (float):
                Wavelength in micrometers, used only by 'thermal',
                'radiance', and 'intensity'. Defaults to 5.0.
            percentile (tuple[float, float]):
                Lower and upper percentiles for scalar color limits.
                Defaults to (2.0, 98.0).
            **options:
                vmin and vmax override the lower and upper color limits
                for 'temp' and 'temperature', in kelvin. They are ignored
                for other modes.
                Additional Poly3DCollection keyword arguments, including
                Matplotlib property aliases. Edge color defaults to
                'black' and linewidth to 0.0. Face color defaults to
                the selected mode and can be overridden.

        Returns:
            Poly3DCollection:
                A Matplotlib 3D polygon collection with one polygon per
                facet, in facet order, using external-frame coordinates
                after model spin and placement according to the Scene pole.
        """

        vmin = options.pop('vmin', None)
        vmax = options.pop('vmax', None)
        vtx = self.vertices(t)

        if mode == 'normal':
            nmr = self.normals(t)
            fc = 1 / (1 + np.exp(-nmr))
        elif mode in ('temp', 'temperature'):
            ts = self.surface_temperature(t)
            tm, tM = np.percentile(ts, percentile)
            tm = tm if vmin is None else vmin
            tM = tM if vmax is None else vmax
            if tM - tm > 0:
                fc = get_cmap(cmap)((ts - tm) / (tM - tm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(ts))
        elif mode in ('solar', 'irradiation', 'reflect', 'lambert'):
            lx = self.thermal_input_factor(t)
            lm, lM = np.percentile(lx, percentile)
            if lM - lm > 0:
                fc = get_cmap(cmap)((lx - lm) / (lM - lm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
        elif mode in ('observer', 'visibility'):
            lx = self.observer_visibility(t)
            lm, lM = np.percentile(lx, percentile)
            if lM - lm > 0:
                fc = get_cmap(cmap)((lx - lm) / (lM - lm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
        elif mode in ('thermal', 'radiance'):
            lx = self.thermal_radiance(t, wavelength * 1e-6)[:, 0]
            lm, lM = np.percentile(lx, percentile)
            if lM - lm > 0:
                fc = get_cmap(cmap)((lx - lm) / (lM - lm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
        elif mode == 'intensity':
            lx = self.thermal_intensity(t, wavelength * 1e-6)[:, 0]
            lm, lM = np.percentile(lx, percentile)
            if lM - lm > 0:
                fc = get_cmap(cmap)((lx - lm) / (lM - lm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
        elif mode == 'visible':
            lx = self.reflected_intensity(t)
            lm, lM = np.percentile(lx, percentile)
            if lM - lm > 0:
                fc = get_cmap(cmap)((lx - lm) / (lM - lm))
            else:
                fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
        else:
            raise ValueError(f'Unsupported mode: {mode}')

        options = normalize_kwargs(options, Poly3DCollection)
        return Poly3DCollection(
            vtx,
            facecolors=options.pop('facecolor', fc),
            edgecolors=options.pop('edgecolor', 'black'),
            linewidths=options.pop('linewidth', 0.0),
            **options,
        )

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

    @abstractmethod
    def _harmonic_parameters(self, order: int) -> tuple[NDArray, NDArray]:
        """Return one heating harmonic's dimensionless coefficient and phase.

        Harmonic k contributes a_k * cos(k * omega * t - delta_k).
        Order zero contributes a_0 / 2 and has phase zero. Heating
        includes positive incidence and any solar occultation.

        Arguments:
            order (int):
                Harmonic order in [0, expansion_order].

        Returns:
            tuple[NDArray, NDArray]:
                Coefficients and phases, each with shape (N,), in facet
                order. Phases are radians, independently defined for
                each harmonic.
        """

    @abstractmethod
    def thermal_input_factor(self, t: float | NDArray) -> NDArray:
        """Return dimensionless solar-heating factors.

        The heating factor is the facet-averaged unoccluded fraction
        times max(solar_mu, 0), or an approximation supplied by the
        scene model.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Dimensionless heating factors in [0, 1] with shape
                (N, T) for T sampling times, in facet and time order.
                Scalar input gives shape (N, 1), and empty input gives
                shape (N, 0).
        """

    @abstractmethod
    def observer_visibility(self, t: float | NDArray) -> NDArray:
        """Return observer visibility weighted by positive incidence.

        The projection factor is the facet-averaged unoccluded fraction
        times max(observer_mu, 0), or an approximation supplied by the
        scene model.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Dimensionless projection factors in [0, 1] with shape
                (N, T) for T sampling times, in facet and time order.
                Scalar input gives shape (N, 1).
        """

    @property
    def q0(self) -> NDArray:
        """Return the zeroth solar-heating coefficient for each facet.

        Returns:
            NDArray:
                Coefficients a_0 with shape (N,), in facet order.
                The mean illumination contribution is q0 / 2.
        """

        coeff, _ = self._harmonic_parameters(0)
        return coeff

    def solar_mu(self, t: float | NDArray) -> NDArray:
        """Return signed geometric solar-incidence cosines at sampling times.

        Each column equals normals(t_i) @ sun_direction. Negative values
        indicate facets pointing away from the Sun. Occultation does
        not affect these cosines.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial model
                geometry. Scalar input is evaluated as one sampling time.
                Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                Signed cosines with shape (N, T) for T sampling times,
                preserving facet and time order, including singleton and
                empty time axes. Scalar input gives shape (N, 1).
        """

        return self._direction_mu(t, self.sun_direction)

    def observer_mu(self, t: float | NDArray) -> NDArray:
        """Return signed observer incidence cosines at sampling times.

        Each column equals normals(t_i) @ observer_direction. Negative
        values indicate facets pointing away from the observer.
        Occultation does not affect these cosines.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial model
                geometry. Scalar input is evaluated as one sampling time.
                Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                Signed cosines with shape (N, T) for T sampling times,
                preserving facet and time order, including singleton and
                empty time axes. Scalar input gives shape (N, 1).
        """

        return self._direction_mu(t, self.observer_direction)

    def relative_azimuth(self, t: float | NDArray) -> NDArray:
        """Return signed Sun-to-observer azimuth differences on each facet.

        Directions toward the Sun and observer are projected onto the
        facet's tangent plane. Positive angles follow the right-hand
        rule around its outward normal. If either direction is parallel
        to the normal, the azimuth difference is defined as zero.
        Occultation does not affect these geometric angles.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial model
                geometry. Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Signed angles in [-pi, pi] radians with shape (N, T),
                in facet and sampling-time order. Scalar input gives
                shape (N, 1), preserving singleton and empty time axes.
        """

        nx = self.solar_mu(t)
        ny = self._direction_mu(t, np.array([0.0, 1.0, 0.0]))
        nz = self._direction_mu(t, np.array([0.0, 0.0, 1.0]))
        cos_phase = np.cos(self.phase_angle)
        sin_phase = np.sin(self.phase_angle)
        observer_transverse = cos_phase * ny - sin_phase * nx

        # Equivalent to cos(phase_angle) - solar_mu * observer_mu,
        # avoiding cancellation near a direction parallel to the normal.
        tangent_dot = ny * observer_transverse + cos_phase * nz**2
        angle = np.arctan2(nz * sin_phase, tangent_dot)

        tolerance = 16 * np.finfo(np.float64).eps
        parallel = (np.hypot(ny, nz) <= tolerance) | (
            np.hypot(observer_transverse, nz) <= tolerance
        )
        return np.where(parallel, 0.0, angle)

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

    @property
    def solar_flux(self) -> float:
        """Return the solar flux at the scene's distance in W/m²."""

        return _SOLAR_CONSTANT / self.distance**2

    @property
    def thermal_input(self) -> float:
        """Return absorbed solar flux before incidence weighting, in W/m²."""

        return self.solar_flux * (1.0 - self.body.material.albedo)

    @property
    @abstractmethod
    def equilibrium_temperature(self) -> NDArray:
        """Return baseline facet temperatures from the scene's thermal model.

        Returns:
            NDArray:
                Nonnegative baseline temperatures in kelvin with shape
                (N,), in facet order, using current material properties.
        """

    @abstractmethod
    def _thermal_response_parameters(self) -> tuple[NDArray, NDArray]:
        """Return harmonic temperature amplitudes and phase delays.

        Amplitudes include the absorbed solar flux and heating Fourier
        coefficients. Delays are relative to each harmonic's heating
        phase, evaluated about equilibrium_temperature.

        Returns:
            tuple[NDArray, NDArray]:
                Read-only amplitudes in kelvin and delays in radians,
                each with shape (N, expansion_order), in
                facet order. Columns correspond to orders 1 through
                expansion_order; order zero gives shape (N, 0). Phase
                is undefined when the amplitude is zero.
        """

    @property
    def temperature_shift(self) -> NDArray:
        """Return the second-order mean-temperature shift from harmonic n=1.

        The shift is -3 * A**2 / (4 * T0), where A is the first-order
        surface-temperature amplitude at body.angular_frequency and
        T0 is equilibrium_temperature.

        Returns:
            NDArray:
                Nonpositive shifts in kelvin with shape (N,), in facet
                order. Zero for T0 = 0 or expansion_order = 0.

        Notes:
            This formula gives an approximate shift using only the n=1
            harmonic; contributions from higher harmonics are omitted.
        """

        t0 = self.equilibrium_temperature
        if self.expansion_order == 0:
            return np.zeros_like(t0)

        amplitude, _ = self._thermal_response_parameters()
        return -0.75 * np.divide(
            amplitude[:, 0] ** 2, t0, out=np.zeros_like(t0), where=t0 > 0.0
        )

    def projected_area(self, t: float | NDArray) -> NDArray:
        """Return the visible projected area of each facet at the given times.

        Facet area is multiplied by the incidence-weighted observer
        visibility. General scenes use Fourier-approximated projection
        factors.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds, as a scalar or
                one-dimensional array measured from the initial geometry.

        Returns:
            NDArray:
                Nonnegative projected areas with shape (N, T) for T
                sampling times, preserving facet and time order.
                Scalar input gives shape (N, 1).
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        return self.body.areas[..., np.newaxis] * self.observer_visibility(t)

    def reflected_intensity(self, t: float | NDArray) -> NDArray:
        """Return each facet's bolometric reflected radiant intensity.

        Reflection follows body.material.brdf using incidence cosines
        and the signed Sun-to-observer relative azimuth.
        Only facets facing both the Sun and the observer contribute.
        Solar and observer visibility are averaged independently over
        each facet; general scenes use Fourier approximations.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds, as a scalar or
                one-dimensional array measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Nonnegative radiant intensities with shape (N, T) for T
                sampling times, in facet and sampling-time order.
                Scalar input gives shape (N, 1). Units are W/sr when
                vertex coordinates are in meters. All wavelengths are
                integrated.
        """

        t = np.atleast_1d(t)
        μ_in = self.solar_mu(t)
        μ_out = self.observer_mu(t)
        φ = self.relative_azimuth(t)
        active = (μ_in > 0.0) & (μ_out > 0.0)
        brdf = np.zeros_like(μ_in)
        brdf[active] = self.body.material.brdf(
            μ_in[active],
            μ_out[active],
            φ[active],
        )

        return (
            (self.solar_flux * brdf)
            * self.thermal_input_factor(t)
            * self.projected_area(t)
        )

    def temperature_profile(self, t: NDArray, z: NDArray) -> NDArray:
        """Evaluate the temperature series at sampling times and depths.

        The baseline is equilibrium_temperature + temperature_shift.
        Harmonic n has response amplitude and delay at
        n * body.angular_frequency, evaluated at equilibrium_temperature,
        with cosine argument
        ``n * angular_frequency * t - harmonic_phase - delay``.

        Arguments:
            t (NDArray):
                Sampling times in seconds, as a one-dimensional array.
                Scalar input is evaluated as one sampling time.
            z (NDArray):
                Depths below the surface in meters, as a one-dimensional
                array, measured into each facet independently of model z.
                Scalar input is evaluated as one sampling depth.

        Returns:
            NDArray:
                Temperatures in kelvin with shape (N, T, Z) for N facets,
                T sampling times, and Z sampling depths. Axes follow the
                input facet, time, and depth order, including singleton
                axes and empty time or depth axes.
        """

        t = np.atleast_1d(t)[np.newaxis, ..., np.newaxis]
        z = np.atleast_1d(z)[np.newaxis, np.newaxis, ...]

        t0 = self.equilibrium_temperature[..., np.newaxis, np.newaxis]
        ω = self.body.angular_frequency
        α = self.body.material.thermal_diffusivity
        amplitude, delay = self._thermal_response_parameters()

        mean_temperature = (
            t0 + self.temperature_shift[..., np.newaxis, np.newaxis]
        )
        temp = np.broadcast_to(
            mean_temperature, (t0.size, t.size, z.size)
        ).copy()

        for n in range(1, self.expansion_order + 1):
            _, phase = self._harmonic_parameters(n)
            φ = phase[..., np.newaxis, np.newaxis]
            δ = delay[..., n - 1, np.newaxis, np.newaxis]
            sn = np.sqrt(n * ω / 2 / α)

            temp += (
                amplitude[..., n - 1, np.newaxis, np.newaxis]
                * _normalized_thermal_profile(
                    z, 1.0 / sn, self.subsurface_depth
                )
                * np.cos(n * ω * t - φ - δ)
            )

        return temp

    def surface_temperature(self, t: NDArray) -> NDArray:
        """Return the surface temperature for each facet at the given times.

        This evaluates temperature_profile(t, z=0).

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
        return self.temperature_profile(t, z)[:, :, 0]

    def thermal_radiance(self, t: NDArray, wavelength: NDArray) -> NDArray:
        """Return each facet's thermal spectral radiance.

        This multiplies the Planck radiance at surface_temperature(t)
        by the material's effective emissivity.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry.
                Scalar input is evaluated as one sampling time.
            wavelength (NDArray):
                Wavelengths in meters, as a one-dimensional array.
                Scalar input is evaluated as one wavelength.

        Returns:
            NDArray:
                Per-facet spectral radiances with shape
                (N, t.size, L) for L wavelengths, preserving the facet,
                time, and wavelength axes. Units are W/(sr·m²·μm) when
                vertex coordinates are in meters. Facet contributions
                are returned individually.
        """

        t = np.atleast_1d(t)
        temperature = self.surface_temperature(t)[..., np.newaxis]
        wavelength = np.atleast_1d(wavelength)[np.newaxis, ...]
        emissivity = self.body.material.effective_emissivity

        return emissivity * Blackbody(temperature)(wavelength)

    def thermal_intensity(self, t: NDArray, wavelength: NDArray) -> NDArray:
        """Return each facet's thermal spectral radiant intensity.

        This multiplies the nonnegative projected area by the Planck
        radiance at surface_temperature(t) and the material's effective
        emissivity. The projected beaming factor is divided by the
        positive observer incidence cosine to replace the angular pattern
        already included in the projected area. Crater angular patterns
        use the facet surface temperature as their temperature scale.
        Facets facing away from the observer contribute zero.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry.
                Scalar input is evaluated as one sampling time.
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

        t = np.atleast_1d(t)
        wavelength = np.atleast_1d(wavelength)

        solar_mu = self.solar_mu(t)
        observer_mu = self.observer_mu(t)
        relative_azimuth = self.relative_azimuth(t)

        areas = self.projected_area(t)[..., np.newaxis]
        temperature = self.surface_temperature(t)
        emissivity = self.body.material.effective_emissivity
        beaming = self.body.material.projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            wavelength,
            temperature,
        )

        intensity = (
            emissivity * areas * beaming
            * Blackbody(temperature[..., np.newaxis])(wavelength)
        )

        # Both projected area and projected beaming contain observer_mu.
        observer_mu = observer_mu[..., np.newaxis]
        return np.divide(
            intensity,
            observer_mu,
            out=np.zeros_like(intensity),
            where=observer_mu > 0,
        )
