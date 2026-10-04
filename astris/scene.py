#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Solar heating and subsurface thermal-profile helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .body import Body
from .emission import Blackbody

__all__ = [
    'Scene',
]


SOLAR_CONSTANT = 1361.1664  # Solar constant in W/m²
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant in W/m²K⁴


def _cosmu_fourier_coefficients(
    m: int,
    A_x: NDArray,
    dn_x: NDArray,
) -> NDArray:
    """Return cosine coefficients of ``max(A_x * cos(x) + dn_x, 0)``.

    The coefficients use the convention
    ``f(x) = a_0 / 2 + sum(a_k * cos(k * x), k >= 1)``.
    All sine coefficients vanish because f is even.

    Arguments:
        m (int):
            Maximum harmonic order. Must be nonnegative; zero returns
            only the zeroth coefficient.
        A_x (NDArray):
            Dimensionless cosine amplitudes with shape (N,).
            All values must be finite and nonnegative.
        dn_x (NDArray):
            Dimensionless cosine offsets with shape (N,).
            All values must be finite; the shape must match A_x.

    Returns:
        NDArray:
            Coefficients with shape (N, m + 1), preserving input order.
            Columns contain a_0 through a_m, including odd harmonics.
            The constant term in the expansion is a_0 / 2.
    """
    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise TypeError('m must be an integer')
    if m < 0:
        raise ValueError('m must be nonnegative')
    m = int(m)

    amplitude = np.asarray(A_x, dtype=np.float64)
    offset = np.asarray(dn_x, dtype=np.float64)
    if amplitude.ndim != 1 or offset.shape != amplitude.shape:
        raise ValueError('A_x and dn_x must have the same shape (N,)')
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude < 0):
        raise ValueError('A_x must contain finite, nonnegative amplitudes')
    if not np.all(np.isfinite(offset)):
        raise ValueError('dn_x must contain only finite values')

    coefficients = np.zeros((amplitude.size, m + 1), dtype=np.float64)
    always_positive = offset >= amplitude
    coefficients[always_positive, 0] = 2.0 * offset[always_positive]
    if m >= 1:
        coefficients[always_positive, 1] = amplitude[always_positive]

    partial = np.abs(offset) < amplitude
    if not np.any(partial):
        return coefficients

    amplitude = amplitude[partial, np.newaxis]
    offset = offset[partial, np.newaxis]
    h = np.arccos(-offset / amplitude)
    order = np.arange(m + 1, dtype=np.float64)[np.newaxis, :]
    angle = h / np.pi
    # sinc integrates the cosine products without singular orders 0 and 1.
    coefficients[partial] = (
        2.0
        * angle
        * (
            offset * np.sinc(order * angle)
            + amplitude
            / 2.0
            * (np.sinc((order - 1.0) * angle) + np.sinc((order + 1.0) * angle))
        )
    )
    return coefficients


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
    """Place a spinning model in the solar-system frame and compute heating.

    The external Sun direction is +x and the solar-system north pole is
    +z. The observer lies in the external xy plane. All angles are radians.

    Model +z is aligned with pole using the fixed active rotation
    Q = Rz(longitude) @ Ry(pi / 2 - latitude). At time t, the model spins
    first, so the full transform is Q @ Rz(body.angular_frequency * t).
    At the north pole, longitude still sets the initial orientation of
    model +x and +y.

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
        pole (tuple[float, float]):
            Finite spin-axis longitude and latitude in the external frame.
            Latitude must lie in [-pi / 2, pi / 2]. Keyword-only;
            defaults to (0.0, np.pi / 2.0).
        expansion_order (int):
            Nonnegative maximum Fourier harmonic order. Keyword-only;
            defaults to 16.
    """

    body: Body
    distance: float
    phase_angle: float = np.pi / 2.0
    subsurface_depth: float = 1.0
    pole: tuple[float, float] = field(default=(0.0, np.pi / 2.0), kw_only=True)
    expansion_order: int = field(default=16, kw_only=True)

    def __post_init__(self) -> None:
        """Validate the body, external pole, and Fourier expansion order."""
        if not isinstance(self.body, Body):
            raise TypeError('body must be a Body instance')
        pole = np.asarray(self.pole, dtype=np.float64)
        if pole.shape != (2,) or not np.all(np.isfinite(pole)):
            raise ValueError(
                'pole must contain a finite longitude and latitude'
            )
        if not -np.pi / 2 <= pole[1] <= np.pi / 2:
            raise ValueError('pole latitude must lie in [-pi/2, pi/2] radians')
        self.pole = (float(pole[0]), float(pole[1]))
        if not isinstance(
            self.expansion_order, (int, np.integer)
        ) or isinstance(self.expansion_order, (bool, np.bool_)):
            raise TypeError('expansion_order must be an integer')
        if self.expansion_order < 0:
            raise ValueError('expansion_order must be nonnegative')
        self.expansion_order = int(self.expansion_order)

    @property
    def _rotation_matrix(self) -> NDArray:
        """Return the model-to-external transform Rz(lon) @ Ry(pi/2 - lat).

        Returns:
            NDArray:
                Proper orthogonal matrix with shape (3, 3), acting on
                column vectors as Q @ v.
        """
        longitude, latitude = self.pole
        cos_lon, sin_lon = np.cos(longitude), np.sin(longitude)
        cos_lat, sin_lat = np.cos(latitude), np.sin(latitude)
        return np.array([
            [cos_lon * sin_lat, -sin_lon, cos_lon * cos_lat],
            [sin_lon * sin_lat, cos_lon, sin_lon * cos_lat],
            [-cos_lat, 0.0, sin_lat],
        ])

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
        phase_angle = float(self.phase_angle)
        if not np.isfinite(phase_angle) or not -np.pi <= phase_angle <= np.pi:
            raise ValueError('phase_angle must lie in [-pi, pi] radians')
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

    def _solar_cosmu(self) -> tuple[NDArray, NDArray, NDArray]:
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
        """Return solar Fourier coefficients and fundamental phases.

        Harmonic k uses k * phase; the constant term is coeff[:, 0] / 2.

        Returns:
            tuple[NDArray, NDArray]:
                Coefficients with shape (N, expansion_order + 1) and
                phases with shape (N,), in facet order. Coefficients are
                dimensionless and phases are radians.
        """
        amplitude, phase, offset = self._solar_cosmu()
        return (
            _cosmu_fourier_coefficients(
                self.expansion_order, amplitude, offset
            ),
            phase,
        )

    @property
    def q0(self) -> NDArray:
        """Return the zeroth solar cosine coefficient for each facet.

        Returns:
            NDArray:
                Coefficients a_0 with shape (N,), in facet order.
                The mean solar-incidence contribution is q0 / 2.
        """
        coeff, _ = self._fourier_parameters()
        return coeff[:, 0]

    def solar_cosmu(self, t: NDArray) -> NDArray:
        """Evaluate the truncated series of positive solar-incidence cosines.

        Truncation can produce small negative values near the boundaries
        of the illuminated interval.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds as a one-dimensional
                array, measured from the initial model geometry.

        Returns:
            NDArray:
                Fourier-series values with shape (N, t.size), preserving
                facet and time order, including singleton and empty time
                axes.
        """
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError('t must be a one-dimensional array')
        if not np.all(np.isfinite(t)):
            raise ValueError('t must contain only finite times in seconds')
        coeff, phase = self._fourier_parameters()
        cosmu = np.broadcast_to(
            coeff[:, 0, np.newaxis] / 2.0, (coeff.shape[0], t.size)
        ).copy()
        angle = (
            self.body.angular_frequency * t[np.newaxis, :]
            - phase[:, np.newaxis]
        )
        for n in range(1, coeff.shape[1]):
            cosmu += coeff[:, n, np.newaxis] * np.cos(n * angle)
        return cosmu

    def observer_cosmu(self, t: NDArray) -> NDArray:
        """Return signed observer incidence cosines at sampling times.

        Each column equals normals(t_i) @ observer_direction. Negative
        values indicate facets pointing away from the observer.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds as a one-dimensional
                array, measured from the initial model geometry.
                Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                Signed cosines with shape (N, t.size), preserving facet
                and time order, including singleton and empty time axes.
        """
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError('t must be a one-dimensional array')
        if not np.all(np.isfinite(t)):
            raise ValueError('t must contain only finite times in seconds')
        cos_coeff, sin_coeff, offset = self._incidence_coefficients(
            self.observer_direction
        )
        angle = self.body.angular_frequency * t[np.newaxis, :]
        return (
            cos_coeff[:, np.newaxis] * np.cos(angle)
            + sin_coeff[:, np.newaxis] * np.sin(angle)
            + offset[:, np.newaxis]
        )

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
        ``(thermal_input * q0 / (2 * SIGMA_SB))**0.25``.
        The mean solar-incidence contribution is q0 / 2.

        Returns:
            NDArray:
                Baseline temperatures in kelvin with shape (N,), in
                initial facet order.
        """

        return (self.thermal_input * self.q0 / 2.0 / SIGMA_SB) ** 0.25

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
            self.observer_cosmu(t) * self.body.areas[..., np.newaxis],
            0.0,
        )

    def lambert_reflection(self, t: NDArray) -> NDArray:
        """Return the albedo-weighted geometric reflection factor.

        The definition is
        ``solar_cosmu(t) * projected_area(t) * body.material.albedo``.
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
            self.solar_cosmu(t)
            * self.projected_area(t)
            * self.body.material.albedo
        )

    def thermal_profile(self, t: NDArray, z: NDArray) -> NDArray:
        """Evaluate the temperature series at sampling times and depths.

        The baseline is equilibrium_temperature. Harmonic n has response
        amplitude and delay at n * body.angular_frequency, with cosine
        argument ``n * (angular_frequency * t - phase) - delay``.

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
        t = np.atleast_1d(t)[np.newaxis, :, np.newaxis]
        z = np.atleast_1d(z)[np.newaxis, np.newaxis, :]

        t0 = self.equilibrium_temperature[:, np.newaxis, np.newaxis]
        ω = self.body.angular_frequency
        Γ = self.body.material.thermal_inertia
        ε = self.body.material.emissivity

        coeff, phase = self._fourier_parameters()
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
