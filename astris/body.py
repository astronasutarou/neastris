#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""An asteroid surface and its orientation in the solar-system frame."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .facet import Facet
from .material import Material

__all__ = [
    'Body',
    'create_single_facet_body',
    'create_double_facet_body',
]


def _cosmu_fourier_coefficients(
    m: int,
    A_x: NDArray,
    dn_x: NDArray,
) -> NDArray:
    """Return cosine coefficients of ``max(A_x * cos(x) + dn_x, 0)``.

    The coefficients use the convention
    ``f(x) = a_0 / 2 + sum(a_k * cos(k * x), k >= 1)``.
    All sine coefficients vanish because f is even.

    Coefficients are evaluated analytically. For a partially illuminated
    facet, the positive interval is ``[-h, h]`` with
    ``h = arccos(-dn_x / A_x)``. Integrating the cosine products uses
    ``sinc`` to handle orders zero and one without singular denominators.
    Constant, always-positive, and always-zero signals are handled
    separately, including zero amplitude and the boundaries dn_x = ±A_x.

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


@dataclass
class Body:
    """One or more triangular facets sharing one surface material.

    ``pole`` is ``(longitude, latitude)`` in radians in the initial
    Cartesian frame. Longitude is measured from +x toward +y; latitude
    is measured from the xy plane toward +z, the solar-system north pole.
    Vertex coordinates are already in this frame; constructing a body
    does not rotate them. Initial facet normals and areas are copied into
    ``_normals`` and ``_areas`` at construction, in facet order, with
    shapes ``(len(faces), 3)`` and ``(len(faces),)`` respectively.

    ``rotation_period`` is the finite, positive spin period in seconds.
    ``rotation_frequency`` and ``angular_frequency`` give the corresponding
    frequency in Hz and angular frequency in radians per second.

    The Sun lies along +x and its light is parallel. An observer lies in
    the xy plane, with phase angle measured from +x toward +y.

    Arguments:
        faces (list[Facet]):
            At least one triangular facet in its initial Cartesian
            coordinates.
        material (Material):
            Surface material shared by all facets.
        pole (tuple[float, float]):
            Spin-axis longitude and latitude in radians. Latitude must
            lie in [-pi / 2, pi / 2]; both values must be finite.
        rotation_period (float):
            Finite, positive spin period in seconds.
        expansion_terms (int):
            Maximum harmonic order used for Fourier evaluations.
            Defaults to 16.
    """

    faces: list[Facet]
    material: Material
    pole: tuple[float, float]
    rotation_period: float
    _normals: NDArray = field(init=False, repr=False, compare=False)
    _areas: NDArray = field(init=False, repr=False, compare=False)
    expansion_terms: int = int(16)

    def __post_init__(self) -> None:
        """Validate body inputs and copy initial facet normals and areas."""

        faces = list(self.faces)
        if not faces:
            raise ValueError('faces must contain at least one Facet')
        if any(not isinstance(face, Facet) for face in faces):
            raise TypeError('faces must contain only Facet instances')
        if not isinstance(self.material, Material):
            raise TypeError('material must be a Material instance')

        pole = np.asarray(self.pole, dtype=np.float64)
        if pole.shape != (2,) or not np.all(np.isfinite(pole)):
            raise ValueError(
                'pole must contain a finite longitude and latitude'
            )
        if not -np.pi / 2 <= pole[1] <= np.pi / 2:
            raise ValueError('pole latitude must lie in [-pi/2, pi/2] radians')

        rotation_period = float(self.rotation_period)
        if not np.isfinite(rotation_period) or rotation_period <= 0:
            raise ValueError('rotation_period must be finite and positive')

        self.faces = faces
        self.pole = (float(pole[0]), float(pole[1]))
        self.rotation_period = rotation_period
        self._normals = np.asarray(
            [face.normal for face in faces], dtype=np.float64
        ).reshape(-1, 3)
        self._areas = np.asarray(
            [face.area for face in faces], dtype=np.float64
        ).reshape(-1)

    @property
    def areas(self) -> NDArray:
        """Return the cached areas of the initial facets.

        Returns:
            NDArray:
                Areas with shape (N,) in initial facet order. Units are
                the square of the units used for the vertex coordinates.
        """
        return self._areas

    @property
    def rotation_frequency(self) -> float:
        """The spin frequency in Hz, equal to 1 / rotation_period."""

        return 1.0 / self.rotation_period

    @property
    def angular_frequency(self) -> float:
        """The spin angular frequency in rad/s, equal to 2π / period."""

        return 2.0 * np.pi / self.rotation_period

    @property
    def pole_vector(self) -> NDArray:
        """Return the spin-axis unit vector in the initial frame.

        Returns:
            NDArray:
                Dimensionless components [n_x, n_y, n_z] with shape (3,).
        """

        longitude, latitude = self.pole
        return np.array([
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ])

    @property
    def sun_direction(self) -> NDArray:
        """The direction toward the Sun, common to every facet.

        Incoming photons travel in the opposite direction, along -x.

        Returns:
            NDArray:
                Unit direction [1, 0, 0] toward the Sun, with shape (3,).
        """

        return np.array([1.0, 0.0, 0.0])

    @property
    def q0(self) -> NDArray:
        """Return the zeroth cosine Fourier coefficient for each facet.

        The constant contribution to the Fourier series is q0 / 2.

        Returns:
            NDArray:
                Zeroth coefficients a_0 with shape (N,) for N facets.
        """

        coeff, _ = self._fourier_parameters()
        return coeff[:, 0]

    def normals(self, t: float) -> NDArray:
        """Return the facet normals after rotating for t seconds.

        Rotation follows the right-hand rule about the pole vector.
        For a pole along +z, a positive rotation takes +x toward +y.

        Arguments:
            t (float):
                Finite scalar time in seconds, measured from the initial
                geometry. Negative times rotate in the opposite direction.

        Returns:
            NDArray:
                Unit normal vectors with shape (N, 3) for N initial facets,
                in their initial order, including when N is one.
        """
        time = np.asarray(t, dtype=np.float64)
        if time.ndim != 0 or not np.isfinite(time):
            raise ValueError('t must be a finite scalar time in seconds')

        angle = self.angular_frequency * float(time)
        n = self.pole_vector
        parallel = (self._normals @ n)[:, np.newaxis] * n
        return (
            (self._normals - parallel) * np.cos(angle)
            + np.cross(n, self._normals) * np.sin(angle)
            + parallel
        )

    def solar_cosmu(self, t: NDArray) -> NDArray:
        """Evaluate the truncated solar cosine Fourier series.

        The series approximates the positive part of each rotated
        normal's x component. Truncation can produce small negative
        values near the boundaries of the illuminated interval.

        Arguments:
            t (NDArray):
                Sampling times in seconds, as a one-dimensional array.

        Returns:
            NDArray:
                Fourier-series values with shape (N, T) for N initial
                facets and T sampling times, preserving facet order and
                both axes, including when N or T is one or T is zero.
        """

        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError('t must be a one-dimensional array')

        coeff, phase = self._fourier_parameters()
        cosμ = np.broadcast_to(
            coeff[:, 0, np.newaxis] / 2.0, (coeff.shape[0], t.size)
        ).copy()
        angle = (
            self.angular_frequency * t[np.newaxis, :] - phase[:, np.newaxis]
        )
        for n in range(1, coeff.shape[1]):
            cosμ += coeff[:, n, np.newaxis] * np.cos(n * angle)
        return cosμ

    def _solar_cosmu(
        self,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return ``(amplitude, phase, offset)`` arrays for solar incidence.

        With the pole unit vector n and the initial facet normal v,
        d = n · v and the signed solar incidence cosine is
        ``A_x * cos(angular_frequency * t - delta_x) + d * n_x``.
        Phases are in radians; a zero amplitude has phase zero.

        The coefficients depend only on the initial geometry and pole.
        In the cosine expression, t is time in seconds.

        Returns:
            tuple[NDArray, NDArray, NDArray]:
                Amplitude, phase, and offset arrays, each with shape (N,)
                for N facets at construction, preserving their initial
                order. Amplitudes are nonnegative, phases are in radians,
                and offsets are dimensionless values d * n_x.
        """

        normals = self._normals
        n = self.pole_vector
        n_x, n_y, n_z = n
        offset = (normals @ n) * n_x
        cos_coeff = normals[:, 0] - offset
        sin_coeff = n_y * normals[:, 2] - n_z * normals[:, 1]
        amplitude = np.hypot(cos_coeff, sin_coeff)
        phase = np.where(
            amplitude == 0.0, 0.0, np.arctan2(sin_coeff, cos_coeff)
        )

        return amplitude, phase, offset

    def _fourier_parameters(
        self,
    ) -> tuple[NDArray, NDArray]:
        """Return Fourier coefficients and phases for each facet.

        In the solar-incidence series, harmonic k uses k * phase.
        The constant contribution to the series is coeff[:, 0] / 2.

        Returns:
            tuple[NDArray, NDArray]:
                (coeff, phase) in initial facet order. With N facets and
                m = expansion_terms, coeff has shape (N, m + 1) and
                contains a_0 through a_m. The fundamental phase array
                has shape (N,) and is expressed in radians.
        """
        amplitude, phase, offset = self._solar_cosmu()
        coeff = _cosmu_fourier_coefficients(
            self.expansion_terms, amplitude, offset
        )
        return coeff, phase

    @staticmethod
    def observer_direction(phase_angle: float) -> NDArray:
        """Return the observer direction for a phase angle in radians.

        The observer lies in the xy plane, with phase measured from +x
        toward +y. At pi / 2 the observer is on +y.

        Arguments:
            phase_angle (float):
                Finite phase angle in radians, in the interval [-pi, pi].

        Returns:
            NDArray:
                Unit direction toward the observer with shape (3,).
        """
        phase_angle = float(phase_angle)
        if not np.isfinite(phase_angle) or not -np.pi <= phase_angle <= np.pi:
            raise ValueError('phase_angle must lie in [-pi, pi] radians')
        return np.array([np.cos(phase_angle), np.sin(phase_angle), 0.0])

    def observer_cosmu(self, t: NDArray, phase_angle: float) -> NDArray:
        """Return the signed observer incidence cosine for each facet.

        At each sampling time t_i, the values equal
        ``normals(t_i) @ observer_direction(phase_angle)``.

        Arguments:
            t (NDArray):
                Finite sampling times in seconds, as a one-dimensional
                array measured from the initial geometry. Negative times
                rotate in the opposite direction.
            phase_angle (float):
                Finite phase angle in radians, in the interval [-pi, pi].
                The observer lies in the xy plane, measured from +x
                toward +y.

        Returns:
            NDArray:
                Dot products of the rotated unit normals and observer
                direction, with shape (N, T) for N initial facets and
                T = t.size sampling times, preserving both orders and
                both axes, including when N or T is one or T is zero.
                Negative values indicate facets pointing away from the
                observer.
        """
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError('t must be a one-dimensional array')
        if not np.all(np.isfinite(t)):
            raise ValueError('t must contain only finite times in seconds')

        observer = self.observer_direction(phase_angle)
        n = self.pole_vector
        offset = (self._normals @ n) * (n @ observer)
        cos_coeff = self._normals @ observer - offset
        sin_coeff = np.cross(n, self._normals) @ observer
        angle = self.angular_frequency * t[np.newaxis, :]
        return (
            cos_coeff[:, np.newaxis] * np.cos(angle)
            + sin_coeff[:, np.newaxis] * np.sin(angle)
            + offset[:, np.newaxis]
        )


def create_single_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    pole: tuple[float, float] = (0.0, np.pi / 2.0),
) -> Body:
    """Create a body with one unit-area facet whose normal points along +x.

    Other material properties use the Material defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        pole (tuple[float, float]):
            Longitude and latitude of the spin axis in radians.
            Defaults to (0.0, np.pi / 2.0).

    Returns:
        Body:
            A body with one facet of area 1 and unit normal [1, 0, 0].
    """
    facet = Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)])
    return Body(
        faces=[facet],
        material=Material(thermal_inertia=thermal_inertia),
        pole=pole,
        rotation_period=rotational_period,
    )


def create_double_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    pole: tuple[float, float] = (0.0, np.pi / 2.0),
) -> Body:
    """Create a single-facet body and add its reflection in the yz plane.

    The initial facet lies in the yz plane, so reflection leaves its
    vertex positions unchanged. Reversing the mirrored vertex order
    makes its normal point along -x. Both facets share one material,
    whose other properties use the Material defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        pole (tuple[float, float]):
            Longitude and latitude of the spin axis in radians.
            Defaults to (0.0, np.pi / 2.0).

    Returns:
        Body:
            A body with two coincident facets of area 1 each, with
            unit normals [1, 0, 0] and [-1, 0, 0], in that order.
    """
    body = create_single_facet_body(thermal_inertia, rotational_period, pole)
    reflected_vertices = body.faces[0].vertices * np.array([-1.0, 1.0, 1.0])
    mirrored_facet = Facet(reflected_vertices[::-1])
    return Body(
        faces=[body.faces[0], mirrored_facet],
        material=body.material,
        pole=body.pole,
        rotation_period=body.rotation_period,
    )
