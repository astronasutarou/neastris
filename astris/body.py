"""An asteroid surface and its orientation in the solar-system frame."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .face import Face
from .material import Material


def _cosmu_fourier_coefficients(
    m: int,
    A_x: NDArray[np.float64],
    dn_x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return cosine coefficients of ``max(A_x * cos(x) + dn_x, 0)``.

    ``m`` is the maximum harmonic order, a nonnegative integer. The two
    inputs have shape ``(N,)``; amplitudes must be nonnegative and all
    values finite. The result has shape ``(N, m + 1)`` with columns
    ``[a_0, a_1, ..., a_m]`` in the convention
    ``f(x) = a_0 / 2 + sum(a_k * cos(k * x), k >= 1)``.
    All sine coefficients vanish because f is even.

    Coefficients are evaluated analytically. For a partially illuminated
    face, the positive interval is ``[-h, h]`` with
    ``h = arccos(-dn_x / A_x)``. Integrating the cosine products uses
    ``sinc`` to handle orders zero and one without singular denominators.
    Constant, always-positive, and always-zero signals are handled
    separately, including zero amplitude and the boundaries dn_x = ±A_x.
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

    amplitude = amplitude[partial, None]
    offset = offset[partial, None]
    h = np.arccos(-offset / amplitude)
    order = np.arange(m + 1, dtype=np.float64)[None, :]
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
    """A list of triangular faces sharing one surface material.

    ``pole`` is ``(longitude, latitude)`` in radians in the initial
    Cartesian frame. Longitude is measured from +x toward +y; latitude
    is measured from the xy plane toward +z, the solar-system north pole.
    Vertex coordinates are already in this frame; constructing a body
    does not rotate them. Initial face normals are copied into ``_normals``
    at construction, in face order, with shape ``(len(faces), 3)``.

    ``rotation_period`` is the finite, positive spin period in seconds.
    ``rotation_frequency`` and ``angular_frequency`` give the corresponding
    frequency in Hz and angular frequency in radians per second.

    The Sun lies along +x and its light is parallel. An observer lies in
    the xy plane, with phase angle measured from +x toward +y.
    """

    faces: list[Face]
    material: Material
    pole: tuple[float, float]
    rotation_period: float
    _normals: NDArray[np.float64] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        faces = list(self.faces)
        if any(not isinstance(face, Face) for face in faces):
            raise TypeError('faces must contain only Face instances')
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

    @property
    def rotation_frequency(self) -> float:
        """The spin frequency in Hz, equal to 1 / rotation_period."""
        return 1.0 / self.rotation_period

    @property
    def angular_frequency(self) -> float:
        """The spin angular frequency in rad/s, equal to 2π / period."""
        return 2.0 * np.pi / self.rotation_period

    @property
    def pole_vector(self) -> NDArray[np.float64]:
        """The unit vector along the spin axis in the initial frame."""
        longitude, latitude = self.pole
        return np.array([
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ])

    @property
    def sun_direction(self) -> NDArray[np.float64]:
        """The direction toward the Sun, common to every face.

        Incoming photons travel in the opposite direction, along -x.
        """
        return np.array([1.0, 0.0, 0.0])

    def _solar_mu(self) -> NDArray[np.float64]:
        """Return ``[A_x, delta_x, d * n_x]`` for each face.

        The result has shape ``(N, 3)`` for N faces at construction, and
        preserves their initial order.
        With the pole unit vector n and the initial face normal v,
        d = n · v and the signed solar incidence cosine is
        ``A_x * cos(angular_frequency * t - delta_x) + d * n_x``.
        Phases are in radians; a zero amplitude has phase zero.

        The coefficients depend only on the initial geometry and pole.
        In the cosine expression, t is time in seconds.
        """
        normals = self._normals
        n = self.pole_vector
        n_x, n_y, n_z = n
        offset = (normals @ n) * n_x
        cos_coeff = normals[:, 0] - offset
        sin_coeff = n_y * normals[:, 2] - n_z * normals[:, 1]
        amplitude = np.hypot(cos_coeff, sin_coeff)
        phase = np.arctan2(sin_coeff, cos_coeff)
        phase = np.where(amplitude == 0.0, 0.0, phase)
        return np.column_stack((amplitude, phase, offset))

    @staticmethod
    def observer_direction(phase_angle: float) -> NDArray[np.float64]:
        """Return the observer direction for a phase angle in radians.

        Phase angles range from 0 to pi. At pi/2 the observer is on +y.
        """
        phase_angle = float(phase_angle)
        if not np.isfinite(phase_angle) or not 0 <= phase_angle <= np.pi:
            raise ValueError('phase_angle must lie in [0, pi] radians')
        return np.array([np.cos(phase_angle), np.sin(phase_angle), 0.0])
