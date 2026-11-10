#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Transformations between ecliptic, scene, and initial model coordinates."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


__all__ = ['ecliptic_to_scene_angles', 'sun_direction', 'observer_direction']


def ecliptic_to_scene_angles(
    observer_location: NDArray,
    object_location: NDArray,
    spin_ecliptic: tuple[float, float],
) -> tuple[float, tuple[float, float]]:
    """Return the observer phase angle and spin pole in the scene frame.

    Scene +x points from the body toward the Sun. The observer lies in
    the scene xy plane, and +z is its normal oriented toward ecliptic
    north. For a plane containing ecliptic north, orient +z toward
    ecliptic +x, or +y if the normal is perpendicular to +x as well.
    Phase angle is measured from scene +x toward +y in this right-handed
    frame: observers on the -y side have negative phase angles.

    For collinear Sun and observer directions, +z is the projection of
    ecliptic north perpendicular to +x. If +x is parallel to ecliptic
    north, ecliptic +x supplies that reference instead. Collinear
    directions return 0 or pi.

    Arguments:
        observer_location (NDArray):
            Finite heliocentric ecliptic Cartesian observer position
            in au, with shape (3,). Must differ from object_location.
        object_location (NDArray):
            Finite heliocentric ecliptic Cartesian body position in au,
            with shape (3,). The Sun is at the origin; object_location
            must be nonzero.
        spin_ecliptic (tuple[float, float]):
            Finite ecliptic spin-axis longitude and latitude (lambda,
            beta) in radians. Latitude must lie in [-pi / 2, pi / 2].

    Returns:
        tuple[float, tuple[float, float]]:
            Observer phase angle in [-pi, pi] and scene-frame spin-axis
            (longitude, latitude), all in radians. These can be passed
            to Scene.phase_angle and Scene.pole. Pole longitude lies in
            [-pi, pi] and latitude in [-pi / 2, pi / 2].
    """

    observer_location = np.asarray(observer_location, dtype=np.float64)
    object_location = np.asarray(object_location, dtype=np.float64)
    for name, position in (
        ('observer_location', observer_location),
        ('object_location', object_location),
    ):
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError(f'{name} must contain three finite coordinates')
    spin_ecliptic = np.asarray(spin_ecliptic, dtype=np.float64)
    if (
        spin_ecliptic.shape != (2,)
        or not np.all(np.isfinite(spin_ecliptic))
    ):
        raise ValueError(
            'spin_ecliptic must contain a finite longitude and latitude'
        )
    if not -np.pi / 2 <= spin_ecliptic[1] <= np.pi / 2:
        raise ValueError(
            'spin_ecliptic latitude must lie in [-pi/2, pi/2] radians'
        )

    sun = -object_location
    observer = observer_location - object_location
    sun_distance = np.linalg.norm(sun)
    observer_distance = np.linalg.norm(observer)
    if sun_distance == 0.0 or not np.isfinite(sun_distance):
        raise ValueError(
            'object_location must define a nonzero finite Sun distance'
        )
    if observer_distance == 0.0 or not np.isfinite(observer_distance):
        raise ValueError(
            'observer_location must define a nonzero finite observer distance'
        )
    sun /= sun_distance
    observer /= observer_distance

    normal = np.cross(sun, observer)
    sine = np.linalg.norm(normal)
    phase_angle = float(np.arctan2(sine, np.dot(sun, observer)))
    if sine <= 16 * np.finfo(np.float64).eps:
        # At conjunction/opposition the observing plane is undefined.
        reference = np.array([0.0, 0.0, 1.0])
        normal = reference - np.dot(reference, sun) * sun
        if np.linalg.norm(normal) <= 16 * np.finfo(np.float64).eps:
            reference = np.array([1.0, 0.0, 0.0])
            normal = reference - np.dot(reference, sun) * sun
    else:
        orientation = normal[2]
        if orientation == 0.0:
            orientation = normal[0] if normal[0] != 0.0 else normal[1]
        if orientation < 0.0:
            normal = -normal
            phase_angle = -phase_angle
    z_axis = normal / np.linalg.norm(normal)
    y_axis = np.cross(z_axis, sun)

    longitude, latitude = spin_ecliptic
    pole_vector = np.array([
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ])
    px, py, pz = np.array([sun, y_axis, z_axis]) @ pole_vector
    scene_pole = (
        float(np.arctan2(py, px)),
        float(np.arctan2(pz, np.hypot(px, py))),
    )
    return phase_angle, scene_pole


def sun_direction(phase: NDArray, pole: tuple[float, float]) -> NDArray:
    """Return unit directions toward the Sun in the initial model frame.

    External +x is transformed by Rz(-phase) @ Q.T, where
    Q = Rz(longitude) @ Ry(pi / 2 - latitude), as in Scene.

    Arguments:
        phase (NDArray):
            Finite spin phases in radians with shape (N,), measured
            from the initial model orientation. Positive rotation
            takes model +x toward +y.
        pole (tuple[float, float]):
            Finite spin-axis longitude and latitude in the external
            frame, in radians. Latitude must lie in [-pi / 2, pi / 2],
            as in Scene.pole.

    Returns:
        NDArray:
            Unit directions toward the Sun with shape (N, 3), where
            N = phase.size, in phase order and expressed in the
            coordinate frame of the unrotated model geometry.
    """

    return observer_direction(phase, pole, 0.0)


def observer_direction(
    phase: NDArray, pole: tuple[float, float], phase_angle: float
) -> NDArray:
    """Return unit observer directions in the initial model frame.

    The observer lies in the external xy plane at
    [cos(phase_angle), sin(phase_angle), 0], with +y at pi / 2.
    This external direction is transformed by Rz(-phase) @ Q.T, where
    Q = Rz(longitude) @ Ry(pi / 2 - latitude), as in Scene.

    Arguments:
        phase (NDArray):
            Finite spin phases in radians with shape (N,), measured
            from the initial model orientation. Positive rotation
            takes model +x toward +y.
        pole (tuple[float, float]):
            Finite spin-axis longitude and latitude in the external
            frame, in radians. Latitude must lie in [-pi / 2, pi / 2],
            as in Scene.pole.
        phase_angle (float):
            Finite observer angle in radians from external +x toward
            +y. Must lie in [-pi, pi], as in Scene.phase_angle.

    Returns:
        NDArray:
            Unit observer directions with shape (N, 3), where
            N = phase.size, in phase order and expressed in the
            coordinate frame of the unrotated model geometry.
    """

    phase = np.asarray(phase, dtype=np.float64)
    if phase.ndim != 1 or not np.all(np.isfinite(phase)):
        raise ValueError(
            'phase must be a finite one-dimensional array in radians'
        )
    pole = np.asarray(pole, dtype=np.float64)
    if pole.shape != (2,) or not np.all(np.isfinite(pole)):
        raise ValueError('pole must contain a finite longitude and latitude')
    if not -np.pi / 2 <= pole[1] <= np.pi / 2:
        raise ValueError('pole latitude must lie in [-pi/2, pi/2] radians')
    phase_angle = float(phase_angle)
    if not np.isfinite(phase_angle) or not -np.pi <= phase_angle <= np.pi:
        raise ValueError('phase_angle must lie in [-pi, pi] radians')

    longitude, latitude = pole
    relative_angle = phase_angle - longitude
    dx = np.cos(relative_angle) * np.sin(latitude)
    dy = np.sin(relative_angle)
    dz = np.cos(relative_angle) * np.cos(latitude)
    c, s = np.cos(phase), np.sin(phase)
    return np.column_stack((
        c * dx + s * dy,
        -s * dx + c * dy,
        np.full_like(phase, dz),
    ))
