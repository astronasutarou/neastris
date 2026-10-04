#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Immutable asteroid geometry and spin in the model coordinate frame."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .facet import Facet
from .material import Material

__all__ = [
    'Body',
    'create_single_facet_body',
    'create_double_facet_body',
]


@dataclass(frozen=True, eq=False)
class Body:
    """Immutable triangular geometry and spin about the model's +z axis.

    Facet coordinates are in the model frame, whose +z axis is the spin
    axis. Positive rotation takes model +x toward +y. Scene places this
    model in the external solar-system frame using its pole.

    Geometry, spin period, and the material reference are immutable.
    The referenced Material's properties remain mutable.

    Arguments:
        faces (Sequence[Facet]):
            At least one triangular facet in initial model coordinates.
        material (Material):
            Mutable surface material shared by all facets.
        rotation_period (float):
            Finite, positive spin period in seconds.
    """

    faces: Sequence[Facet]
    material: Material
    rotation_period: float
    _normals: NDArray = field(init=False, repr=False, compare=False)
    _areas: NDArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialize immutable model geometry and spin."""
        faces = tuple(self.faces)
        if not faces:
            raise ValueError('faces must contain at least one Facet')
        if any(not isinstance(facet, Facet) for facet in faces):
            raise TypeError('faces must contain only Facet instances')
        if not isinstance(self.material, Material):
            raise TypeError('material must be a Material instance')

        rotation_period = float(self.rotation_period)
        if not np.isfinite(rotation_period) or rotation_period <= 0:
            raise ValueError('rotation_period must be finite and positive')

        normals = np.asarray(
            [facet.normal for facet in faces], dtype=np.float64
        )
        areas = np.asarray([facet.area for facet in faces], dtype=np.float64)
        normals.setflags(write=False)
        areas.setflags(write=False)
        object.__setattr__(self, 'faces', faces)
        object.__setattr__(self, 'rotation_period', rotation_period)
        object.__setattr__(self, '_normals', normals)
        object.__setattr__(self, '_areas', areas)

    @property
    def areas(self) -> NDArray:
        """Return the read-only areas of the initial facets.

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
        """The spin angular frequency in rad/s, equal to 2 pi / period."""
        return 2.0 * np.pi / self.rotation_period

    def normals(self, t: float) -> NDArray:
        """Return normals rotated about +z in the model coordinate frame.

        Positive rotation takes model +x toward +y. The Scene pole is
        applied by Scene.normals, which returns external-frame normals.

        Arguments:
            t (float):
                Finite scalar time in seconds, measured from the initial
                model geometry. Negative times rotate in the opposite
                direction.

        Returns:
            NDArray:
                Model-frame unit normals with shape (N, 3), in facet
                order.
        """
        time = np.asarray(t, dtype=np.float64)
        if time.ndim != 0 or not np.isfinite(time):
            raise ValueError('t must be a finite scalar time in seconds')

        angle = self.angular_frequency * float(time)
        c, s = np.cos(angle), np.sin(angle)
        vx, vy, vz = self._normals.T
        return np.column_stack((vx * c - vy * s, vx * s + vy * c, vz))


def create_single_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    transformation_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> Body:
    """Transform a unit-area equilateral facet centered at the origin.

    The reference facet lies in the yz plane, with centroid at the
    origin and normal [1, 0, 0]. Its circumradius is r = 2 / 3**(3/4),
    with vertices (0, r, 0), (0, -r/2, sqrt(3)*r/2), and
    (0, -r/2, -sqrt(3)*r/2). Other material properties use Material defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        transformation_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Defaults to
            the identity matrix; must leave the facet nondegenerate.

    Returns:
        Body:
            A body with one transformed facet centered at the origin.
            With the identity matrix, it is equilateral with area 1 and
            model-frame unit normal [1, 0, 0].
    """
    matrix = np.asarray(transformation_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transformation_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transformation_matrix must contain finite values')
    radius = 2.0 / 3.0**0.75
    half_side = np.sqrt(3.0) * radius / 2.0
    vertices = np.array([
        (0.0, radius, 0.0),
        (0.0, -radius / 2.0, half_side),
        (0.0, -radius / 2.0, -half_side),
    ])
    facet = Facet(vertices @ matrix.T)
    return Body(
        faces=[facet],
        material=Material(thermal_inertia=thermal_inertia),
        rotation_period=rotational_period,
    )


def create_double_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    transformation_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> Body:
    """Transform a reference facet and its reflection in the yz plane.

    The reference geometry is the triangle from create_single_facet_body
    and its reflection in the yz plane. Both facets share one Material;
    unspecified material properties use Material defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        transformation_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Defaults to
            the identity matrix; must leave the facets nondegenerate.

    Returns:
        Body:
            A body with two coincident transformed facets centered at
            the origin. With the identity matrix, each is equilateral
            with area 1 and their model-frame unit normals are [1, 0, 0]
            and [-1, 0, 0], in that order.
    """
    body = create_single_facet_body(
        thermal_inertia, rotational_period, transformation_matrix
    )
    # Reflection in the reference yz plane changes only the winding.
    mirrored_facet = Facet(body.faces[0].vertices[::-1])
    return Body(
        faces=[body.faces[0], mirrored_facet],
        material=body.material,
        rotation_period=body.rotation_period,
    )
