#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Immutable asteroid geometry and spin in the model coordinate frame."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Self

from matplotlib.cbook import normalize_kwargs
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..facet import Facet
from ..material import BaseMaterial, LambertMaterial
from .export import _write_mesh
from .loader import _read_damit

__all__ = ['Body']


def _validate_rotation_period(rotation_period: float) -> float:
    """Return the finite, positive scalar spin period in seconds."""

    period = np.asarray(rotation_period, dtype=np.float64)
    if period.ndim != 0 or not np.isfinite(period) or period <= 0.0:
        raise ValueError('rotation_period must be a finite positive scalar')
    return float(period)


@dataclass(frozen=True, eq=False)
class Body:
    """Immutable triangular geometry and spin about the model's +z axis.

    Facet coordinates are in the model frame, whose +z axis is the spin
    axis. Positive rotation takes model +x toward +y. Scene places this
    model in the external solar-system frame using its pole.

    Geometry, spin period, and material properties are immutable.

    Arguments:
        facets (Sequence[Facet]):
            At least one triangular facet in initial model coordinates.
            A NumPy coordinate array with shape (N, 3, 3) is also accepted.
        material (BaseMaterial):
            Immutable surface material shared by all facets.
            A floating-point scalar specifies thermal inertia, with
            other properties at LambertMaterial defaults.
        rotation_period (float):
            Finite, positive spin period in seconds.
    """

    facets: Sequence[Facet]
    material: BaseMaterial
    rotation_period: float
    _vertices: NDArray = field(init=False, repr=False, compare=False)
    _normals: NDArray = field(init=False, repr=False, compare=False)
    _areas: NDArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialize immutable model geometry and spin."""

        if (
            isinstance(self.facets, np.ndarray)
            and self.facets.ndim == 3
            and self.facets.shape[1:] == (3, 3)
        ):
            facets = tuple(Facet(vertices) for vertices in self.facets)
        else:
            facets = tuple(self.facets)
        if not facets:
            raise ValueError('facets must contain at least one Facet')
        if any(not isinstance(facet, Facet) for facet in facets):
            raise TypeError(
                'facets must contain Facet instances or be a NumPy array '
                'with shape (N, 3, 3)'
            )

        material = self.material
        if isinstance(material, (float, np.floating)):
            material = LambertMaterial(thermal_inertia=float(material))
        if not isinstance(material, BaseMaterial):
            raise TypeError(
                'material must be a BaseMaterial instance or a floating-point '
                'scalar'
            )

        rotation_period = _validate_rotation_period(self.rotation_period)

        vertices = np.asarray(
            [facet.vertices for facet in facets], dtype=np.float64
        )
        normals = np.asarray(
            [facet.normal for facet in facets], dtype=np.float64
        )
        areas = np.asarray([facet.area for facet in facets], dtype=np.float64)
        vertices.setflags(write=False)
        normals.setflags(write=False)
        areas.setflags(write=False)
        object.__setattr__(self, 'facets', facets)
        object.__setattr__(self, 'material', material)
        object.__setattr__(self, 'rotation_period', rotation_period)
        object.__setattr__(self, '_vertices', vertices)
        object.__setattr__(self, '_normals', normals)
        object.__setattr__(self, '_areas', areas)

    def _with_updated_params(
        self,
        *,
        material: BaseMaterial | None = None,
        rotation_period: float | None = None,
    ) -> Self:
        """Return a body with updated material or spin and shared geometry.

        Arguments:
            material (BaseMaterial or None):
                Immutable replacement material. None retains the
                current material.
            rotation_period (float or None):
                Finite, positive spin period in seconds. None retains
                the current period.

        Returns:
            Body:
                A body of the same type sharing the original facets
                and geometry arrays. Returns this instance if neither
                the material identity nor spin period changes.
        """

        material = self.material if material is None else material
        if not isinstance(material, BaseMaterial):
            raise TypeError('material must be a BaseMaterial instance')
        rotation_period = (
            self.rotation_period
            if rotation_period is None
            else _validate_rotation_period(rotation_period)
        )
        if (
            material is self.material
            and rotation_period == self.rotation_period
        ):
            return self
        updated = copy(self)
        object.__setattr__(updated, 'material', material)
        object.__setattr__(updated, 'rotation_period', rotation_period)
        return updated

    def _with_material(self, material: BaseMaterial) -> Self:
        """Return a body sharing its geometry with this body.

        Arguments:
            material (BaseMaterial):
                Immutable surface material for the new body.

        Returns:
            Body:
                A body of the same type with the specified material and
                the original facets, geometry arrays, and spin period.
                Returns this instance if the material is unchanged.
        """

        if not isinstance(material, BaseMaterial):
            raise TypeError('material must be a BaseMaterial instance')
        return self._with_updated_params(material=material)

    @classmethod
    def from_DAMIT(
        cls,
        source: str | Path | IO[str] | IO[bytes],
        thermal_inertia: float = 100.0,
        rotation_period: float = 100.0,
        transform_matrix: ArrayLike = (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        *,
        format: str | None = None,
    ) -> Self:
        """Load a triangular body from DAMIT text or Wavefront OBJ.

        Text meshes contain vertex/facet counts followed by xyz vertices
        and triangular indices. OBJ meshes use v and triangular f records.
        Blank lines and full-line comments beginning with # or % are ignored.
        Coordinates retain the file's scale; transform_matrix can scale
        them to meters. Facet order and surface-normal orientation are
        preserved, including under reflections.

        Arguments:
            source (str, Path, or file object):
                Local filename, HTTP(S) URL, pathlib.Path, or readable
                text or binary file. Supplied files are read from their
                current position and remain open.
            thermal_inertia (float):
                Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
            rotation_period (float):
                Finite, positive spin period in seconds. Defaults to 100.0.
            transform_matrix (ArrayLike):
                Finite, nonsingular matrix M with shape (3, 3), mapping
                file coordinates v to M @ v in the initial model frame.
                Defaults to the identity matrix.
            format (str or None):
                'txt' or 'obj', case-insensitive, optionally prefixed by
                a dot. Keyword-only; None infers the format from the first
                nonblank, noncomment line, independently of the filename.
                Specify 'obj' for files starting with OBJ metadata records.

        Returns:
            Body:
                An immutable body with the imported facets, a shared
                LambertMaterial, and the specified spin period.
        """

        matrix = np.asarray(transform_matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError('transform_matrix must have shape (3, 3)')
        if not np.all(np.isfinite(matrix)):
            raise ValueError('transform_matrix must contain finite values')
        orientation, _ = np.linalg.slogdet(matrix)
        if orientation == 0:
            raise ValueError('transform_matrix must be nonsingular')

        vertices, indices = _read_damit(source, format=format)
        triangles = (vertices @ matrix.T)[indices]
        if orientation < 0:
            triangles = triangles[:, ::-1, :]
        return cls(
            facets=[Facet(triangle) for triangle in triangles],
            material=LambertMaterial(thermal_inertia=thermal_inertia),
            rotation_period=rotation_period,
        )

    def export(
        self,
        filename: str | Path,
        format: str = 'obj',
        *,
        overwrite: bool = False,
    ) -> None:
        """Write the initial model geometry as DAMIT text or Wavefront OBJ.

        Coordinates retain their model-frame scale. Facet order and vertex
        winding are preserved. Material and rotation parameters are not
        included in the file.

        Arguments:
            filename (str or Path):
                Destination filename. Its extension does not select the
                format.
            format (str):
                'txt' for counted DAMIT text or 'obj' for Wavefront OBJ.
                Case-insensitive, optionally prefixed by a dot; defaults
                to 'obj'.
            overwrite (bool):
                Allow replacing an existing file. If False, an existing
                file raises FileExistsError and remains unchanged.
                Keyword-only; defaults to False.
        """

        _write_mesh(filename, format, self._vertices, overwrite=overwrite)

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
        """The fundamental frequency in Hz, equal to 1 / rotation_period."""

        return 1.0 / self.rotation_period

    @property
    def angular_frequency(self) -> float:
        """The fundamental angular frequency, 2 pi / period, in rad/s."""

        return 2.0 * np.pi / self.rotation_period

    def _rotation_matrix(self, t: float) -> NDArray:
        """Return the model-frame rotation Rz(angular_frequency * t).

        Arguments:
            t (float):
                Finite scalar time in seconds from the initial geometry.

        Returns:
            NDArray:
                Rotation matrix with shape (3, 3), acting on column
                vectors. Positive rotation takes model +x toward +y.
        """

        time = np.asarray(t, dtype=np.float64)
        if time.ndim != 0 or not np.isfinite(time):
            raise ValueError('t must be a finite scalar time in seconds')

        phase = self.angular_frequency * float(time)
        c, s = np.cos(phase), np.sin(phase)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def normals(self, t: float = 0.0) -> NDArray:
        """Return rotated facet normals in the model reference frame.

        Body rotates about +z, taking +x toward +y. Subclasses can
        provide other rotation laws. Scene.normals applies the Scene pole
        and returns external-frame normals.

        Arguments:
            t (float):
                Finite scalar time in seconds, measured from the initial
                model geometry. Negative times rotate in the opposite
                direction. Defaults to 0.0.

        Returns:
            NDArray:
                Model-frame unit normals with shape (N, 3), in facet
                order.
        """

        return self._normals @ self._rotation_matrix(t).T

    def vertices(self, t: float = 0.0) -> NDArray:
        """Return rotated facet vertices in the model reference frame.

        Arguments:
            t (float):
                Finite scalar time in seconds, measured from the initial
                model geometry. Negative times rotate in the opposite
                direction. Defaults to 0.0.

        Returns:
            NDArray:
                Model-frame vertices with shape (N, 3, 3), in facet
                order.
        """

        return self._vertices @ self._rotation_matrix(t).T

    def patches(self, t: float = 0.0, **options) -> Poly3DCollection:
        """Return colored facet polygons in the model coordinate frame.

        RGB channels encode the model-frame unit normal's x, y, and z
        components, with each component n mapped to 1 / (1 + exp(-n)).

        Arguments:
            t (float):
                Finite scalar time in seconds, measured from the initial
                model geometry. Negative times rotate in the opposite
                direction. Defaults to 0.0.
            **options:
                Additional Poly3DCollection keyword arguments, including
                Matplotlib property aliases. Edge color defaults to
                'black' and linewidth to 0.1 points. Face color defaults
                to the normal-based RGB values and can be overridden.

        Returns:
            Poly3DCollection:
                A Matplotlib 3D polygon collection with one polygon per
                facet, in facet order, using model-frame coordinates.
        """

        vtx = self.vertices(t)
        nrm = self.normals(t)
        fc = 1 / (1 + np.exp(-nrm))

        options = normalize_kwargs(options, Poly3DCollection)
        return Poly3DCollection(
            vtx,
            facecolors=options.pop('facecolor', fc),
            edgecolors=options.pop('edgecolor', 'black'),
            linewidth=options.pop('linewidth', 0.1),
            **options,
        )
