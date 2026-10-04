"""Geometry of a triangular surface facet."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, eq=False)
class Facet:
    """A triangular facet defined by three initial Cartesian vertices.

    ``vertices`` is an array-like object of shape ``(3, 3)``. The normal
    follows the right-hand rule for the given vertex order: viewed from
    the normal's tip, the vertices run counterclockwise. A closed mesh
    must therefore supply consistently outward-facing vertex orders.

    Vertices are copied and stored read-only so changing the input does
    not invalidate the derived geometry. Coordinates are expressed in
    the same initial frame as the body's pole. Area and unit normal are
    stored directly as ``area`` and ``normal``. Area has the square of
    the units used for the vertex coordinates.

    Arguments:
        vertices (ArrayLike):
            Three initial Cartesian vertex coordinates with shape (3, 3).
            Values must be finite and define a nondegenerate triangle.
    """

    vertices: ArrayLike
    area: float = field(init=False)
    normal: NDArray = field(init=False)

    def __post_init__(self) -> None:
        """Validate vertices and store the triangle's area and unit normal."""

        vertices = np.array(self.vertices, dtype=np.float64, copy=True)
        if vertices.shape != (3, 3):
            raise ValueError('vertices must have shape (3, 3)')
        if not np.all(np.isfinite(vertices)):
            raise ValueError('vertices must contain only finite coordinates')

        with np.errstate(over='ignore', invalid='ignore'):
            cross = np.cross(
                vertices[1] - vertices[0], vertices[2] - vertices[0]
            )
            # hypot avoids overflow/underflow when squaring components.
            magnitude = float(np.hypot.reduce(cross))
        if not np.isfinite(magnitude):
            raise ValueError('triangle geometry exceeds floating-point range')
        if magnitude == 0.0:
            raise ValueError('vertices must define a nondegenerate triangle')

        normal = cross / magnitude
        vertices.setflags(write=False)
        normal.setflags(write=False)
        object.__setattr__(self, 'vertices', vertices)
        object.__setattr__(self, 'area', magnitude / 2)
        object.__setattr__(self, 'normal', normal)
