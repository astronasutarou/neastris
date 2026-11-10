#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Geometry and equal-area subdivision of triangular surface facets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    'Facet',
    'subdivide_facets',
]


@dataclass(frozen=True, eq=False)
class Facet:
    """A triangular facet defined by three initial Cartesian vertices.

    ``vertices`` is an array-like object of shape ``(3, 3)``. The normal
    follows the right-hand rule for the given vertex order: viewed from
    the normal's tip, the vertices run counterclockwise. A closed mesh
    must therefore supply consistently outward-facing vertex orders.

    Coordinates are in the initial model frame, whose +z axis is the
    body's spin axis. Vertices and normals are read-only. The attributes
    ``area`` and ``normal`` give the area and unit normal; area has the
    square of the units used for the vertex coordinates.

    Arguments:
        vertices (ArrayLike):
            Three initial Cartesian vertex coordinates with shape (3, 3).
            Values must be finite and define a nondegenerate triangle.
    """

    vertices: ArrayLike
    area: float = field(init=False)
    normal: NDArray = field(init=False)

    def __post_init__(self) -> None:
        """Initialize the facet's vertices, area, and unit normal."""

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


def _equal_area_subtriangles(n: int) -> NDArray:
    """Partition a barycentric reference triangle into equal-area triangles.

    Each edge is divided into n equal intervals, producing n² triangles.

    Arguments:
        n (int):
            Positive number of divisions per edge.

    Returns:
        NDArray:
            Barycentric vertex coordinates with shape (n², 3, 3).
            Each subtriangle has 1 / n² of the reference triangle's area.
    """

    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise TypeError('n must be an integer')
    if n < 1:
        raise ValueError('n must be positive')
    triangles = []
    for i in range(n):
        for j in range(n - i):
            k = n - i - j
            triangles.append([
                (k, j, i),
                (k - 1, j + 1, i),
                (k - 1, j, i + 1),
            ])
            if k > 1:
                triangles.append([
                    (k - 1, j + 1, i),
                    (k - 2, j + 1, i + 1),
                    (k - 1, j, i + 1),
                ])
    return np.asarray(triangles, dtype=np.float64) / n


def subdivide_facets(facets: Facet | Sequence[Facet], n: int) -> list[Facet]:
    """Divide each facet into n**2 equal-area triangles.

    Each edge is split into n equal intervals. The parent facet order
    and vertex winding are preserved.

    Arguments:
        facets (Facet | Sequence[Facet]):
            A single facet or a sequence of facets to subdivide.
        n (int):
            Positive integer giving the number of divisions per edge.

    Returns:
        list[Facet]:
            Subdivided facets grouped in input order. Each parent yields
            n**2 children with its normal direction and 1 / n**2 of its
            area. An empty input sequence gives an empty list.
    """

    weights = _equal_area_subtriangles(n)
    if isinstance(facets, Facet):
        facets = (facets,)
    result = []
    for facet in facets:
        if not isinstance(facet, Facet):
            raise TypeError('facets must contain Facet instances')
        result.extend(Facet(vertices) for vertices in weights @ facet.vertices)
    return result
