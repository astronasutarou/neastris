#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fibonacci sphere sampling and outward-oriented surface triangles."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError

__all__ = [
    'fibonacci_sphere',
    'tessellation',
]


def fibonacci_sphere(
    n_side: int,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    z_scale: float = 1.0,
) -> NDArray:
    """Generate Fibonacci points on the unit sphere, then scale each axis.

    The Fibonacci lattice follows González (2010). Use
    indices i = -n_side, ..., n_side and longitude 2 * pi * i / phi,
    where phi is the golden ratio. For N = 2 * n_side + 1, use z = 2i / N
    to cover the full sphere with equally spaced heights.
    Approximate uniformity applies to the unit sphere before scaling.
    Multiply the generated x, y, and z coordinates by their respective
    scale factors. The poles are excluded, and the scaled equatorial
    point is [x_scale, 0, 0]. Positive scales define an ellipsoid's
    semi-axis lengths; negative scales reflect an axis and zero scales
    collapse it.

    Arguments:
        n_side (int):
            Nonnegative number of points on each side of the equator.
            The total number of points is 2 * n_side + 1.
        x_scale (float):
            Finite multiplier for the x coordinates. Defaults to 1.0.
        y_scale (float):
            Finite multiplier for the y coordinates. Defaults to 1.0.
        z_scale (float):
            Finite multiplier for the z coordinates. Defaults to 1.0.

    Returns:
        NDArray:
            Scaled Cartesian coordinates with shape (2 * n_side + 1, 3),
            ordered by increasing unscaled z coordinate. For tessellation,
            use n_side >= 2 and nonzero scales to obtain a closed surface.

    References:
        González, Á. (2010). Measurement of Areas on a Sphere Using
        Fibonacci and Latitude–Longitude Lattices.
        Mathematical Geosciences, 42, 49–64.
        https://doi.org/10.1007/s11004-009-9257-x
    """
    if not isinstance(n_side, (int, np.integer)) or isinstance(
        n_side, (bool, np.bool_)
    ):
        raise TypeError('n_side must be an integer')
    if n_side < 0:
        raise ValueError('n_side must be nonnegative')
    n_side = int(n_side)
    scales = np.asarray([x_scale, y_scale, z_scale], dtype=np.float64)
    if scales.shape != (3,) or not np.all(np.isfinite(scales)):
        raise ValueError(
            'x_scale, y_scale, and z_scale must be finite scalars'
        )

    index = np.arange(-n_side, n_side + 1, dtype=np.float64)
    n_point = 2 * n_side + 1
    z = 2.0 * index / n_point
    radius = np.sqrt(1.0 - z * z)
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    longitude = 2.0 * np.pi / golden_ratio * index
    points = np.column_stack((
        radius * np.cos(longitude),
        radius * np.sin(longitude),
        z,
    ))
    return points * scales


def tessellation(points: NDArray) -> list[NDArray]:
    """Triangulate the convex hull of a three-dimensional point cloud.

    Each triangle's vertex order follows the right-hand rule with an
    outward normal, so the returned arrays can be passed directly to
    Facet. For points from fibonacci_sphere with nonzero axis scales,
    all points are vertices and the closed surface consists of
    2 * points.shape[0] - 4 triangles.

    Arguments:
        points (NDArray):
            Finite Cartesian coordinates with shape (N, 3), where N >= 4.
            The points must span three dimensions. Coordinates and their
            units are preserved; only convex-hull vertices are used.

    Returns:
        list[NDArray]:
            Triangle vertex arrays, each with shape (3, 3), suitable for
            ``[Facet(vertices) for vertices in tessellation(points)]``.
            Vertex coordinates are copied from the input.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 4:
        raise ValueError('points must have shape (N, 3) with N >= 4')
    if not np.all(np.isfinite(points)):
        raise ValueError('points must contain only finite coordinates')

    try:
        hull = ConvexHull(points)
    except QhullError as error:
        raise ValueError(
            'points must define a nondegenerate three-dimensional convex hull'
        ) from error

    triangles = points[hull.simplices]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    inward = np.sum(normals * hull.equations[:, :3], axis=1) < 0.0
    triangles[inward] = triangles[inward, ::-1]
    return list(triangles)
