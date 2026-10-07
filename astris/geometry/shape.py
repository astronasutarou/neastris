#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference shape coordinates and convex-hull tessellation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError

__all__ = ['fibonacci_sphere', 'random_convex_shape', 'tessellation']


def fibonacci_sphere(
    n_side: int,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    z_scale: float = 1.0,
) -> NDArray:
    """Return a scaled Fibonacci lattice on the unit sphere.

    The lattice follows González (2010) and is approximately uniform
    before scaling. It excludes the poles and includes [x_scale, 0, 0].
    Positive scales define ellipsoid semi-axes; negative scales reflect
    an axis and zero scales collapse it. For Body geometry, the scales
    refer to the model frame.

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


def random_convex_shape(
    n_points: int = 100000, random_seed: int = 42,
) -> NDArray:
    """Return a convex triangular mesh from a random point cloud.

    The convex hull of normally distributed points is scaled so its
    facet centroids have mean distance one from the origin. Facet
    normals point outward.

    Arguments:
        n_points (int):
            Number of reference points. Must be at least 4 to form a
            convex hull. Defaults to 100000.
        random_seed (int):
            Nonnegative seed for the random point generator. Defaults to 42.

    Returns:
        NDArray:
            Triangle vertex coordinates with shape (N, 3, 3), where N is
            the number of hull facets. Facet centroids have mean radius
            one about the origin.
    """

    rng = np.random.default_rng(random_seed)
    points = rng.normal(np.zeros(3), np.ones(3), size=(n_points, 3))
    triangles = np.asarray(tessellation(points))
    mean_radius = np.linalg.norm(triangles.mean(axis=1), axis=1).mean()
    return triangles / mean_radius


def tessellation(points: NDArray) -> list[NDArray]:
    """Triangulate the convex hull of a three-dimensional point cloud.

    Each triangle's vertex order follows the right-hand rule with an
    outward normal. The returned arrays are suitable for Facet.

    Arguments:
        points (NDArray):
            Finite Cartesian coordinates with shape (N, 3), where N >= 4.
            The points must span three dimensions. Coordinates and their
            units are preserved; only convex-hull vertices are used.

    Returns:
        list[NDArray]:
            Triangle vertex arrays, each with shape (3, 3), suitable for
            ``[Facet(vertices) for vertices in tessellation(points)]``.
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
