#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference facet geometry for asteroid bodies."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import ConvexHull

from ..facet import Facet
from ..geometry import fibonacci_sphere, tessellation
from ..material import BaseMaterial, LambertMaterial
from .core import Body

__all__ = [
    'create_single_facet_body',
    'create_double_facet_body',
    'create_pyramid_body',
    'create_concave_body',
    'create_spherical_body',
    'create_binary_body',
    'create_random_convex_body',
]


def create_single_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Transform a unit-area equilateral facet centered at the origin.

    The reference facet lies in the yz plane, with centroid at the
    origin and normal [1, 0, 0]. Its circumradius is r = 2 / 3**(3/4),
    with vertices (0, 0, r), (0, -sqrt(3)*r/2, -r/2), and
    (0, sqrt(3)*r/2, -r/2). Other material properties use the material
    class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Defaults to
            the identity matrix; must leave the facet nondegenerate.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A body with one transformed facet centered at the origin.
            With the identity matrix, it is equilateral with area 1 and
            model-frame unit normal [1, 0, 0].
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')
    radius = 2.0 / 3.0**0.75
    half_side = np.sqrt(3.0) * radius / 2.0
    vertices = np.array([
        (0.0, 0.0, radius),
        (0.0, -half_side, -radius / 2.0),
        (0.0, half_side, -radius / 2.0),
    ])
    facet = Facet(vertices @ matrix.T)
    return Body(
        facets=[facet],
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotational_period,
    )


def create_double_facet_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Transform a reference facet and its reflection in the yz plane.

    The reference geometry is the triangle from create_single_facet_body
    and its reflection in the yz plane. Both facets share one material;
    unspecified material properties use the material class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Defaults to
            the identity matrix; must leave the facets nondegenerate.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A body with two coincident transformed facets centered at
            the origin. With the identity matrix, each is equilateral
            with area 1 and their model-frame unit normals are [1, 0, 0]
            and [-1, 0, 0], in that order.
    """

    body = create_single_facet_body(
        thermal_inertia, rotational_period, transform_matrix, material=material
    )
    # Reflection in the reference yz plane changes only the winding.
    mirrored_facet = Facet(body.facets[0].vertices[::-1])
    return Body(
        facets=[body.facets[0], mirrored_facet],
        material=body.material,
        rotation_period=body.rotation_period,
    )


def create_pyramid_body(
    thermal_inertia: float = 100.0,
    rotational_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Transform a regular tetrahedron centered at the origin.

    The reference tetrahedron has circumradius 1, with one vertex at
    [0, 0, 1] and an equilateral base in the plane z = -1/3. Its four
    facets have outward normals and share one material; unspecified
    material properties use the material class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotational_period (float):
            Spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Defaults to the identity matrix.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A body with four outward-oriented facets forming a closed
            tetrahedron centered at the origin. With the identity matrix,
            it is regular, with circumradius 1 and facet areas 2 / sqrt(3).
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')

    radius = 2.0 * np.sqrt(2.0) / 3.0
    half_side = np.sqrt(3.0) * radius / 2.0
    vertices = np.array([
        (0.0, 0.0, 1.0),
        (radius, 0.0, -1.0 / 3.0),
        (-radius / 2.0, half_side, -1.0 / 3.0),
        (-radius / 2.0, -half_side, -1.0 / 3.0),
    ])
    facets = [Facet(points) for points in tessellation(vertices @ matrix.T)]
    return Body(
        facets=facets,
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotational_period,
    )


def create_concave_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Transform a square pyramid with an indented base.

    The reference outer pyramid has height 2, apex [-4/3, 0, 0], and a
    square base of side length 2 in the plane x = 2/3. The whole base is
    indented toward -x to [0, 0, 0], giving a depth of 1/3 of the outer
    height. The eight facets have outward normals, including those
    facing into the cavity. Other material properties use the material
    class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Defaults to the identity matrix.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A closed, concave body with four outer facets and four cavity
            facets, in that order. The cavity apex remains at the origin.
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')
    orientation, _ = np.linalg.slogdet(matrix)
    if orientation == 0:
        raise ValueError('transform_matrix must be nonsingular')

    vertices = np.array([
        (-4.0 / 3.0, 0.0, 0.0),
        (2.0 / 3.0, -1.0, -1.0),
        (2.0 / 3.0, 1.0, -1.0),
        (2.0 / 3.0, 1.0, 1.0),
        (2.0 / 3.0, -1.0, 1.0),
        (0.0, 0.0, 0.0),
    ])
    indices = np.array([
        (0, 2, 1),
        (0, 3, 2),
        (0, 4, 3),
        (0, 1, 4),
        (5, 1, 2),
        (5, 2, 3),
        (5, 3, 4),
        (5, 4, 1),
    ])
    triangles = vertices[indices] @ matrix.T
    if orientation < 0:
        triangles = triangles[:, ::-1, :]
    facets = [Facet(triangle) for triangle in triangles]
    return Body(
        facets=facets,
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotation_period,
    )


def create_spherical_body(
    nside: int,
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Return a transformed Fibonacci sphere as a closed triangular body.

    The reference vertices lie on the unit sphere centered at the origin.
    Facet normals point outward. Unspecified material properties use
    the material class defaults.

    Arguments:
        nside (int):
            Number of reference points on each side of the equator.
            Must be at least 2; the total is 2 * nside + 1 vertices.
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Defaults to the identity matrix.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A body with a closed, outward-oriented triangular surface.
            With the identity matrix, all vertices lie on the unit sphere.
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')

    points = fibonacci_sphere(nside)
    if nside < 2:
        raise ValueError('nside must be at least 2')
    facets = [Facet(vertices) for vertices in tessellation(points @ matrix.T)]
    return Body(
        facets=facets,
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotation_period,
    )


def create_binary_body(
    nside: int,
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Return a transformed binary body made of two Fibonacci spheres.

    The reference spheres have centers [-0.4, 0, 0] and [1.6, 0, 0],
    with radii 1.0 and 0.5, respectively. Both components share one
    material and rotate together about the model's +z axis through
    the origin. Unspecified material properties use the material class
    defaults.

    Arguments:
        nside (int):
            Number of reference points on each side of each sphere's
            equator. Must be at least 2; each sphere has 2 * nside + 1
            vertices.
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v, including the sphere
            centers, in the initial model frame. Defaults to the identity
            matrix.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            Two separate closed surfaces with outward normals, sharing
            one material and spin period. The larger component's facets
            precede the smaller component's facets; each has 4 * nside - 2
            facets.
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')

    points = fibonacci_sphere(nside)
    if nside < 2:
        raise ValueError('nside must be at least 2')

    facets = []
    for center, radius in [((-0.4, 0.0, 0.0), 1.0), ((1.6, 0.0, 0.0), 0.5)]:
        vertices = (radius * points + center) @ matrix.T
        facets.extend(Facet(triangle) for triangle in tessellation(vertices))
    return Body(
        facets=facets,
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotation_period,
    )


def create_random_convex_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    n_points: int = 100000,
    random_seed: int = 42,
    *,
    material: type[BaseMaterial] = LambertMaterial,
) -> Body:
    """Return a convex body generated by a random point cloud.

    The reference vertices lie on the unit sphere centered at the origin.
    Facet normals point outward. Unspecified material properties use
    the material class defaults.

    Arguments:
        n_points (int):
            Number of random points to generate on the unit sphere.
            Must be at least 4 to form a convex hull.
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive spin period in seconds. Defaults to 100.0.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Defaults to the identity matrix.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.

    Returns:
        Body:
            A body with a closed, outward-oriented triangular surface.
            With the identity matrix, all vertices lie on the unit sphere.
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')

    rng = np.random.default_rng(random_seed)
    ptr = rng.normal(np.zeros(3), np.ones(3), size=(n_points, 3))
    ptr = ptr / np.sqrt((ptr**2).sum(axis=1).max())
    hull = ConvexHull(ptr)
    vertices = []
    for idx in hull.simplices:
        v0 = ptr[idx[0]]
        v1 = ptr[idx[1]]
        v2 = ptr[idx[2]]
        if np.cross(v1 - v0, v2 - v0).dot(v0) > 0:
            vertices.append((v0, v1, v2))
        else:
            vertices.append((v0, v2, v1))
    vertices = np.array(vertices)
    facets = [Facet(v) for v in (vertices @ matrix.T)]
    return Body(
        facets=facets,
        material=material(thermal_inertia=thermal_inertia),
        rotation_period=rotation_period,
    )
