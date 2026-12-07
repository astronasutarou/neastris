#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference facet geometry for asteroid bodies."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import ParamSpec

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..facet import Facet, subdivide_facets
from ..geometry import fibonacci_sphere, random_convex_shape, tessellation
from ..material import BaseMaterial, LambertMaterial
from .base import Body
from .tumbler import TumblingBody, _validate_inertia_tensor

__all__ = [
    'create_single_facet_body',
    'create_double_facet_body',
    'create_pyramid_body',
    'create_concave_body',
    'create_spherical_body',
    'create_tumbling_body',
    'create_binary_body',
    'create_random_convex_body',
]

_P = ParamSpec('_P')


def _body_builder(builder: Callable[_P, NDArray]) -> Callable[_P, Body]:
    """Wrap a triangle generator as a body builder.

    Arguments:
        builder (Callable):
            Function returning transformed triangle vertices with shape
            (N, 3, 3), accepting the common body-builder arguments.

    Returns:
        Callable:
            Function with the same arguments, returning a Body.
    """

    builder_signature = signature(builder)

    @wraps(builder)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> Body:
        """Build a body from transformed triangle vertices."""

        bound = builder_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        matrix = np.asarray(arguments['transform_matrix'], dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError('transform_matrix must have shape (3, 3)')
        if not np.all(np.isfinite(matrix)):
            raise ValueError('transform_matrix must contain finite values')
        arguments['transform_matrix'] = matrix

        facets = [
            Facet(vertices)
            for vertices in builder(*bound.args, **bound.kwargs)
        ]
        n_divide = arguments.get('n_divide', 1)
        if n_divide > 1:
            facets = subdivide_facets(facets, n_divide)
        return Body(
            facets=facets,
            material=arguments['material'](
                thermal_inertia=arguments['thermal_inertia']
            ),
            rotation_period=arguments['rotation_period'],
        )

    # Expose the Body return type rather than the generator's NDArray.
    wrapped.__annotations__ = {**builder.__annotations__, 'return': 'Body'}
    wrapped.__signature__ = builder_signature.replace(return_annotation='Body')
    return wrapped


def _single_facet_vertices() -> NDArray:
    """Return a centered, unit-area yz triangle with normal [1, 0, 0]."""

    radius = 2.0 / 3.0**0.75
    half_side = np.sqrt(3.0) * radius / 2.0
    return np.array([
        (0.0, 0.0, radius),
        (0.0, -half_side, -radius / 2.0),
        (0.0, half_side, -radius / 2.0),
    ])


@_body_builder
def create_single_facet_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
    """Transform a unit-area equilateral facet centered at the origin.

    The reference facet lies in the yz plane, with centroid at the
    origin and normal [1, 0, 0]. Its circumradius is r = 2 / 3**(3/4),
    with vertices (0, 0, r), (0, -sqrt(3)*r/2, -r/2), and
    (0, sqrt(3)*r/2, -r/2). Other material properties use the material
    class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Spin period in seconds. Defaults to 100.0.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Must leave
            the facet nondegenerate. Keyword-only; defaults to the
            identity matrix.

    Returns:
        Body:
            A body with one transformed facet centered at the origin.
            With the identity matrix, it is equilateral with area 1 and
            model-frame unit normal [1, 0, 0].
    """

    vertices = _single_facet_vertices()
    return vertices[np.newaxis, ...] @ np.asarray(transform_matrix).T


@_body_builder
def create_double_facet_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
    """Transform a reference facet and its reflection in the yz plane.

    The reference geometry is the triangle from create_single_facet_body
    and its reflection in the yz plane. Both facets share one material;
    unspecified material properties use the material class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Spin period in seconds. Defaults to 100.0.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite matrix M with shape (3, 3), mapping reference column
            vectors v to M @ v in the initial model frame. Must leave
            the facets nondegenerate. Keyword-only; defaults to the
            identity matrix.

    Returns:
        Body:
            A body with two coincident transformed facets centered at
            the origin. With the identity matrix, each is equilateral
            with area 1 and their model-frame unit normals are [1, 0, 0]
            and [-1, 0, 0], in that order.
    """

    vertices = _single_facet_vertices() @ np.asarray(transform_matrix).T
    # Reflection in the reference yz plane changes only the winding.
    return np.array([vertices, vertices[::-1]])


@_body_builder
def create_pyramid_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
    """Transform a regular tetrahedron centered at the origin.

    The reference tetrahedron has circumradius 1, with one vertex at
    [0, 0, 1] and an equilateral base in the plane z = -1/3. Its four
    facets have outward normals and share one material; unspecified
    material properties use the material class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Spin period in seconds. Defaults to 100.0.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Keyword-only; defaults to the identity matrix.

    Returns:
        Body:
            A body with four outward-oriented facets forming a closed
            tetrahedron centered at the origin. With the identity matrix,
            it is regular, with circumradius 1 and facet areas 2 / sqrt(3).
    """

    radius = 2.0 * np.sqrt(2.0) / 3.0
    half_side = np.sqrt(3.0) * radius / 2.0
    vertices = np.array([
        (0.0, 0.0, 1.0),
        (radius, 0.0, -1.0 / 3.0),
        (-radius / 2.0, half_side, -1.0 / 3.0),
        (-radius / 2.0, -half_side, -1.0 / 3.0),
    ])
    return np.asarray(tessellation(vertices @ np.asarray(transform_matrix).T))


@_body_builder
def create_concave_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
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
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Keyword-only; defaults to the identity matrix.

    Returns:
        Body:
            A closed, concave body with four outer facets and four cavity
            facets, in that order. The cavity apex remains at the origin.
    """

    matrix = np.asarray(transform_matrix)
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
    return triangles


@_body_builder
def create_spherical_body(
    nside: int,
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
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
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Keyword-only; defaults to the identity matrix.

    Returns:
        Body:
            A body with a closed, outward-oriented triangular surface.
            With the identity matrix, all vertices lie on the unit sphere.
    """

    points = fibonacci_sphere(nside)
    if nside < 2:
        raise ValueError('nside must be at least 2')
    return np.asarray(tessellation(points @ np.asarray(transform_matrix).T))


def create_tumbling_body(
    nside: int,
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    inertia_tensor: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    max_denominator: int = 5,
    phase_tolerance: float = 1e-2,
) -> TumblingBody:
    """Return a transformed Fibonacci sphere with free rigid-body rotation.

    The reference inertia is deformed by the same matrix as the surface,
    preserving total mass. Angular momentum points along model +z, and
    the transformed geometry defines the orientation at t = 0.
    Unspecified material properties use the material class defaults.

    Arguments:
        nside (int):
            Number of reference points on each side of the equator.
            Must be at least 2; the total is 2 * nside + 1 vertices.
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive common period in seconds. Defaults to 100.0.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Keyword-only; defaults to the identity matrix.
        inertia_tensor (ArrayLike):
            Physical central inertia tensor before transformation, with
            shape (3, 3), expressed in the reference geometry coordinates.
            Keyword-only; defaults to the identity matrix.
        max_denominator (int):
            Maximum denominator n in the component-period ratio m:n.
            Keyword-only; defaults to 100.
        phase_tolerance (float):
            Allowed angular mismatch in radians after the common period.
            Keyword-only; defaults to 1e-6.

    Returns:
        TumblingBody:
            A closed, outward-oriented triangular body with transformed
            reference mass properties and angular momentum along +z.
    """

    matrix = np.asarray(transform_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError('transform_matrix must have shape (3, 3)')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('transform_matrix must contain finite values')
    orientation, _ = np.linalg.slogdet(matrix)
    if orientation == 0:
        raise ValueError('transform_matrix must be nonsingular')

    reference_inertia = _validate_inertia_tensor(inertia_tensor)
    identity = np.eye(3)
    second_moment = (
        0.5 * np.trace(reference_inertia) * identity - reference_inertia
    )
    second_moment = matrix @ second_moment @ matrix.T
    second_moment = (second_moment + second_moment.T) / 2.0
    transformed_inertia = np.trace(second_moment) * identity - second_moment

    body = create_spherical_body(
        nside,
        thermal_inertia,
        rotation_period,
        material=material,
        transform_matrix=matrix,
    )
    return TumblingBody(
        facets=body.facets,
        material=body.material,
        rotation_period=body.rotation_period,
        inertia_tensor=transformed_inertia,
        max_denominator=max_denominator,
        phase_tolerance=phase_tolerance,
    )


@_body_builder
def create_binary_body(
    nside: int,
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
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
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v, including the sphere
            centers, in the initial model frame. Keyword-only; defaults
            to the identity matrix.

    Returns:
        Body:
            Two separate closed surfaces with outward normals, sharing
            one material and spin period. The larger component's facets
            precede the smaller component's facets; each has 4 * nside - 2
            facets.
    """

    matrix = np.asarray(transform_matrix)
    points = fibonacci_sphere(nside)
    if nside < 2:
        raise ValueError('nside must be at least 2')

    triangles = []
    for center, radius in [((-0.4, 0.0, 0.0), 1.0), ((1.6, 0.0, 0.0), 0.5)]:
        vertices = (radius * points + center) @ matrix.T
        triangles.extend(tessellation(vertices))
    return np.asarray(triangles)


@_body_builder
def create_random_convex_body(
    thermal_inertia: float = 100.0,
    rotation_period: float = 100.0,
    *,
    random_seed: int = 42,
    n_samples: int = 200,
    sigma: float = 0.05,
    n_divide: int = 1,
    material: type[BaseMaterial] = LambertMaterial,
    transform_matrix: ArrayLike = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
) -> NDArray:
    """Return a convex body generated by a random point cloud.

    The reference points have uniformly sampled sphere directions and
    normally distributed radii with mean 1 and standard deviation sigma.
    The outward-oriented convex hull is centered at the mean position
    of its facet centroids before transformation. Unspecified material
    properties use the material class defaults.

    Arguments:
        thermal_inertia (float):
            Thermal inertia in J/(m²·K·s^0.5). Defaults to 100.0.
        rotation_period (float):
            Finite, positive spin period in seconds. Defaults to 100.0.
        random_seed (int):
            Nonnegative seed for the random point generator. Keyword-only;
            defaults to 42.
        n_samples (int):
            Number of reference points. Must be at least 4 to form a
            convex hull. Keyword-only; defaults to 200.
        sigma (float):
            Finite, nonnegative standard deviation of the sampled radii.
            Keyword-only; defaults to 0.05.
        n_divide (int):
            Number of divisions per facet edge. Values greater than one
            divide each hull facet into n_divide**2 equal-area facets;
            otherwise no subdivision is performed. Keyword-only;
            defaults to 1.
        material (type[BaseMaterial]):
            Material class instantiated with thermal_inertia. Keyword-only;
            defaults to LambertMaterial.
        transform_matrix (ArrayLike):
            Finite, nonsingular matrix M with shape (3, 3), mapping
            reference column vectors v to M @ v in the initial model
            frame. Keyword-only; defaults to the identity matrix.

    Returns:
        Body:
            A body with a triangulated convex hull. With the identity
            matrix, its facet centroids have mean position [0, 0, 0].
    """

    if not isinstance(n_divide, (int, np.integer)) or isinstance(
        n_divide, (bool, np.bool_)
    ):
        raise TypeError('n_divide must be an integer')

    vertices = random_convex_shape(n_samples, random_seed, sigma)
    return vertices @ np.asarray(transform_matrix).T
