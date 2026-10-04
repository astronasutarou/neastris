#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference facet geometry for asteroid bodies."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..facet import Facet
from ..material import Material
from .core import Body

__all__ = [
    'create_single_facet_body',
    'create_double_facet_body',
]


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
