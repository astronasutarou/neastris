"""Checks for common body-builder arguments and facet transforms."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import LambertMaterial
from astris.body import (
    create_binary_body,
    create_concave_body,
    create_double_facet_body,
    create_pyramid_body,
    create_random_convex_body,
    create_single_facet_body,
    create_spherical_body,
)


@pytest.fixture(params=[
    pytest.param(create_single_facet_body, id='single-facet'),
    pytest.param(create_double_facet_body, id='double-facet'),
    pytest.param(create_pyramid_body, id='pyramid'),
    pytest.param(create_concave_body, id='concave'),
    pytest.param(partial(create_spherical_body, 10), id='spherical'),
    pytest.param(partial(create_binary_body, 10), id='binary'),
    pytest.param(
        partial(create_random_convex_body, n_samples=64, random_seed=9),
        id='random-convex',
    ),
])
def body_factory(request):
    """Body builders with fixed, small sampling counts where needed."""

    return request.param


@pytest.mark.parametrize(
    ('factory', 'expected_normals'),
    [
        (create_single_facet_body, [[1, 0, 0]]),
        (create_double_facet_body, [[1, 0, 0], [-1, 0, 0]]),
    ],
)
def test_factories_create_model_geometry(factory, expected_normals):
    body = factory(250.0, 3600.0)
    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(body.areas, np.ones(len(expected_normals)))
    assert_array_equal(body.normals(0.0), expected_normals)
    for facet in body.facets:
        assert_array_equal(facet.vertices[:, 0], np.zeros(3))
        assert_allclose(facet.vertices.mean(axis=0), np.zeros(3), atol=1e-15)
        edges = np.roll(facet.vertices, -1, axis=0) - facet.vertices
        lengths = np.linalg.norm(edges, axis=1)
        assert_allclose(lengths, np.full(3, lengths[0]))


def test_factory_default_transform_is_identity(body_factory):
    default = body_factory()
    explicit = body_factory(transform_matrix=np.eye(3).tolist())

    assert type(default.material) is LambertMaterial
    assert_array_equal(default.areas, explicit.areas)
    assert_array_equal(default.normals(0.0), explicit.normals(0.0))
    for original, transformed in zip(default.facets, explicit.facets):
        assert_array_equal(original.vertices, transformed.vertices)


def test_factory_accepts_material_class(body_factory, angular_material_class):
    body = body_factory(
        thermal_inertia=250.0, rotation_period=3600.0,
        material=angular_material_class,
    )

    assert type(body.material) is angular_material_class
    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0


@pytest.mark.parametrize(
    'factory', [create_single_facet_body, create_double_facet_body]
)
@pytest.mark.parametrize(
    ('matrix', 'vertices', 'normal', 'area'),
    [
        (
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            [
                [1, 0, 0],
                [-0.5, 0, -np.sqrt(3) / 2],
                [-0.5, 0, np.sqrt(3) / 2],
            ],
            [0, 1, 0],
            1.0,
        ),
        (
            [[1, 1, 0], [0, 2, 0], [0, 0, 3]],
            [
                [0, 0, 3],
                [-np.sqrt(3) / 2, -np.sqrt(3), -1.5],
                [np.sqrt(3) / 2, np.sqrt(3), -1.5],
            ],
            np.array([2, -1, 0]) / np.sqrt(5),
            3 * np.sqrt(5),
        ),
        (
            [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
            [
                [0, 0, 1],
                [0, np.sqrt(3) / 2, -0.5],
                [0, -np.sqrt(3) / 2, -0.5],
            ],
            [-1, 0, 0],
            1.0,
        ),
    ],
    ids=['rotation', 'scale-and-shear', 'reflection'],
)
def test_factory_transforms_vertices_and_recomputes_geometry(
    factory, matrix, vertices, normal, area
):
    # Expected coordinates above are expressed in units of circumradius.
    vertices = np.array(vertices) * (2.0 / 3.0**0.75)
    matrix = np.array(matrix, dtype=float)
    body = factory(250.0, 3600.0, transform_matrix=matrix)
    # Geometry must remain independent of the input matrix.
    matrix[:] = 0.0

    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(body.areas, np.full(len(body.facets), area))
    assert_allclose(body.facets[0].vertices, vertices)
    assert_allclose(body.normals(0.0)[0], normal)
    if len(body.facets) == 2:
        assert_allclose(body.facets[1].vertices, np.array(vertices)[::-1])
        assert_allclose(body.normals(0.0)[1], -np.array(normal))


@pytest.mark.parametrize(
    'matrix',
    [
        np.eye(2),
        np.ones((3, 4)),
        np.ones(3),
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
    ],
)
def test_factory_rejects_invalid_transform_matrix(body_factory, matrix):
    with pytest.raises(ValueError, match='transform_matrix'):
        body_factory(transform_matrix=matrix)


@pytest.mark.parametrize(
    ('factory', 'matrix', 'message'),
    [
        pytest.param(
            create_single_facet_body, np.zeros((3, 3)), 'nondegenerate',
            id='single-facet-collapse',
        ),
        pytest.param(
            create_double_facet_body, np.zeros((3, 3)), 'nondegenerate',
            id='double-facet-collapse',
        ),
        pytest.param(
            create_pyramid_body, np.zeros((3, 3)), 'nondegenerate',
            id='pyramid-collapse',
        ),
        pytest.param(
            create_pyramid_body, np.diag([1.0, 1.0, 0.0]), 'nondegenerate',
            id='pyramid-flatten',
        ),
        pytest.param(
            create_concave_body, np.zeros((3, 3)), 'nonsingular',
            id='concave-collapse',
        ),
        pytest.param(
            create_concave_body, np.diag([1.0, 1.0, 0.0]), 'nonsingular',
            id='concave-flatten',
        ),
        pytest.param(
            partial(create_spherical_body, 10), np.diag([1.0, 1.0, 0.0]),
            None, id='spherical-flatten',
        ),
        pytest.param(
            partial(create_binary_body, 10), np.diag([1.0, 1.0, 0.0]),
            None, id='binary-flatten',
        ),
    ],
)
def test_factory_rejects_degenerate_transform(factory, matrix, message):
    with pytest.raises(ValueError, match=message):
        factory(transform_matrix=matrix)
