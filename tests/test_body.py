"""Checks for immutable model geometry and rotation about model +z."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Facet, Material
from astris.body import (
    create_concave_body,
    create_double_facet_body,
    create_pyramid_body,
    create_random_convex_body,
    create_single_facet_body,
    create_spherical_body,
)


def test_body_preserves_geometry_and_mutable_material():
    facet = Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    facets = [facet]
    material = Material(thermal_inertia=200.0)
    body = Body(facets=facets, material=material, rotation_period=3600.0)
    facets.clear()

    assert body.facets == (facet,)
    assert body.material is material
    assert body.rotation_period == 3600.0
    assert_array_equal(body._normals, [[0, 0, 1]])
    assert_array_equal(body.facets[0].vertices, facet.vertices)
    material.thermal_inertia = 100.0
    body.material.albedo = 0.1
    assert body.material.thermal_inertia == 100.0
    assert material.albedo == 0.1


@pytest.mark.parametrize('facet_count', [1, 3])
def test_body_accepts_coordinate_array_and_thermal_inertia(
    axis_facets, facet_count
):
    facets = axis_facets[:facet_count]
    vertices = np.array([facet.vertices for facet in facets])
    reference = Body(facets, Material(100.0), rotation_period=4.0)
    body = Body(vertices, 100.0, rotation_period=4.0)
    vertices[:] = 0.0

    assert isinstance(body.facets, tuple)
    assert all(isinstance(facet, Facet) for facet in body.facets)
    assert isinstance(body.material, Material)
    assert body.material == reference.material
    assert_array_equal(body.vertices(), reference.vertices())
    assert_allclose(body.vertices(0.7), reference.vertices(0.7))
    assert_allclose(body.normals(0.7), reference.normals(0.7))
    assert_array_equal(body.areas, reference.areas)
    assert all(not facet.vertices.flags.writeable for facet in body.facets)


@pytest.mark.parametrize('value', [100.0, np.float32(100), np.float64(100)])
def test_body_converts_floating_thermal_inertia_to_mutable_material(
    axis_facets, value
):
    body = Body(axis_facets, value, rotation_period=4.0)
    other = Body(axis_facets, value, rotation_period=4.0)

    assert isinstance(body.material, Material)
    assert body.material == Material(100.0)
    assert body.material is not other.material
    body.material.thermal_inertia = 200.0
    assert body.material.thermal_inertia == 200.0
    assert other.material.thermal_inertia == 100.0


@pytest.mark.parametrize(
    ('vertices', 'error'),
    [
        (np.zeros((3, 3)), TypeError),
        (np.zeros((1, 3, 2)), TypeError),
        (np.full((1, 3, 3), np.nan), ValueError),
        (np.zeros((1, 3, 3)), ValueError),
    ],
)
def test_body_rejects_invalid_coordinate_arrays(vertices, error):
    with pytest.raises(error):
        Body(vertices, Material(100.0), rotation_period=4.0)


@pytest.mark.parametrize('value', [0.0, -1.0, np.nan, np.inf])
def test_body_rejects_invalid_floating_thermal_inertia(axis_facets, value):
    with pytest.raises(ValueError, match='thermal_inertia'):
        Body(axis_facets, value, rotation_period=4.0)


@pytest.mark.parametrize(
    'attribute', ['facets', 'material', 'rotation_period']
)
def test_body_attributes_cannot_be_reassigned(axis_facets, attribute):
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)

    with pytest.raises(FrozenInstanceError):
        setattr(body, attribute, getattr(body, attribute))


def test_body_facet_collection_and_geometry_are_readonly(axis_facets):
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)

    with pytest.raises(TypeError):
        body.facets[0] = axis_facets[1]
    with pytest.raises(AttributeError):
        body.facets.append(axis_facets[0])
    with pytest.raises(ValueError):
        body.areas[0] = 2.0
    with pytest.raises(ValueError):
        body._normals[0] = [0, 0, 1]
    with pytest.raises(ValueError):
        body.facets[0].vertices[0] = [1, 1, 1]


def test_rotation_frequencies_and_replacement(axis_facets):
    body = Body(axis_facets[:1], Material(200.0), rotation_period=4.0)
    assert body.rotation_frequency == pytest.approx(0.25)
    assert body.angular_frequency == pytest.approx(np.pi / 2)

    updated = replace(body, rotation_period=8.0)
    assert updated.rotation_frequency == pytest.approx(0.125)
    assert updated.angular_frequency == pytest.approx(np.pi / 4)
    assert body.rotation_period == 4.0
    assert updated.facets == body.facets
    assert updated.material is body.material


@pytest.mark.parametrize('period', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_rotation_period_is_rejected(axis_facets, period):
    with pytest.raises(ValueError, match='rotation_period'):
        Body(axis_facets[:1], Material(200.0), rotation_period=period)


def test_invalid_facet_type_is_rejected():
    with pytest.raises(TypeError, match='Facet'):
        Body([object()], Material(200.0), rotation_period=3600.0)


@pytest.mark.parametrize(
    'material', [object(), 100, True, '100', np.array(100.0)]
)
def test_invalid_material_type_is_rejected(axis_facets, material):
    with pytest.raises(TypeError, match='Material'):
        Body(axis_facets[:1], material, rotation_period=3600.0)


@pytest.mark.parametrize(
    ('time', 'expected'),
    [
        (0.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (1.0, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        (4.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (-1.0, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ],
)
def test_normals_rotate_about_model_z(axis_facets, time, expected):
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)
    assert_allclose(body.normals(time), expected, atol=1e-15)


@pytest.mark.parametrize('facet_count', [1, 3])
def test_normals_preserve_geometry_and_facet_axis(axis_facets, facet_count):
    body = Body(
        axis_facets[:facet_count], Material(100.0), rotation_period=3.0
    )
    initial = body._normals.copy()
    rotated = body.normals(0.7)

    assert rotated.shape == (facet_count, 3)
    assert_allclose(np.linalg.norm(rotated, axis=1), np.ones(facet_count))
    assert_array_equal(rotated[:, 2], initial[:, 2])
    assert_array_equal(body._normals, initial)
    rotated[:] = 0.0
    assert_array_equal(body._normals, initial)
    assert_allclose(np.linalg.norm(body.normals(0.7), axis=1), 1.0)


@pytest.mark.parametrize(
    'time', [np.nan, np.inf, -np.inf, np.array([1.0]), np.array([[1.0]])]
)
def test_normals_reject_nonfinite_or_nonscalar_times(axis_facets, time):
    body = Body(axis_facets[:1], Material(100.0), rotation_period=4.0)
    with pytest.raises(ValueError, match='finite scalar'):
        body.normals(time)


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


@pytest.mark.parametrize(
    'factory',
    [
        create_single_facet_body,
        create_double_facet_body,
        create_pyramid_body,
        create_concave_body,
    ],
)
def test_factory_default_transform_is_identity(factory):
    default = factory()
    explicit = factory(transform_matrix=np.eye(3).tolist())

    assert_array_equal(default.areas, explicit.areas)
    assert_array_equal(default.normals(0.0), explicit.normals(0.0))
    for original, transformed in zip(default.facets, explicit.facets):
        assert_array_equal(original.vertices, transformed.vertices)


@pytest.mark.parametrize(
    'factory', [create_single_facet_body, create_double_facet_body]
)
@pytest.mark.parametrize(
    ('matrix', 'vertices', 'normal', 'area'),
    [
        (
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            [
                [0, 0, 1],
                [np.sqrt(3) / 2, 0, -0.5],
                [-np.sqrt(3) / 2, 0, -0.5],
            ],
            [0, 1, 0],
            1.0,
        ),
        (
            [[1, 1, 0], [0, 2, 0], [0, 0, 3]],
            [
                [1, 2, 0],
                [-0.5, -1, 3 * np.sqrt(3) / 2],
                [-0.5, -1, -3 * np.sqrt(3) / 2],
            ],
            np.array([2, -1, 0]) / np.sqrt(5),
            3 * np.sqrt(5),
        ),
        (
            [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
            [
                [0, -1, 0],
                [0, 0.5, np.sqrt(3) / 2],
                [0, 0.5, -np.sqrt(3) / 2],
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
    body = factory(250.0, 3600.0, matrix)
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
    'factory',
    [
        create_single_facet_body,
        create_double_facet_body,
        create_pyramid_body,
        create_concave_body,
    ],
)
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
def test_factory_rejects_invalid_transform_matrix(factory, matrix):
    with pytest.raises(ValueError, match='transform_matrix'):
        factory(transform_matrix=matrix)


@pytest.mark.parametrize(
    'factory',
    [create_single_facet_body, create_double_facet_body, create_pyramid_body],
)
def test_factory_rejects_transform_that_collapses_facet(factory):
    with pytest.raises(ValueError, match='nondegenerate'):
        factory(transform_matrix=np.zeros((3, 3)))


def test_pyramid_factory_creates_centered_regular_tetrahedron():
    body = create_pyramid_body()
    vertices = np.unique(
        np.concatenate([facet.vertices for facet in body.facets]), axis=0
    )
    centroids = np.array([
        facet.vertices.mean(axis=0) for facet in body.facets
    ])
    indices = np.triu_indices(4, k=1)
    lengths = np.linalg.norm(
        vertices[indices[0]] - vertices[indices[1]], axis=1
    )
    point_indices = {tuple(vertex): i for i, vertex in enumerate(vertices)}
    edges = Counter()
    for facet in body.facets:
        indices = [point_indices[tuple(vertex)] for vertex in facet.vertices]
        edges.update(zip(indices, indices[1:] + indices[:1]))

    assert len(body.facets) == 4
    assert vertices.shape == (4, 3)
    assert body.rotation_period == 100.0
    assert body.material.thermal_inertia == 100.0
    assert_allclose(vertices.mean(axis=0), 0.0, atol=1e-15)
    assert_allclose(np.linalg.norm(vertices, axis=1), 1.0)
    assert np.any(np.all(vertices == [0, 0, 1], axis=1))
    assert_allclose(lengths, np.sqrt(8.0 / 3.0))
    assert_allclose(body.areas, np.full(4, 2.0 / np.sqrt(3.0)))
    assert_allclose(np.sum(body.normals(0.0) * centroids, axis=1), 1.0 / 3.0)
    assert len(edges) == 12
    assert all(
        count == 1 and edges[v, u] == 1 for (u, v), count in edges.items()
    )


@pytest.mark.parametrize(
    'matrix',
    [
        np.diag([2.0, 3.0, 4.0]),
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float),
        np.array([[2, 0.5, 0], [0, 3, 0.2], [0, 0, -4]], dtype=float),
    ],
    ids=['scale', 'rotation', 'shear-and-reflection'],
)
def test_pyramid_factory_preserves_transform_and_outward_normals(matrix):
    reference = create_pyramid_body()
    vertices = np.unique(
        np.concatenate([facet.vertices for facet in reference.facets]), axis=0
    )
    matrix = matrix.copy()
    expected_vertices = np.unique(vertices @ matrix.T, axis=0)
    expected_volume = abs(np.linalg.det(matrix)) * 8.0 / (9.0 * np.sqrt(3.0))
    body = create_pyramid_body(250.0, 3600.0, matrix)
    matrix[:] = 0.0
    actual_vertices = np.unique(
        np.concatenate([facet.vertices for facet in body.facets]), axis=0
    )
    centroids = np.array([
        facet.vertices.mean(axis=0) for facet in body.facets
    ])
    heights = np.sum(body.normals(0.0) * centroids, axis=1)

    assert len(body.facets) == 4
    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(actual_vertices, expected_vertices)
    assert_allclose(actual_vertices.mean(axis=0), 0.0, atol=1e-15)
    assert np.all(heights > 0.0)
    assert body.areas @ heights / 3.0 == pytest.approx(expected_volume)


def test_pyramid_factory_rejects_flattened_body():
    with pytest.raises(ValueError, match='nondegenerate'):
        create_pyramid_body(transform_matrix=np.diag([1.0, 1.0, 0.0]))


def test_concave_factory_creates_closed_indented_square_pyramid():
    body = create_concave_body()
    triangles = body.vertices()
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    base = vertices[vertices[:, 0] == 1.0 / 3.0]
    normals = body.normals()
    centroids = triangles.mean(axis=1)
    edges = Counter()
    for triangle in triangles:
        points = [tuple(vertex) for vertex in triangle]
        edges.update(zip(points, points[1:] + points[:1]))

    assert triangles.shape == (8, 3, 3)
    assert vertices.shape == (6, 3)
    assert body.material.thermal_inertia == 100.0
    assert body.rotation_period == 100.0
    assert np.any(np.all(vertices == [-2.0 / 3.0, 0.0, 0.0], axis=1))
    assert_array_equal(base[:, 1:], [[-1, -1], [-1, 1], [1, -1], [1, 1]])
    assert_array_equal(triangles[4:, 0], np.zeros((4, 3)))
    outer_height = vertices[:, 0].max() - vertices[:, 0].min()
    cavity_depth = base[0, 0]
    assert cavity_depth / outer_height == pytest.approx(1.0 / 3.0)
    assert np.all(body.areas > 0.0)
    assert np.all(normals[:4, 0] < 0.0)
    assert np.all(normals[4:, 0] > 0.0)
    assert len(edges) == 24
    assert all(
        count == 1 and edges[v, u] == 1 for (u, v), count in edges.items()
    )
    assert body.areas @ np.sum(
        normals * centroids, axis=1
    ) / 3 == pytest.approx(8.0 / 9.0)
    # A concave surface has vertices outside some outward facet half-spaces.
    distances = np.sum(
        (vertices[np.newaxis, ...] - triangles[..., 0, np.newaxis, :])
        * normals[..., np.newaxis, :],
        axis=-1,
    )
    assert np.any(distances > 1e-12)


@pytest.mark.parametrize(
    'matrix',
    [
        np.diag([2.0, 3.0, 4.0]),
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float),
        np.array([[2, 0.5, 0], [0, 3, 0.2], [0, 0, -4]], dtype=float),
    ],
    ids=['scale', 'rotation', 'shear-and-reflection'],
)
def test_concave_factory_preserves_transform_and_outward_normals(matrix):
    reference = create_concave_body()
    expected_vertices = reference.vertices() @ matrix.T
    expected_normals = reference.normals() @ np.linalg.inv(matrix)
    expected_normals /= np.linalg.norm(expected_normals, axis=1, keepdims=True)
    expected_volume = abs(np.linalg.det(matrix)) * 8.0 / 9.0
    if np.linalg.det(matrix) < 0.0:
        expected_vertices = expected_vertices[:, ::-1, :]
    body = create_concave_body(
        thermal_inertia=250.0,
        rotation_period=3600.0,
        transform_matrix=matrix,
    )
    matrix[:] = 0.0
    normals = body.normals()
    centroids = body.vertices().mean(axis=1)

    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(body.vertices(), expected_vertices)
    assert_allclose(normals, expected_normals)
    assert body.areas @ np.sum(
        normals * centroids, axis=1
    ) / 3 == pytest.approx(expected_volume)


@pytest.mark.parametrize(
    'matrix', [np.zeros((3, 3)), np.diag([1.0, 1.0, 0.0])]
)
def test_concave_factory_rejects_singular_transform(matrix):
    with pytest.raises(ValueError, match='nonsingular'):
        create_concave_body(transform_matrix=matrix)


@pytest.mark.parametrize('nside', [2, np.int64(10)])
def test_spherical_factory_creates_outward_unit_sphere(nside):
    body = create_spherical_body(nside)
    vertices = np.unique(
        np.concatenate([facet.vertices for facet in body.facets]), axis=0
    )
    centroids = np.array([
        facet.vertices.mean(axis=0) for facet in body.facets
    ])

    assert body.rotation_period == 100.0
    assert body.material.thermal_inertia == 100.0
    assert vertices.shape == (2 * nside + 1, 3)
    assert len(body.facets) == 4 * nside - 2
    assert_allclose(np.linalg.norm(vertices, axis=1), 1.0)
    assert np.all(np.sum(body.normals(0.0) * centroids, axis=1) > 0.0)


@pytest.mark.parametrize(
    'matrix',
    [
        np.diag([2.0, 3.0, 4.0]),
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float),
        np.array([[2, 0.5, 0], [0, 3, 0.2], [0, 0, -4]], dtype=float),
    ],
    ids=['scale', 'rotation', 'shear-and-reflection'],
)
def test_spherical_factory_preserves_transform_and_outward_normals(
    matrix,
):
    reference = create_spherical_body(10)
    matrix = matrix.copy()
    inverse = np.linalg.inv(matrix)
    volume_scale = abs(np.linalg.det(matrix))
    body = create_spherical_body(10, 250.0, 3600.0, matrix)
    matrix[:] = 0.0
    vertices = np.unique(
        np.concatenate([facet.vertices for facet in body.facets]), axis=0
    )
    centroids = np.array([
        facet.vertices.mean(axis=0) for facet in body.facets
    ])
    heights = np.sum(body.normals(0.0) * centroids, axis=1)
    reference_centroids = np.array([
        facet.vertices.mean(axis=0) for facet in reference.facets
    ])
    reference_heights = np.sum(
        reference.normals(0.0) * reference_centroids, axis=1
    )

    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(np.linalg.norm(vertices @ inverse.T, axis=1), 1.0)
    assert np.all(heights > 0.0)
    assert body.areas @ heights / 3.0 == pytest.approx(
        volume_scale * (reference.areas @ reference_heights / 3.0)
    )


@pytest.mark.parametrize('nside', [0, 1])
def test_spherical_factory_rejects_insufficient_points(nside):
    with pytest.raises(ValueError, match='nside'):
        create_spherical_body(nside)


@pytest.mark.parametrize(
    'matrix',
    [np.eye(2), np.full((3, 3), np.nan), np.diag([1.0, 1.0, 0.0])],
)
def test_spherical_factory_rejects_invalid_transform(matrix):
    with pytest.raises(ValueError):
        create_spherical_body(10, transform_matrix=matrix)


def test_random_convex_factory_creates_closed_outward_convex_body():
    body = create_random_convex_body(n_points=64)
    triangles = body.vertices()
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    normals = body.normals()
    distances = np.sum(
        (vertices[np.newaxis, ...] - triangles[..., 0, np.newaxis, :])
        * normals[..., np.newaxis, :],
        axis=-1,
    )
    edges = Counter()
    for triangle in triangles:
        indices = [tuple(vertex) for vertex in triangle]
        edges.update(zip(indices, indices[1:] + indices[:1]))

    assert len(body.facets) >= 4
    assert np.all(body.areas > 0.0)
    assert np.all(distances <= 1e-12)
    assert all(
        count == 1 and edges[v, u] == 1 for (u, v), count in edges.items()
    )


def test_random_convex_factory_is_reproducible_with_seed():
    first = create_random_convex_body(n_points=64, random_seed=9)
    repeated = create_random_convex_body(n_points=64, random_seed=9)
    different = create_random_convex_body(n_points=64, random_seed=10)

    assert_array_equal(first.vertices(), repeated.vertices())
    assert not np.array_equal(first.vertices(), different.vertices())


def test_random_convex_factory_preserves_transform_and_body_parameters():
    reference = create_random_convex_body(n_points=64, random_seed=9)
    matrix = np.array([[2.0, 0.5, 0.0], [0.0, 3.0, 0.2], [0.0, 0.0, 4.0]])
    expected_vertices = reference.vertices() @ matrix.T
    body = create_random_convex_body(
        250.0, 3600.0, matrix, n_points=64, random_seed=9
    )
    matrix[:] = 0.0

    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(body.vertices(), expected_vertices)
