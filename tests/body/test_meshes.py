"""Checks for built-in closed meshes, orientation, and volume."""

from collections import Counter
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.body import (
    create_binary_body,
    create_concave_body,
    create_pyramid_body,
    create_random_convex_body,
    create_spherical_body,
)
from neastris.geometry import random_convex_shape


def _assert_closed_surface(triangles, expected_edge_count=None):
    """Check that each directed mesh edge has exactly one reverse edge."""

    edges = Counter()
    for triangle in triangles:
        points = [tuple(vertex) for vertex in triangle]
        edges.update(zip(points, points[1:] + points[:1]))
    if expected_edge_count is not None:
        assert len(edges) == expected_edge_count
    assert all(
        count == 1 and edges[v, u] == 1 for (u, v), count in edges.items()
    )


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
    assert len(body.facets) == 4
    assert vertices.shape == (4, 3)
    assert_allclose(vertices.mean(axis=0), 0.0, atol=1e-15)
    assert_allclose(np.linalg.norm(vertices, axis=1), 1.0)
    assert np.any(np.all(vertices == [0, 0, 1], axis=1))
    assert_allclose(lengths, np.sqrt(8.0 / 3.0))
    assert_allclose(body.areas, np.full(4, 2.0 / np.sqrt(3.0)))
    assert_allclose(np.sum(body.normals(0.0) * centroids, axis=1), 1.0 / 3.0)
    _assert_closed_surface(body.vertices(), expected_edge_count=12)


def test_concave_factory_creates_closed_indented_square_pyramid():
    body = create_concave_body()
    triangles = body.vertices()
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    base = vertices[vertices[:, 0] == 2.0 / 3.0]
    normals = body.normals()
    centroids = triangles.mean(axis=1)
    assert triangles.shape == (8, 3, 3)
    assert vertices.shape == (6, 3)
    assert np.any(np.all(vertices == [-4.0 / 3.0, 0.0, 0.0], axis=1))
    assert_array_equal(base[:, 1:], [[-1, -1], [-1, 1], [1, -1], [1, 1]])
    assert_array_equal(triangles[4:, 0], np.zeros((4, 3)))
    outer_height = vertices[:, 0].max() - vertices[:, 0].min()
    cavity_depth = base[0, 0]
    assert cavity_depth / outer_height == pytest.approx(1.0 / 3.0)
    assert np.all(body.areas > 0.0)
    assert np.all(normals[:4, 0] < 0.0)
    assert np.all(normals[4:, 0] > 0.0)
    _assert_closed_surface(triangles, expected_edge_count=24)
    assert body.areas @ np.sum(
        normals * centroids, axis=1
    ) / 3 == pytest.approx(16.0 / 9.0)
    # A concave surface has vertices outside some outward facet half-spaces.
    distances = np.sum(
        (vertices[np.newaxis, ...] - triangles[..., 0, np.newaxis, :])
        * normals[..., np.newaxis, :],
        axis=-1,
    )
    assert np.any(distances > 1e-12)


@pytest.mark.parametrize('nside', [2, np.int64(10)])
def test_spherical_factory_creates_outward_unit_sphere(nside):
    body = create_spherical_body(nside)
    vertices = np.unique(
        np.concatenate([facet.vertices for facet in body.facets]), axis=0
    )
    centroids = np.array([
        facet.vertices.mean(axis=0) for facet in body.facets
    ])

    assert vertices.shape == (2 * nside + 1, 3)
    assert len(body.facets) == 4 * nside - 2
    assert_allclose(np.linalg.norm(vertices, axis=1), 1.0)
    assert np.all(np.sum(body.normals(0.0) * centroids, axis=1) > 0.0)


@pytest.mark.parametrize(
    'factory',
    [create_spherical_body, create_binary_body],
)
@pytest.mark.parametrize('nside', [0, 1])
def test_sphere_based_factories_reject_insufficient_points(factory, nside):
    with pytest.raises(ValueError, match='nside'):
        factory(nside)


@pytest.mark.parametrize('nside', [2, np.int64(10)])
def test_binary_factory_creates_two_separate_outward_spheres(nside):
    body = create_binary_body(nside)
    triangles = body.vertices()
    normals = body.normals()
    facet_count = 4 * nside - 2

    assert triangles.shape == (2 * facet_count, 3, 3)
    for index, (center, radius) in enumerate([
        ([-0.4, 0.0, 0.0], 1.0),
        ([1.6, 0.0, 0.0], 0.5),
    ]):
        component = slice(index * facet_count, (index + 1) * facet_count)
        surface = triangles[component]
        vertices = np.unique(surface.reshape(-1, 3), axis=0)
        assert vertices.shape == (2 * nside + 1, 3)
        assert_allclose(np.linalg.norm(vertices - center, axis=1), radius)
        assert np.all(
            np.sum(
                normals[component] * (surface.mean(axis=1) - center), axis=1
            )
            > 0.0
        )
        _assert_closed_surface(surface)
    assert body.areas[:facet_count].sum() == pytest.approx(
        4 * body.areas[facet_count:].sum()
    )


@pytest.mark.parametrize('n_samples', [4, 64])
def test_random_convex_factory_creates_closed_outward_convex_body(n_samples):
    body = create_random_convex_body(n_samples=n_samples)
    triangles = body.vertices()
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    normals = body.normals()
    distances = np.sum(
        (vertices[np.newaxis, ...] - triangles[..., 0, np.newaxis, :])
        * normals[..., np.newaxis, :],
        axis=-1,
    )
    assert len(body.facets) >= 4
    assert np.all(body.areas > 0.0)
    assert np.all(distances <= 1e-12)
    assert_allclose(triangles.mean(axis=1).mean(axis=0), 0.0, atol=1e-15)
    _assert_closed_surface(triangles)


def test_random_convex_factory_is_reproducible_with_seed():
    first = create_random_convex_body(n_samples=64, random_seed=9)
    repeated = create_random_convex_body(n_samples=64, random_seed=9)
    different = create_random_convex_body(n_samples=64, random_seed=10)

    assert_array_equal(first.vertices(), repeated.vertices())
    assert not np.array_equal(first.vertices(), different.vertices())


def test_random_convex_factory_preserves_transform_and_body_parameters():
    reference = random_convex_shape(n_samples=64, random_seed=9, sigma=0.15)
    matrix = np.array([[2.0, 0.5, 0.0], [0.0, 3.0, 0.2], [0.0, 0.0, 4.0]])
    expected_vertices = reference @ matrix.T
    body = create_random_convex_body(
        250.0,
        3600.0,
        n_samples=64,
        random_seed=9,
        sigma=0.15,
        transform_matrix=matrix,
    )
    matrix[:] = 0.0

    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(body.vertices(), expected_vertices)


@pytest.mark.parametrize('n_divide', [2, np.int64(3)])
def test_random_convex_factory_subdivision_preserves_transformed_surface(
    n_divide,
):
    factory = partial(
        create_random_convex_body,
        180.0,
        720.0,
        n_samples=12,
        random_seed=17,
        sigma=0.12,
        transform_matrix=np.array([
            [2.0, 0.5, 0.0], [0.0, 3.0, 0.2], [0.0, 0.0, 4.0],
        ]),
    )
    reference = factory(n_divide=1)
    subdivided = factory(n_divide=n_divide)
    children_per_parent = n_divide**2

    assert len(subdivided.facets) == (
        len(reference.facets) * children_per_parent
    )
    assert_allclose(
        subdivided.areas.reshape(-1, children_per_parent).sum(axis=1),
        reference.areas,
    )
    assert_allclose(
        subdivided.normals(),
        np.repeat(reference.normals(), children_per_parent, axis=0),
        atol=1e-14,
    )
    child_centroids = subdivided.vertices().mean(axis=1).reshape(
        -1, children_per_parent, 3,
    )
    assert_allclose(
        child_centroids.mean(axis=1), reference.vertices().mean(axis=1),
        atol=1e-15,
    )
    assert subdivided.material.thermal_inertia == 180.0
    assert subdivided.rotation_period == 720.0


@pytest.mark.parametrize(
    ('factory', 'reference_volume'),
    [
        pytest.param(
            create_pyramid_body,
            8.0 / (9.0 * np.sqrt(3.0)),
            id='pyramid',
        ),
        pytest.param(create_concave_body, 16.0 / 9.0, id='concave'),
        pytest.param(partial(create_spherical_body, 10), None, id='spherical'),
        pytest.param(partial(create_binary_body, 10), None, id='binary'),
    ],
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
def test_closed_mesh_transform_preserves_geometry_and_volume(
    factory,
    reference_volume,
    matrix,
):
    reference = factory()
    matrix = matrix.copy()
    inverse = np.linalg.inv(matrix)
    determinant = np.linalg.det(matrix)
    expected_triangles = reference.vertices() @ matrix.T
    expected_vertices = np.unique(expected_triangles.reshape(-1, 3), axis=0)
    expected_normals = reference.normals() @ inverse
    expected_normals /= np.linalg.norm(expected_normals, axis=1, keepdims=True)
    if reference_volume is None:
        reference_volume = (
            reference.areas
            @ np.sum(
                reference.normals() * reference.vertices().mean(axis=1), axis=1
            )
            / 3.0
        )
    body = factory(250.0, 3600.0, transform_matrix=matrix)
    matrix[:] = 0.0
    triangles = body.vertices()
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    normals = body.normals()
    heights = np.sum(normals * triangles.mean(axis=1), axis=1)

    assert len(body.facets) == len(reference.facets)
    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    assert_allclose(vertices, expected_vertices)
    # Convex-hull triangulation can change facet order after transformation.
    assert_allclose((normals @ expected_normals.T).max(axis=1), 1.0)
    assert body.areas @ heights / 3.0 == pytest.approx(
        abs(determinant) * reference_volume
    )
    if factory is create_concave_body:
        if determinant < 0.0:
            expected_triangles = expected_triangles[:, ::-1, :]
        assert_allclose(triangles, expected_triangles)
        assert_allclose(normals, expected_normals)
    elif factory is create_pyramid_body:
        assert np.all(heights > 0.0)
        assert_allclose(vertices.mean(axis=0), 0.0, atol=1e-15)
    elif factory.func is create_spherical_body:
        assert np.all(heights > 0.0)
        assert_allclose(np.linalg.norm(vertices @ inverse.T, axis=1), 1.0)
