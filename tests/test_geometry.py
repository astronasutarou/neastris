"""Checks for sphere lattices, tessellation, and equal-area triangles."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Facet
from astris.geometry import (
    _equal_area_subtriangles,
    fibonacci_sphere,
    tessellation,
)


@pytest.mark.parametrize('n_side', [0, 1, np.int64(2), 100])
def test_fibonacci_sphere_unit_vectors(n_side):
    points = fibonacci_sphere(n_side)

    assert points.shape == (2 * n_side + 1, 3)
    assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-15)
    assert_array_equal(points[n_side], [1, 0, 0])
    assert np.all(np.diff(points[:, 2]) > 0.0)


def test_fibonacci_sphere_covers_both_polar_regions():
    points = fibonacci_sphere(100)

    assert points[:, 2].min() < -0.99
    assert points[:, 2].max() > 0.99
    assert np.all(np.abs(points[:, 2]) < 1.0)
    # Uniform heights sample equal-area horizontal bands on the sphere.
    assert_allclose(np.diff(points[:, 2]), 2.0 / points.shape[0])


@pytest.mark.parametrize('n_side', [True, np.bool_(True), 2.5, '3'])
def test_fibonacci_sphere_rejects_noninteger_counts(n_side):
    with pytest.raises(TypeError, match='n_side'):
        fibonacci_sphere(n_side)


def test_fibonacci_sphere_rejects_negative_count():
    with pytest.raises(ValueError, match='n_side'):
        fibonacci_sphere(-1)


@pytest.mark.parametrize('n_side', [2, 10, 100])
def test_tessellation_closes_sphere_with_outward_facets(n_side):
    points = fibonacci_sphere(n_side)
    original = points.copy()
    triangles = tessellation(points)

    assert isinstance(triangles, list)
    assert len(triangles) == 2 * points.shape[0] - 4
    point_indices = {tuple(point): i for i, point in enumerate(points)}
    edges = Counter()
    used_vertices = set()
    for triangle in triangles:
        facet = Facet(triangle)
        assert facet.normal @ triangle.mean(axis=0) > 0.0
        indices = [point_indices[tuple(vertex)] for vertex in triangle]
        used_vertices.update(indices)
        edges.update(zip(indices, indices[1:] + indices[:1]))

    assert used_vertices == set(range(points.shape[0]))
    # Every edge has one face on each side, with opposite winding.
    assert all(
        count == 1 and edges[v, u] == 1 for (u, v), count in edges.items()
    )
    assert_array_equal(points, original)
    points[:] = 0.0
    assert_allclose(np.linalg.norm(triangles, axis=2), 1.0, atol=1e-15)


def test_tessellation_preserves_translated_scaled_octahedron():
    center = np.array([10.0, -3.0, 4.0])
    points = center + 2.0 * np.vstack((np.eye(3), -np.eye(3)))
    triangles = tessellation(points)
    facets = [Facet(triangle) for triangle in triangles]

    assert len(facets) == 8
    distances = np.array([
        facet.normal @ (facet.vertices.mean(axis=0) - center)
        for facet in facets
    ])
    assert np.all(distances > 0.0)
    assert sum(facet.area for facet in facets) == pytest.approx(
        16 * np.sqrt(3)
    )
    volume = sum(
        facet.area * distance / 3 for facet, distance in zip(facets, distances)
    )
    assert volume == pytest.approx(32.0 / 3.0)


@pytest.mark.parametrize(
    'points',
    [
        [],
        [1, 0, 0],
        np.zeros((4, 2)),
        np.zeros((4, 4)),
        fibonacci_sphere(1),
        np.full((4, 3), np.nan),
        np.full((4, 3), np.inf),
        np.zeros((4, 3)),
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
    ],
)
def test_tessellation_rejects_invalid_or_degenerate_points(points):
    with pytest.raises(ValueError, match='points'):
        tessellation(points)


@pytest.mark.parametrize('n', [1, 2, 8])
def test_raycaster_subtriangles_form_equal_area_lattice(n):
    triangles = _equal_area_subtriangles(n)
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    areas = np.linalg.norm(cross, axis=1) / 2.0

    assert triangles.shape == (n**2, 3, 3)
    assert np.all(triangles >= 0.0)
    assert_allclose(triangles.sum(axis=2), 1.0)
    assert_allclose(triangles * n, np.rint(triangles * n))
    assert_allclose(areas, np.full(n**2, np.sqrt(3.0) / (2.0 * n**2)))
    assert np.all(cross > 0.0)


@pytest.mark.parametrize('n', [0, -1])
def test_subtriangles_reject_nonpositive_edge_divisions(n):
    with pytest.raises(ValueError, match='positive'):
        _equal_area_subtriangles(n)
