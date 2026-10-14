"""Checks for reference shapes and convex-hull tessellation."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Facet
from neastris.geometry import (
    fibonacci_sphere,
    random_convex_shape,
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

    assert isinstance(triangles, np.ndarray)
    assert triangles.shape == (2 * points.shape[0] - 4, 3, 3)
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


def test_random_convex_shape_samples_uniform_directions_and_normal_radii(
    monkeypatch,
):
    sigma = 0.1

    def check_samples(points):
        assert points.shape == (50000, 3)
        radii = np.linalg.norm(points, axis=1)
        directions = points / radii[..., np.newaxis]
        assert radii.mean() == pytest.approx(1.0, abs=0.001)
        assert radii.std() == pytest.approx(sigma, abs=0.001)
        assert_allclose(directions.mean(axis=0), 0.0, atol=0.01)
        assert_allclose((directions**2).mean(axis=0), 1.0 / 3.0, atol=0.006)
        return tessellation(points[:64])

    monkeypatch.setattr('neastris.geometry.shape.tessellation', check_samples)

    triangles = random_convex_shape(
        n_samples=50000,
        random_seed=0,
        sigma=sigma,
    )

    assert_allclose(triangles.mean(axis=1).mean(axis=0), 0.0, atol=1e-15)


def test_random_convex_shape_zero_sigma_preserves_unit_sphere_radius():
    triangles = random_convex_shape(n_samples=np.int64(64), sigma=0.0)
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    # Recover the sphere center after the facet-based translation.
    coefficients, *_ = np.linalg.lstsq(
        np.column_stack((2.0 * vertices, np.ones(vertices.shape[0]))),
        np.sum(vertices**2, axis=1),
        rcond=None,
    )

    assert vertices.shape == (64, 3)
    assert_allclose(np.linalg.norm(vertices - coefficients[:3], axis=1), 1.0)


@pytest.mark.parametrize('n_samples', [-1, 0, 3])
def test_random_convex_shape_rejects_insufficient_samples(n_samples):
    with pytest.raises(ValueError, match='n_samples'):
        random_convex_shape(n_samples=n_samples)


@pytest.mark.parametrize('n_samples', [True, 4.5, '4'])
def test_random_convex_shape_rejects_noninteger_counts(n_samples):
    with pytest.raises(TypeError, match='n_samples'):
        random_convex_shape(n_samples=n_samples)


@pytest.mark.parametrize('sigma', [-0.1, np.nan, np.inf, [0.05]])
def test_random_convex_shape_rejects_invalid_sigma(sigma):
    with pytest.raises(ValueError, match='sigma'):
        random_convex_shape(n_samples=64, sigma=sigma)
