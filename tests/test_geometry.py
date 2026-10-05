"""Checks for sphere coverage, facet sampling, and mesh occlusion."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Facet, Material, Scene
from astris.body import create_pyramid_body
from astris.geometry import (
    Raycaster,
    fibonacci_sphere,
    sample_facet_points,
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


@pytest.mark.parametrize('facet_count', [1, 2])
def test_sample_facet_points_covers_boundary_and_interior(facet_count):
    triangle = np.array([[0, 0, 2], [7, 0, 2], [0, 7, 2]])
    expected = np.array([
        [0, 0, 2],
        [1, 0, 2],
        [2, 0, 2],
        [3, 0, 2],
        [4, 0, 2],
        [5, 0, 2],
        [6, 0, 2],
        [7, 0, 2],
        [0, 1, 2],
        [1, 1, 2],
        [2, 1, 2],
        [3, 1, 2],
        [4, 1, 2],
        [5, 1, 2],
        [6, 1, 2],
        [0, 2, 2],
        [1, 2, 2],
        [2, 2, 2],
        [3, 2, 2],
        [4, 2, 2],
        [5, 2, 2],
        [0, 3, 2],
        [1, 3, 2],
        [2, 3, 2],
        [3, 3, 2],
        [4, 3, 2],
        [0, 4, 2],
        [1, 4, 2],
        [2, 4, 2],
        [3, 4, 2],
        [0, 5, 2],
        [1, 5, 2],
        [2, 5, 2],
        [0, 6, 2],
        [1, 6, 2],
        [0, 7, 2],
    ])
    transform = np.array([[2, 1, 0], [0, 3, 1], [1, 0, 2]])
    translation = np.array([5, -3, 7])
    vertices = np.array([
        triangle,
        triangle @ transform.T + translation,
    ])[:facet_count]
    original = vertices.copy()

    points = sample_facet_points(vertices)

    assert points.shape == (facet_count, 36, 3)
    assert_allclose(points[0], expected)
    assert np.unique(points[0], axis=0).shape[0] == 36
    if facet_count == 2:
        assert_allclose(points[1], expected @ transform.T + translation)
    assert_array_equal(vertices, original)


@pytest.mark.parametrize(
    'vertices',
    [
        np.zeros((3, 3)),
        np.zeros((2, 3, 2)),
        np.zeros((2, 4, 3)),
        np.full((1, 3, 3), np.nan),
        np.full((1, 3, 3), np.inf),
    ],
)
def test_sample_facet_points_rejects_invalid_vertices(vertices):
    with pytest.raises(ValueError, match='vertices'):
        sample_facet_points(vertices)


@pytest.mark.parametrize(
    'phase',
    [
        np.array([]),
        np.array([0.73]),
        np.array([0.0, 0.73, -2.1, 2 * np.pi + 0.73]),
    ],
)
@pytest.mark.parametrize(
    'pole',
    [
        (0.0, np.pi / 2),
        (np.pi / 2, np.pi / 2),
        (0.0, 0.0),
        (0.0, -np.pi / 2),
        (0.4, -0.3),
    ],
)
def test_raycaster_sun_direction_matches_scene_incidence(
    axis_facets, phase, pole
):
    body = Body(axis_facets, Material(100.0), rotation_period=13.0)
    scene = Scene(body, 1.0, pole=pole)
    times = phase / body.angular_frequency
    expected = np.array([
        scene.normals(time) @ scene.sun_direction for time in times
    ]).reshape(phase.size, len(body.facets))

    direction = Raycaster.sun_direction(phase, pole)

    assert direction.shape == (phase.size, 3)
    assert_allclose(
        np.linalg.norm(direction, axis=1), np.ones(phase.size), atol=1e-15
    )
    assert_allclose(
        direction @ body.normals(0.0).T,
        expected,
        atol=1e-15,
    )


def test_raycaster_sun_direction_rotates_opposite_to_model_spin():
    assert_allclose(
        Raycaster.sun_direction(np.array([np.pi / 2]), (0.0, np.pi / 2)),
        [[0.0, -1.0, 0.0]],
        atol=1e-15,
    )


@pytest.mark.parametrize(
    'phase',
    [
        np.array([0.0, np.nan]),
        np.array([np.inf]),
        np.array([-np.inf]),
        np.array(0.0),
        np.array([[0.0]]),
    ],
)
def test_raycaster_sun_direction_rejects_invalid_phase(phase):
    with pytest.raises(ValueError, match='phase'):
        Raycaster.sun_direction(phase, (0.0, np.pi / 2))


@pytest.mark.parametrize(
    'pole',
    [
        (0.0,),
        (0.0, 0.0, 0.0),
        [[0.0, 0.0]],
        (np.nan, 0.0),
        (0.0, np.inf),
        (0.0, np.pi),
        (0.0, -np.pi),
    ],
)
def test_raycaster_sun_direction_rejects_invalid_pole(pole):
    with pytest.raises(ValueError, match='pole'):
        Raycaster.sun_direction(np.array([0.0]), pole)


def test_raycaster_samples_cover_facet_interior():
    vertices = np.array([[[0, 0, 2], [6, 0, 2], [0, 6, 2]]])
    caster = Raycaster(vertices)
    points = caster.samples[0]

    assert caster.samples.shape == (1, 36, 3)
    assert np.unique(points, axis=0).shape[0] == 36
    assert np.all(points[:, :2] > 0.0)
    assert np.all(points[:, 0] + points[:, 1] < 6.0)
    assert_allclose(points[:, 2], 2.0)
    assert_allclose(points.mean(axis=0), [2.0, 2.0, 2.0])


@pytest.mark.parametrize('pole', [(0.0, np.pi / 2), (0.4, 0.6)])
@pytest.mark.parametrize('offset', [1e-6, 0.01])
def test_raycaster_convex_facets_have_binary_occlusion(pole, offset):
    body = create_pyramid_body()
    scene = Scene(body, 1.0, pole=pole)
    caster = Raycaster(body.vertices())
    phases = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    times = phases / body.angular_frequency
    mu = np.column_stack([
        scene.normals(time) @ scene.sun_direction for time in times
    ])

    fractions = caster.evaluate(pole, n_sampling=phases.size, offset=offset)

    assert fractions.shape == mu.shape
    # Avoid tangent rays, whose boundary contact needs a separate convention.
    non_tangent = np.abs(mu) > 0.1
    assert np.any(mu[non_tangent] > 0.0)
    assert np.any(mu[non_tangent] < 0.0)
    assert_array_equal(fractions[non_tangent], (mu < 0.0)[non_tangent])


@pytest.fixture
def partially_occluded_caster():
    """Parallel triangles, one covering a quarter of the other's area."""
    vertices = np.array([
        [[0, 0, 0], [0, 6, 0], [0, 0, 6]],
        [[1, 3, 0], [1, 6, 0], [1, 3, 3]],
    ])
    return Raycaster(vertices)


@pytest.mark.parametrize(
    ('direction', 'expected'),
    [([1.0, 0.0, 0.0], [0.25, 0.0]), ([-1.0, 0.0, 0.0], [0.0, 1.0])],
)
def test_raycaster_parallel_rays_measure_partial_occlusion(
    partially_occluded_caster, direction, expected
):
    fractions = partially_occluded_caster._eval(np.array(direction))

    assert fractions.shape == (2,)
    assert_array_equal(fractions, expected)


@pytest.mark.parametrize(
    ('direction_scale', 'offset', 'expected'),
    [(1.0, 0.75, 0.25), (1.0, 1.5, 0.0), (2.0, 0.375, 0.25), (2.0, 0.75, 0.0)],
)
def test_raycaster_offset_excludes_hits_below_ray_parameter(
    partially_occluded_caster, direction_scale, offset, expected
):
    # The triangles are one coordinate unit apart along x.
    fractions = partially_occluded_caster._eval(
        np.array([direction_scale, 0.0, 0.0]), offset=offset
    )

    assert_array_equal(fractions, [expected, 0.0])
