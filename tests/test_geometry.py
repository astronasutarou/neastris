"""Checks for sphere coverage, facet sampling, and mesh visibility."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Facet, Material, ConvexScene
from astris.body import create_pyramid_body
from astris.geometry import (
    Raycaster,
    _equal_area_subtriangles,
    fibonacci_sphere,
    observer_direction,
    sun_direction,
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
def test_sun_direction_matches_scene_incidence(axis_facets, phase, pole):
    body = Body(axis_facets, Material(100.0), rotation_period=13.0)
    scene = ConvexScene(body, 1.0, pole=pole)
    times = phase / body.angular_frequency
    expected = np.array([
        scene.normals(time) @ scene.sun_direction for time in times
    ]).reshape(phase.size, len(body.facets))

    direction = sun_direction(phase, pole)

    assert direction.shape == (phase.size, 3)
    assert_allclose(
        np.linalg.norm(direction, axis=1), np.ones(phase.size), atol=1e-15
    )
    assert_allclose(
        direction @ body.normals(0.0).T,
        expected,
        atol=1e-15,
    )


def test_sun_direction_rotates_opposite_to_model_spin():
    assert_allclose(
        sun_direction(np.array([np.pi / 2]), (0.0, np.pi / 2)),
        [[0.0, -1.0, 0.0]],
        atol=1e-15,
    )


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
    [(0.0, np.pi / 2), (0.0, 0.0), (0.0, -np.pi / 2), (0.4, -0.3)],
)
@pytest.mark.parametrize('phase_angle', [-np.pi, -np.pi / 2, 0.0, 0.7])
def test_observer_direction_matches_scene_incidence(
    axis_facets, phase, pole, phase_angle
):
    body = Body(axis_facets, Material(100.0), rotation_period=13.0)
    scene = ConvexScene(body, 1.0, phase_angle=phase_angle, pole=pole)
    times = phase / body.angular_frequency
    expected = np.array([
        scene.normals(time) @ scene.observer_direction for time in times
    ]).reshape(phase.size, len(body.facets))

    direction = observer_direction(phase, pole, phase_angle)

    assert direction.shape == (phase.size, 3)
    assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-15)
    assert_allclose(direction @ body.normals(0.0).T, expected, atol=1e-15)


def test_observer_direction_rotates_opposite_to_model_spin():
    phase = np.array([0.0, np.pi / 2, np.pi])
    assert_allclose(
        observer_direction(phase, (0.0, np.pi / 2), np.pi / 2),
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        atol=1e-15,
    )


@pytest.mark.parametrize(
    'phase_angle', [np.nan, np.inf, -np.inf, np.pi + 0.1, -np.pi - 0.1]
)
def test_observer_direction_rejects_invalid_phase_angle(phase_angle):
    with pytest.raises(ValueError, match='phase_angle'):
        observer_direction(np.array([0.0]), (0.0, np.pi / 2), phase_angle)


@pytest.mark.parametrize(
    'direction_function',
    [sun_direction, lambda phase, pole: observer_direction(phase, pole, 0.7)],
    ids=['sun', 'observer'],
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
def test_model_direction_rejects_invalid_phase(direction_function, phase):
    with pytest.raises(ValueError, match='phase'):
        direction_function(phase, (0.0, np.pi / 2))


@pytest.mark.parametrize(
    'direction_function',
    [sun_direction, lambda phase, pole: observer_direction(phase, pole, 0.7)],
    ids=['sun', 'observer'],
)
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
def test_model_direction_rejects_invalid_pole(direction_function, pole):
    with pytest.raises(ValueError, match='pole'):
        direction_function(np.array([0.0]), pole)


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


@pytest.mark.parametrize('facet_count', [1, 2])
def test_raycaster_samples_cover_facet_interior(facet_count):
    triangle = np.array([[0, 0, 2], [6, 0, 2], [0, 6, 2]])
    transform = np.array([[2, 1, 0], [0, 3, 1], [1, 0, 2]])
    translation = np.array([5, -3, 7])
    vertices = np.array([
        triangle,
        triangle @ transform.T + translation,
    ])[:facet_count]
    original = vertices.copy()
    caster = Raycaster(vertices)
    points = caster.samples[0]

    assert caster.samples.shape == (facet_count, 64, 3)
    assert np.unique(points, axis=0).shape[0] == 64
    assert np.all(points[:, :2] > 0.0)
    assert np.all(points[:, 0] + points[:, 1] < 6.0)
    assert_allclose(points[:, 2], 2.0)
    assert_allclose(points.mean(axis=0), [2.0, 2.0, 2.0])
    if facet_count == 2:
        assert_allclose(caster.samples[1], points @ transform.T + translation)
    assert_array_equal(vertices, original)


@pytest.mark.parametrize('pole', [(0.0, np.pi / 2), (0.4, 0.6)])
@pytest.mark.parametrize('offset', [1e-6, 0.01])
def test_raycaster_convex_facets_have_binary_visibility(pole, offset):
    body = create_pyramid_body()
    scene = ConvexScene(body, 1.0, pole=pole)
    caster = Raycaster(body.vertices())
    phases = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    times = phases / body.angular_frequency
    mu = np.column_stack([
        scene.normals(time) @ scene.sun_direction for time in times
    ])

    visibility = caster.evaluate(pole, n_sampling=phases.size, offset=offset)

    assert visibility.shape == mu.shape
    # Avoid tangent rays, whose boundary contact needs a separate convention.
    non_tangent = np.abs(mu) > 0.1
    assert np.any(mu[non_tangent] > 0.0)
    assert np.any(mu[non_tangent] < 0.0)
    assert_array_equal(visibility[non_tangent], (mu > 0.0)[non_tangent])


@pytest.fixture
def partially_visible_caster():
    """Parallel triangles with 3/4 of the rear triangle visible toward +x."""

    vertices = np.array([
        [[0, 0, 0], [0, 6, 0], [0, 0, 6]],
        [[1, 3, 0], [1, 6, 0], [1, 3, 3]],
    ])
    return Raycaster(vertices)


@pytest.mark.parametrize(
    ('direction', 'expected'),
    [([1.0, 0.0, 0.0], [0.75, 1.0]), ([-1.0, 0.0, 0.0], [1.0, 0.0])],
)
def test_raycaster_parallel_rays_measure_partial_visibility(
    partially_visible_caster, direction, expected
):
    visibility = partially_visible_caster._eval(np.array(direction))

    assert visibility.shape == (2,)
    assert_array_equal(visibility, expected)


@pytest.mark.parametrize(
    ('direction_scale', 'offset', 'expected'),
    [(1.0, 0.75, 0.75), (1.0, 1.5, 1.0), (2.0, 0.375, 0.75), (2.0, 0.75, 1.0)],
)
def test_raycaster_offset_excludes_hits_below_ray_parameter(
    partially_visible_caster, direction_scale, offset, expected
):
    # The triangles are one coordinate unit apart along x.
    visibility = partially_visible_caster._eval(
        np.array([direction_scale, 0.0, 0.0]), offset=offset
    )

    assert_array_equal(visibility, [expected, 1.0])


@pytest.mark.parametrize('batch_size', [1, 2, np.int64(65536)])
def test_raycaster_facet_visibility_only_counts_between_centroids(batch_size):
    triangle = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    vertices = np.array([triangle + [x, 0, 0] for x in (0, 1, 2)])
    caster = Raycaster(vertices)

    visibility = caster.facet_visibility(batch_size=batch_size)

    # Adjacent facets are visible; the middle facet blocks the outer pair.
    # The facet beyond each adjacent pair's endpoint does not block it.
    expected = np.array([
        [False, True, False],
        [True, False, True],
        [False, True, False],
    ])
    assert visibility.dtype == np.bool_
    assert_array_equal(visibility, expected)


def test_raycaster_facet_visibility_uses_only_the_centroid_path():
    triangle = np.array([[0, 0, 0], [0, 6, 0], [0, 0, 6]])
    blocker = np.array([[1, 3, 0], [1, 6, 0], [1, 3, 3]])
    caster = Raycaster(np.array([triangle, triangle + [2, 0, 0], blocker]))

    visibility = caster.facet_visibility()

    # The blocker covers part of the outer facets but misses their centroids.
    assert_array_equal(visibility, ~np.eye(3, dtype=bool))


@pytest.mark.parametrize('scale', [1e-4, 1.0, 1e4])
def test_raycaster_facet_visibility_preserves_transformed_geometry(scale):
    triangle = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    vertices = np.array([triangle + [x, 0, 0] for x in (0, 1, 2)])
    c, s = np.cos(0.7), np.sin(0.7)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    transformed = scale * (vertices @ rotation.T + [5, -3, 7])

    visibility = Raycaster(transformed).facet_visibility()

    assert_array_equal(
        visibility,
        [[False, True, False], [True, False, True], [False, True, False]],
    )


@pytest.mark.parametrize('facet_count', [1, 2])
def test_raycaster_facet_visibility_excludes_coincident_centroids(facet_count):
    triangle = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    caster = Raycaster(np.array([triangle, triangle[::-1]])[:facet_count])

    visibility = caster.facet_visibility()

    assert_array_equal(visibility, np.zeros((facet_count, facet_count), bool))


@pytest.mark.parametrize('margin', [0.0, -1e-6, 0.5, np.inf, np.nan])
def test_raycaster_facet_visibility_rejects_invalid_margin(margin):
    caster = Raycaster(np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 1]]]))
    with pytest.raises(ValueError, match='margin'):
        caster.facet_visibility(margin=margin)


@pytest.mark.parametrize(
    ('batch_size', 'error'),
    [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_raycaster_facet_visibility_rejects_invalid_batch_size(
    batch_size, error
):
    caster = Raycaster(np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 1]]]))
    with pytest.raises(error, match='batch_size'):
        caster.facet_visibility(batch_size=batch_size)
