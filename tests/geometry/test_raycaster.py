"""Checks for facet samples, directional visibility, and centroid paths."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import ConvexScene
from neastris.body import create_pyramid_body
from neastris.geometry import Raycaster
from neastris.geometry.raycaster import _equal_area_subtriangles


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
