"""Checks for oriented facet geometry and invalid surface inputs."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Facet
from neastris.facet import _equal_area_subtriangles, subdivide_facets


def test_triangle_geometry():
    # A right triangle with perpendicular sides of length 3 and 4.
    facet = Facet([(1, 2, 3), (4, 2, 3), (1, 6, 3)])

    assert facet.area == pytest.approx(6.0)
    assert_array_equal(facet.normal, [0, 0, 1])
    assert_array_equal(facet.vertices, [(1, 2, 3), (4, 2, 3), (1, 6, 3)])


def test_reversing_vertices_reverses_normal():
    facet = Facet([(0, 0, 0), (0, 4, 0), (3, 0, 0)])

    assert facet.area == pytest.approx(6.0)
    assert_array_equal(facet.normal, [0, 0, -1])


def test_triangle_in_oblique_plane():
    # Equilateral triangle of side sqrt(2), in x + y + z = 1.
    facet = Facet([(1, 0, 0), (0, 1, 0), (0, 0, 1)])

    assert facet.area == pytest.approx(np.sqrt(3) / 2)
    assert_allclose(facet.normal, np.full(3, 1 / np.sqrt(3)))


@pytest.mark.parametrize('scale', [1e-100, 1e100])
def test_geometry_with_large_and_small_coordinates(scale):
    facet = Facet([(0, 0, 0), (scale, 0, 0), (0, scale, 0)])

    assert facet.area / (scale**2) == pytest.approx(0.5)
    assert_array_equal(facet.normal, [0, 0, 1])


def test_geometry_is_independent_of_input_mutation():
    vertices = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], dtype=float)
    facet = Facet(vertices)
    vertices[1] = [5, 5, 5]

    assert_array_equal(facet.vertices[1], [1, 0, 0])
    assert facet.area == pytest.approx(0.5)
    with pytest.raises(ValueError):
        facet.vertices[0] = [1, 1, 1]
    with pytest.raises(ValueError):
        facet.normal[0] = 1
    with pytest.raises(FrozenInstanceError):
        facet.normal = np.array([1.0, 0.0, 0.0])
    with pytest.raises(FrozenInstanceError):
        facet.area = 1.0


@pytest.mark.parametrize(
    'vertices',
    [
        [],
        [(0, 0, 0), (1, 0, 0)],
        [(0, 0), (1, 0), (0, 1)],
        [(0, 0, 0), (0, 0, 0), (1, 0, 0)],
        [(0, 0, 0), (1, 1, 1), (2, 2, 2)],
        [(0, 0, 0), (np.nan, 0, 0), (0, 1, 0)],
        [(0, 0, 0), (np.inf, 0, 0), (0, 1, 0)],
        [(0, 0, 0), (1e308, 0, 0), (0, 1e308, 0)],
    ],
)
def test_invalid_vertices_are_rejected(vertices):
    with pytest.raises(ValueError):
        Facet(vertices)


@pytest.mark.parametrize('n', [1, 2, 8])
def test_subtriangles_form_equal_area_lattice(n):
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


@pytest.mark.parametrize('n', [1, 3, np.int64(8)])
@pytest.mark.parametrize('reverse', [False, True])
def test_subdivide_facet_preserves_area_normal_and_centroid(n, reverse):
    vertices = np.array([[1, 2, 3], [4, 2, 4], [1, 6, 5]])
    parent = Facet(vertices[::-1] if reverse else vertices)

    children = subdivide_facets(parent, n)

    assert isinstance(children, list)
    assert len(children) == n**2
    assert_allclose([child.area for child in children], parent.area / n**2)
    assert_allclose(sum(child.area for child in children), parent.area)
    assert_allclose(
        [child.normal for child in children],
        np.tile(parent.normal, (n**2, 1)),
        atol=1e-14,
    )
    assert_allclose(
        np.mean([child.vertices.mean(axis=0) for child in children], axis=0),
        parent.vertices.mean(axis=0),
    )
    if n == 1:
        assert_array_equal(children[0].vertices, parent.vertices)


def test_subdivide_facet_list_keeps_parent_order():
    parents = [
        Facet([[0, 0, 0], [3, 0, 0], [0, 4, 0]]),
        Facet([[10, 0, 1], [10, 0, 4], [10, 2, 1]]),
    ]

    children = subdivide_facets(parents, 2)

    assert len(children) == 8
    for i, parent in enumerate(parents):
        group = children[4 * i:4 * (i + 1)]
        assert_allclose([child.area for child in group], parent.area / 4)
        assert_allclose(
            [child.normal for child in group], np.tile(parent.normal, (4, 1))
        )
        assert_allclose(
            np.mean([child.vertices.mean(axis=0) for child in group], axis=0),
            parent.vertices.mean(axis=0),
        )


def test_subdivide_empty_facet_list():
    assert subdivide_facets([], 3) == []


@pytest.mark.parametrize('n', [1.5, True, np.bool_(True)])
def test_subdivide_facets_rejects_noninteger_divisions(n):
    facet = Facet([[0, 0, 0], [1, 0, 0], [0, 1, 0]])

    with pytest.raises(TypeError, match='integer'):
        subdivide_facets(facet, n)
