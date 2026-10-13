"""Checks for oriented facet geometry and invalid surface inputs."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Facet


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
