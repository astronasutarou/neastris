"""Checks for projected areas at multiple observation times."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astris import Body, Facet, Material, Scene


@pytest.mark.parametrize('face_count', [1, 2])
@pytest.mark.parametrize('time_count', [0, 1, 4])
def test_projected_area_keeps_face_and_time_axes(face_count, time_count):
    # Initial normals point along +x and +y, with areas 1 and 3.
    faces = [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
    ]
    body = Body(
        faces[:face_count],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=4.0,
    )
    scene = Scene(body, distance=1.0, phase_angle=0.0)
    times = np.arange(time_count, dtype=float)

    actual = scene.projected_area(times)
    expected = np.array([[1, 0, -1, 0], [0, -3, 0, 3]])[
        :face_count, :time_count
    ]

    assert actual.shape == (face_count, time_count)
    assert_allclose(actual, expected, atol=1e-15)
