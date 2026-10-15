"""Checks for observer-projected facet areas."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial


pytestmark = pytest.mark.usefixtures(
    'crater_coefficients',
)


@pytest.mark.parametrize('facet_count', [1, 2])
@pytest.mark.parametrize('time_count', [0, 1, 4])
def test_projected_area_keeps_facet_and_time_axes(
    unequal_area_facets,
    facet_count,
    time_count,
):
    # Initial normals point along +x and +y, with areas 1 and 3.
    body = Body(
        unequal_area_facets[:facet_count],
        LambertMaterial(100.0),
        rotation_period=4.0,
    )
    scene = ConvexScene(body, distance=1.0, phase_angle=0.0)
    times = np.arange(time_count, dtype=float)

    actual = scene.projected_area(times)
    # Facets pointing away from the observer contribute zero area.
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 3]])[
        :facet_count, :time_count
    ]

    assert actual.shape == (facet_count, time_count)
    assert np.all(actual >= 0.0)
    assert_allclose(actual, expected, atol=1e-15)
