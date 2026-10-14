"""Checks for signed relative azimuths in facet tangent planes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, Facet, LambertMaterial, Scene


@pytest.fixture
def axial_body(axis_facets):
    """A pair of facets with opposite normals along the spin axis."""

    facet = axis_facets[2]
    return Body(
        [facet, Facet(facet.vertices[::-1])], LambertMaterial(100.0), 4.0
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'phase_angle', [-np.pi, -np.pi / 2, -0.4, 0.0, 0.4, np.pi / 2, np.pi]
)
def test_relative_azimuth_follows_normal_orientation(
    axial_body,
    scene_type,
    phase_angle,
):
    scene = scene_type(axial_body, 1.0, phase_angle, expansion_order=0)
    times = np.array([0.0, 0.37, 100.0])

    actual = scene.relative_azimuth(times)

    assert actual.shape == (2, times.size)
    assert_allclose(
        actual,
        np.broadcast_to([[phase_angle], [-phase_angle]], actual.shape),
        atol=1e-15,
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('phase_angle', [-0.8, 0.8])
def test_relative_azimuth_matches_tangent_plane_geometry(
    axis_facets,
    scene_type,
    phase_angle,
):
    scene = scene_type(
        Body(axis_facets, LambertMaterial(100.0), 4.0),
        1.0,
        phase_angle,
        pole=(0.4, 0.6),
        expansion_order=0,
    )
    times = np.array([-0.7, 0.2, 1.9, 4.3, 0.2])
    expected = []
    for time in times:
        normal = scene.normals(time)
        sun = scene.sun_direction
        observer = scene.observer_direction
        tangent_sun = sun - (normal @ sun)[..., np.newaxis] * normal
        tangent_observer = (
            observer - (normal @ observer)[..., np.newaxis] * normal
        )
        expected.append(
            np.arctan2(
                np.sum(
                    normal * np.cross(tangent_sun, tangent_observer), axis=1
                ),
                np.sum(tangent_sun * tangent_observer, axis=1),
            )
        )

    actual = scene.relative_azimuth(times)

    assert_allclose(actual, np.column_stack(expected), atol=1e-14)
    assert np.all(np.abs(actual) <= np.pi)


@pytest.mark.parametrize('longitude', [0.0, np.pi, 0.7, 0.7 + np.pi])
def test_relative_azimuth_is_zero_for_parallel_directions(
    axial_body,
    longitude,
):
    scene = ConvexScene(
        axial_body,
        1.0,
        0.7,
        pole=(longitude, 0.0),
        expansion_order=0,
    )

    actual = scene.relative_azimuth([0.0, 0.3, 1.8])

    assert_array_equal(actual, np.zeros((2, 3)))


@pytest.mark.parametrize('longitude', [0.0, 0.7])
@pytest.mark.parametrize('latitude', [-1e-10, 1e-10])
def test_relative_azimuth_resolves_nearly_parallel_directions(
    axial_body,
    longitude,
    latitude,
):
    scene = ConvexScene(
        axial_body,
        1.0,
        0.7,
        pole=(longitude, latitude),
        expansion_order=0,
    )

    actual = scene.relative_azimuth(0.0)
    expected = np.arctan2(
        np.sin(0.7) * np.sin(latitude),
        np.cos(0.7) * np.sin(latitude) ** 2,
    )

    assert_allclose(actual[:, 0], [expected, -expected], atol=1e-14)
    assert np.all(np.abs(actual) > 1.5)


@pytest.mark.parametrize(
    'times', [0.0, np.float64(0.7), np.array(-1.0), np.array([]), [-0.2, 0.4]]
)
def test_relative_azimuth_preserves_facet_and_time_axes(axis_facets, times):
    scene = ConvexScene(
        Body(axis_facets[2:], LambertMaterial(100.0), 4.0),
        1.0,
        0.7,
        expansion_order=0,
    )

    actual = scene.relative_azimuth(times)

    assert actual.shape == (1, np.size(times))
    assert_allclose(actual, np.full(actual.shape, 0.7), atol=1e-15)


@pytest.mark.parametrize('times', [np.nan, np.inf, -np.inf, [[0.0, 1.0]]])
def test_relative_azimuth_rejects_invalid_times(axial_body, times):
    scene = ConvexScene(axial_body, 1.0, expansion_order=0)

    with pytest.raises(ValueError, match='t must'):
        scene.relative_azimuth(times)
