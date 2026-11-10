"""Checks for ecliptic-to-scene observation geometry."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial, coordinate


def _pole_vector(pole):
    """Convert longitude and latitude to a Cartesian unit vector."""

    longitude, latitude = pole
    return np.array([
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ])


@pytest.mark.parametrize('azimuth', [0.0, 0.7, -1.2])
@pytest.mark.parametrize(
    'angle', [-np.pi, -2 * np.pi / 3, -np.pi / 3, 0.0, np.pi / 3, np.pi]
)
def test_ecliptic_to_scene_angles_for_rotated_ecliptic_plane(azimuth, angle):
    sun = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    transverse = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    object_location = -2.7 * sun
    observer_location = object_location + 1.3 * (
        np.cos(angle) * sun + np.sin(angle) * transverse
    )

    phase_angle, pole = coordinate.ecliptic_to_scene_angles(
        observer_location=observer_location,
        object_location=object_location,
        spin_ecliptic=(0.4, -0.2),
    )

    expected_angle = np.pi if angle == -np.pi else angle
    assert_allclose(phase_angle, expected_angle, atol=1e-15)
    assert_allclose(pole, (0.4 - azimuth, -0.2), atol=1e-15)


def test_ecliptic_to_scene_angles_preserve_negative_ecliptic_observer_angle():
    phase_angle, pole = coordinate.ecliptic_to_scene_angles(
        np.array([-1.0, -2.0, 0.0]), np.array([-1.0, 0.0, 0.0]), (0.4, 0.6)
    )

    assert_allclose(phase_angle, -np.pi / 2)
    assert_allclose(pole, (0.4, 0.6))


@pytest.mark.parametrize(
    ('sun', 'observer', 'pole', 'expected_angle'),
    [
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], (np.pi / 2, 0.0), -np.pi / 2),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], (np.pi / 2, 0.0), np.pi / 2),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.0, 0.0), np.pi / 2),
        ([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], (0.0, 0.0), -np.pi / 2),
    ],
)
def test_ecliptic_to_scene_angles_orient_vertical_observing_planes(
    sun, observer, pole, expected_angle
):
    object_location = -np.array(sun)
    observer_location = object_location + np.array(observer)

    phase_angle, scene_pole = coordinate.ecliptic_to_scene_angles(
        observer_location, object_location, pole
    )

    assert_allclose(phase_angle, expected_angle)
    assert_allclose(_pole_vector(scene_pole), [0.0, 0.0, 1.0], atol=1e-15)


@pytest.mark.parametrize(
    ('observer_location', 'object_location'),
    [
        ([-0.2, 0.6, 1.4], [-1.2, -0.3, 0.7]),
        ([3.0, 1.0, -0.5], [0.4, -0.7, 1.8]),
        ([0.2, -0.7, -0.4], [1.0, -1.6, -0.5]),
    ],
)
@pytest.mark.parametrize('pole', [(0.0, np.pi / 2), (0.7, -0.3)])
def test_ecliptic_to_scene_angles_preserve_directional_angles(
    axis_facets, observer_location, object_location, pole
):
    observer_location = np.array(observer_location)
    object_location = np.array(object_location)
    observer_location.setflags(write=False)
    object_location.setflags(write=False)
    phase_angle, scene_pole = coordinate.ecliptic_to_scene_angles(
        observer_location, object_location, pole
    )
    scene = ConvexScene(
        Body(axis_facets, LambertMaterial(100.0), 100.0),
        distance=np.linalg.norm(object_location),
        phase_angle=phase_angle,
        pole=scene_pole,
    )
    sun = -object_location / np.linalg.norm(object_location)
    observer = observer_location - object_location
    observer /= np.linalg.norm(observer)
    normal = np.cross(sun, observer)
    normal /= np.linalg.norm(normal)
    ecliptic_pole = _pole_vector(pole)

    assert -np.pi <= phase_angle <= np.pi
    assert_allclose(np.cos(phase_angle), sun @ observer, atol=1e-15)
    assert_allclose(
        scene.pole_vector @ scene.sun_direction,
        ecliptic_pole @ sun,
        atol=1e-15,
    )
    assert_allclose(
        scene.pole_vector @ scene.observer_direction,
        ecliptic_pole @ observer,
        atol=1e-15,
    )
    assert_allclose(
        np.sign(phase_angle) * scene.pole_vector[2],
        ecliptic_pole @ normal,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ('sun', 'pole'),
    [
        ([1.0, 0.0, 0.0], (0.0, np.pi / 2)),
        ([0.0, 0.0, 1.0], (0.0, 0.0)),
        ([0.0, 0.0, -1.0], (0.0, 0.0)),
    ],
)
@pytest.mark.parametrize('observer_sign', [1.0, -1.0])
def test_ecliptic_to_scene_angles_define_a_frame_for_collinear_directions(
    sun, pole, observer_sign
):
    sun = np.array(sun)
    object_location = -2.0 * sun
    observer_location = object_location + observer_sign * 3.0 * sun

    phase_angle, scene_pole = coordinate.ecliptic_to_scene_angles(
        observer_location, object_location, pole
    )

    assert_allclose(phase_angle, 0.0 if observer_sign > 0 else np.pi)
    assert_allclose(_pole_vector(scene_pole), [0.0, 0.0, 1.0], atol=1e-15)


@pytest.mark.parametrize('observer_sign', [1.0, -1.0])
@pytest.mark.parametrize('transverse_sign', [1.0, -1.0])
def test_ecliptic_to_scene_angles_resolve_nearly_collinear_phase_angles(
    observer_sign, transverse_sign
):
    object_location = np.array([-1.0, 0.0, 0.0])
    observer_location = object_location + np.array([
        observer_sign,
        transverse_sign * 1e-12,
        0.0,
    ])

    phase_angle, pole = coordinate.ecliptic_to_scene_angles(
        observer_location, object_location, (0.4, 0.6)
    )

    small_angle = np.arctan(1e-12)
    expected = small_angle if observer_sign > 0 else np.pi - small_angle
    expected *= transverse_sign
    assert_allclose(phase_angle, expected, rtol=1e-14, atol=0.0)
    assert_allclose(pole, (0.4, 0.6), atol=1e-15)


@pytest.mark.parametrize(
    ('argument', 'value'),
    [
        ('observer_location', np.zeros(2)),
        ('observer_location', np.array([0.0, np.inf, 0.0])),
        ('object_location', np.zeros((1, 3))),
        ('object_location', np.array([np.nan, 0.0, 0.0])),
        ('object_location', np.zeros(3)),
        ('observer_location', np.array([-1.0, 0.0, 0.0])),
        ('spin_ecliptic', (0.0,)),
        ('spin_ecliptic', (np.nan, 0.0)),
        ('spin_ecliptic', (0.0, np.pi)),
    ],
)
def test_ecliptic_to_scene_angles_reject_invalid_geometry(argument, value):
    arguments = {
        'observer_location': np.array([-1.0, 1.0, 0.0]),
        'object_location': np.array([-1.0, 0.0, 0.0]),
        'spin_ecliptic': (0.0, np.pi / 2),
    }
    arguments[argument] = value

    with pytest.raises(ValueError, match=argument):
        coordinate.ecliptic_to_scene_angles(**arguments)
