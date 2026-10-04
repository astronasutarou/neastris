"""Checks for per-facet projected areas and thermal responses."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astris import Body, Facet, Material, Scene


@pytest.fixture
def thermal_scenes():
    """A three-facet scene and matching scenes for each individual facet."""
    facets = [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
        Facet([(0, 0, 0), (2, 0, 0), (0, 2, 0)]),
    ]
    material = Material(200.0)
    scenes = []
    for faces in [facets] + [[facet] for facet in facets]:
        body = Body(
            faces,
            material,
            pole=(0.4, 0.6),
            rotation_period=100.0,
            expansion_terms=6,
        )
        scenes.append(
            Scene(
                body,
                distance=1.0,
                phase_angle=0.8,
                subsurface_depth=0.001,
            )
        )
    return scenes[0], scenes[1:]


@pytest.mark.parametrize('facet_count', [1, 2])
@pytest.mark.parametrize('time_count', [0, 1, 4])
def test_projected_area_keeps_facet_and_time_axes(facet_count, time_count):
    # Initial normals point along +x and +y, with areas 1 and 3.
    faces = [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
    ]
    body = Body(
        faces[:facet_count],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=4.0,
    )
    scene = Scene(body, distance=1.0, phase_angle=0.0)
    times = np.arange(time_count, dtype=float)

    actual = scene.projected_area(times)
    # Facets pointing away from the observer contribute zero area.
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 3]])[
        :facet_count, :time_count
    ]

    assert actual.shape == (facet_count, time_count)
    assert np.all(actual >= 0.0)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize(
    ('time_count', 'depth_count'), [(4, 2), (3, 1), (3, 3)]
)
def test_thermal_profile_zeroth_order_preserves_facet_temperatures(
    thermal_scenes, time_count, depth_count
):
    scene, _ = thermal_scenes
    scene.body.expansion_terms = 0
    times = np.linspace(-20, 110, time_count)
    depths = np.linspace(0, 0.0005, depth_count)
    baseline = scene.equilibrium_temperature

    # Different baselines expose facet values accidentally used as times.
    assert np.ptp(baseline) > 1.0
    actual = scene.thermal_profile(times, depths)

    assert actual.shape == (3, time_count, depth_count)
    for index, temperature in enumerate(baseline):
        assert_allclose(actual[index], temperature)


@pytest.mark.parametrize(
    ('time_count', 'depth_count'),
    [(5, 4), (3, 1), (2, 2), (1, 3), (0, 2), (3, 0)],
)
def test_thermal_profile_matches_individual_facets(
    thermal_scenes, time_count, depth_count
):
    scene, individual_scenes = thermal_scenes
    times = np.linspace(-20, 110, time_count)
    depths = np.linspace(0, 0.0005, depth_count)
    expected = np.concatenate([
        individual.thermal_profile(times, depths)
        for individual in individual_scenes
    ])

    actual = scene.thermal_profile(times, depths)

    assert actual.shape == (3, time_count, depth_count)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


def test_thermal_profile_scalar_samples_keep_axes(thermal_scenes):
    scene, individual_scenes = thermal_scenes
    expected = np.concatenate([
        individual.thermal_profile(12.0, 0.0003)
        for individual in individual_scenes
    ])

    actual = scene.thermal_profile(12.0, 0.0003)

    assert actual.shape == (3, 1, 1)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('rotation_angle', [np.pi / 2, 0.7, -0.9])
def test_thermal_profile_geometric_rotation_matches_time_shift(rotation_angle):
    # Rotating a facet about +z advances its heating by angle / omega.
    facet = Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)])
    c, s = np.cos(rotation_angle), np.sin(rotation_angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rotated_facet = Facet(facet.vertices @ rotation.T)
    material = Material(200.0)
    scenes = [
        Scene(
            Body(
                [surface],
                material,
                pole=(0, np.pi / 2),
                rotation_period=100.0,
                expansion_terms=6,
            ),
            distance=1.0,
            subsurface_depth=0.001,
        )
        for surface in (facet, rotated_facet)
    ]
    original, rotated = scenes
    times = np.array([0.0, 11.0, 25.0, 67.0, 100.0, -5.0])
    depths = np.array([0.0, 0.0001, 0.0004])
    shifted_times = times + rotation_angle / original.body.angular_frequency

    assert_allclose(
        rotated.thermal_profile(times, depths),
        original.thermal_profile(shifted_times, depths),
        rtol=1e-12,
        atol=1e-10,
    )


@pytest.mark.parametrize('time_count', [1, 4])
def test_surface_temperature_and_intensity_match_individual_facets(
    thermal_scenes, time_count
):
    scene, individual_scenes = thermal_scenes
    times = np.linspace(0, 75, time_count)
    wavelengths = np.array([5e-6, 10e-6])
    expected_temperature = np.concatenate([
        individual.surface_temperature(times)
        for individual in individual_scenes
    ])
    expected_intensity = np.concatenate([
        individual.intensity(times, wavelengths)
        for individual in individual_scenes
    ])

    temperature = scene.surface_temperature(times)
    intensity = scene.intensity(times, wavelengths)

    assert temperature.shape == (3, time_count)
    assert intensity.shape == (3, time_count, wavelengths.size)
    assert_allclose(temperature, expected_temperature, rtol=1e-12, atol=1e-10)
    assert_allclose(intensity, expected_intensity, rtol=1e-12, atol=1e-10)
