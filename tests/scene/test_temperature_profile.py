"""Checks for facet temperature profiles and the mean-temperature shift."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, Facet, LambertMaterial, Scene


@pytest.mark.parametrize(
    ('time_count', 'depth_count'), [(4, 2), (3, 1), (3, 3)]
)
def test_temperature_profile_zeroth_order_preserves_facet_temperatures(
    thermal_scenes, time_count, depth_count
):
    scene, _ = thermal_scenes
    scene = replace(scene, expansion_order=0)
    times = np.linspace(-20, 110, time_count)
    depths = np.linspace(0, 0.0005, depth_count)
    baseline = scene.equilibrium_temperature

    assert_array_equal(scene.temperature_shift, np.zeros(3))
    # Different baselines expose facet values accidentally used as times.
    assert np.ptp(baseline) > 1.0
    actual = scene.temperature_profile(times, depths)

    assert actual.shape == (3, time_count, depth_count)
    for index, temperature in enumerate(baseline):
        assert_allclose(actual[index], temperature)


@pytest.mark.parametrize(
    ('scene_type', 'facet_count'), [(ConvexScene, 1), (Scene, 3)]
)
def test_temperature_shift_matches_full_cycle_variance(
    axis_facets, scene_type, facet_count
):
    facets = axis_facets[:2] + [Facet(axis_facets[2].vertices[::-1])]
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(
        Body(facets[:facet_count], LambertMaterial(200.0), 100.0),
        1.0,
        pole=(0.0, np.pi / 2.0),
        expansion_order=6,
        **options,
    )
    times = np.linspace(0.0, scene.body.rotation_period, 64, endpoint=False)
    t0 = scene.equilibrium_temperature

    with np.errstate(all='raise'):
        temperatures = scene.surface_temperature(times)
        shift = scene.temperature_shift
        expected = -1.5 * np.divide(
            temperatures.var(axis=1), t0,
            out=np.zeros_like(t0), where=t0 > 0.0,
        )

    assert shift.shape == (facet_count,)
    assert np.all(shift <= 0.0)
    assert shift[0] < 0.0
    assert_allclose(shift, expected, rtol=1e-12, atol=1e-10)
    if facet_count == 3:
        assert t0[2] == 0.0
        assert shift[2] == 0.0
        assert_array_equal(temperatures[2], np.zeros(times.size))


def test_higher_harmonics_lower_the_mean_temperature(thermal_scenes):
    scene, _ = thermal_scenes
    first_harmonic = replace(scene, expansion_order=1)

    assert_allclose(
        scene.equilibrium_temperature, first_harmonic.equilibrium_temperature
    )
    assert np.all(scene.temperature_shift <= first_harmonic.temperature_shift)
    assert np.any(scene.temperature_shift < first_harmonic.temperature_shift)


def test_temperature_shift_lowers_mean_at_every_depth(thermal_scenes):
    scene, _ = thermal_scenes
    times = np.linspace(0.0, scene.body.rotation_period, 64, endpoint=False)
    depths = np.array([0.0, 0.0003, scene.subsurface_depth])
    mean_temperature = scene.equilibrium_temperature + scene.temperature_shift
    expected = np.broadcast_to(
        mean_temperature[..., np.newaxis], (3, depths.size)
    )

    profile = scene.temperature_profile(times, depths)

    assert np.any(scene.temperature_shift < 0.0)
    assert_allclose(profile.mean(axis=1), expected, rtol=1e-12, atol=1e-10)
    assert_allclose(scene.surface_temperature(times), profile[:, :, 0])


@pytest.mark.parametrize(
    ('times', 'depths'),
    [
        (np.linspace(-20, 110, nt), np.linspace(0, 0.0005, nz))
        for nt, nz in [(5, 4), (3, 1), (2, 2), (1, 3), (0, 2), (3, 0)]
    ]
    + [(12.0, 0.0003)],
    ids=[
        'multiple-times-and-depths',
        'single-depth',
        'equal-axis-lengths',
        'single-time',
        'empty-times',
        'empty-depths',
        'scalar-samples',
    ],
)
def test_temperature_profile_matches_individual_facets(
    thermal_scenes, times, depths
):
    scene, individual_scenes = thermal_scenes
    expected = np.concatenate([
        individual.temperature_profile(times, depths)
        for individual in individual_scenes
    ])

    actual = scene.temperature_profile(times, depths)

    assert actual.shape == (3, np.size(times), np.size(depths))
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('rotation_angle', [np.pi / 2, 0.7, -0.9])
def test_temperature_profile_geometric_rotation_matches_time_shift(
    rotation_angle,
):
    # Rotating a facet about +z advances its heating by angle / omega.
    facet = Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)])
    c, s = np.cos(rotation_angle), np.sin(rotation_angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rotated_facet = Facet(facet.vertices @ rotation.T)
    material = LambertMaterial(200.0)
    scenes = [
        ConvexScene(
            Body(
                [surface],
                material,
                rotation_period=100.0,
            ),
            distance=1.0,
            subsurface_depth=0.001,
            pole=(0.4, 0.6),
            expansion_order=6,
        )
        for surface in (facet, rotated_facet)
    ]
    original, rotated = scenes
    times = np.array([0.0, 11.0, 25.0, 67.0, 100.0, -5.0])
    depths = np.array([0.0, 0.0001, 0.0004])
    shifted_times = times + rotation_angle / original.body.angular_frequency

    assert_allclose(
        rotated.temperature_profile(times, depths),
        original.temperature_profile(shifted_times, depths),
        rtol=1e-12,
        atol=1e-10,
    )
