"""Checks for projected areas and per-facet radiant intensities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, ConvexScene, Facet, LambertMaterial


@pytest.mark.parametrize('facet_count', [1, 2])
@pytest.mark.parametrize('time_count', [0, 1, 4])
def test_projected_area_keeps_facet_and_time_axes(
    unequal_area_facets, facet_count, time_count,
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


@pytest.mark.parametrize('albedo', [0.0, 0.3])
def test_observable_zero_temperature_facets_emit_no_radiation(
    axis_facets, albedo
):
    lit = axis_facets[2]
    dark = Facet(lit.vertices[::-1])
    body = Body([lit, dark], LambertMaterial(100.0, albedo=albedo), 100.0)
    scene = ConvexScene(body, 1.0, phase_angle=np.pi, pole=(0.0, 0.0))
    times = np.array([0.0, 25.0])

    with np.errstate(all='raise'):
        temperature = scene.surface_temperature(times)
        shift = scene.temperature_shift
        intensity = scene.intensity(times, np.array([1e-6, 1e-5]))

    assert_array_equal(scene.q0, [2.0, 0.0])
    assert_array_equal(shift, [0.0, 0.0])
    assert np.all(scene.projected_area(times)[1] > 0.0)
    assert_array_equal(temperature[1], [0.0, 0.0])
    assert_array_equal(intensity[1], np.zeros((2, 2)))
    assert np.all(np.isfinite(intensity))
    assert np.all(temperature[0] > 0.0)
