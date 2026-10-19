"""Scene integration checks for thermal radiance and radiant intensity."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, Facet, LambertMaterial, Scene
from neastris.emission import Blackbody


pytestmark = pytest.mark.usefixtures('crater_coefficients')


@pytest.mark.parametrize('time_count', [1, 4])
def test_surface_temperature_and_thermal_intensity_match_individual_facets(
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
        individual.thermal_intensity(times, wavelengths)
        for individual in individual_scenes
    ])

    temperature = scene.surface_temperature(times)
    intensity = scene.thermal_intensity(times, wavelengths)

    assert temperature.shape == (3, time_count)
    assert intensity.shape == (3, time_count, wavelengths.size)
    assert_allclose(temperature, expected_temperature, rtol=1e-12, atol=1e-10)
    assert_allclose(intensity, expected_intensity, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    ('coverage', 'effective_emissivity'),
    [(0.0, 0.8), (1.0, 8.0 / 9.0)],
)
def test_thermal_emission_uses_effective_emissivity(
    axis_facets,
    scene_type,
    coverage,
    effective_emissivity,
):
    material = LambertMaterial(
        100.0,
        emissivity=0.8,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    body = Body(axis_facets, material, rotation_period=100.0)
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        body,
        1.0,
        phase_angle=0.4,
        expansion_order=4,
        **options,
    )
    times = np.array([0.0, 10.0, 25.0])
    wavelengths = np.array([5e-6, 10e-6])
    temperature = scene.surface_temperature(times)[..., np.newaxis]
    expected_radiance = effective_emissivity * Blackbody(temperature)(
        wavelengths,
    )

    radiance = scene.isotropic_thermal_radiance(times, wavelengths)
    intensity = scene.thermal_intensity(times, wavelengths)

    assert radiance.shape == intensity.shape == (3, 3, 2)
    assert_allclose(radiance, expected_radiance)
    assert isinstance(scene.subsolar_temperature, float)
    smooth = scene.with_updated_params(opening_angle=0.0, covering_factor=0.0)
    assert_allclose(scene.subsolar_temperature, smooth.subsolar_temperature)
    assert_allclose(
        intensity,
        scene.thermal_radiance(times, wavelengths)
        * scene.projected_area(times)[..., np.newaxis],
    )


@pytest.mark.parametrize(('albedo', 'coverage'), [(0.0, 0.0), (0.3, 0.6)])
def test_observable_zero_temperature_facets_emit_no_radiation(
    axis_facets, albedo, coverage
):
    lit = axis_facets[2]
    dark = Facet(lit.vertices[::-1])
    material = LambertMaterial(
        100.0,
        albedo=albedo,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    body = Body([lit, dark], material, 100.0)
    scene = ConvexScene(body, 1.0, phase_angle=np.pi, pole=(0.0, 0.0))
    times = np.array([0.0, 25.0])

    with np.errstate(all='raise'):
        temperature = scene.surface_temperature(times)
        shift = scene.temperature_shift
        intensity = scene.thermal_intensity(times, np.array([1e-6, 1e-5]))

    assert_array_equal(scene.q0, [2.0, 0.0])
    assert_array_equal(shift, [0.0, 0.0])
    assert np.all(scene.projected_area(times)[1] > 0.0)
    assert_array_equal(temperature[1], [0.0, 0.0])
    assert_array_equal(intensity[1], np.zeros((2, 2)))
    assert np.all(np.isfinite(intensity))
    assert np.all(temperature[0] > 0.0)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('coverage', [0.4, 1.0])
def test_warm_craters_emit_at_night_with_smooth_angular_pattern(
    axis_facets,
    scene_type,
    coverage,
):
    facet = Facet(axis_facets[0].vertices[::-1])
    material = LambertMaterial(
        200.0,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(
        Body([facet], material, 100.0),
        1.0,
        phase_angle=np.pi,
        expansion_order=4,
        **options,
    )
    wavelength = np.array([5e-6, 10e-6])
    expected = scene.projected_area(0.0)[
        ..., np.newaxis
    ] * scene.isotropic_thermal_radiance(0.0, wavelength)

    assert scene.solar_mu(0.0)[0, 0] < 0.0
    assert scene.surface_temperature(0.0)[0, 0] > 0.0
    assert np.all(expected > 0.0)
    assert_allclose(scene.thermal_intensity(0.0, wavelength), expected)
