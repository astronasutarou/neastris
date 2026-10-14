"""Checks for projected areas and per-facet radiant intensities."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import (
    Body, ConvexScene, Facet, LambertMaterial, LommelSeeligerMaterial,
    LSLMaterial, Scene,
)
from neastris.body import create_single_facet_body
from neastris.emission import Blackbody
from neastris.constants import SIGMA_SB


pytestmark = pytest.mark.usefixtures(
    'crater_coefficients',
)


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
    ('coverage', 'effective_emissivity'), [(0.0, 0.8), (1.0, 8.0 / 9.0)],
)
def test_thermal_emission_uses_effective_emissivity(
    axis_facets, scene_type, coverage, effective_emissivity,
):
    material = LambertMaterial(
        100.0, emissivity=0.8, opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    body = Body(axis_facets, material, rotation_period=100.0)
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        body, 1.0, phase_angle=0.4, expansion_order=4, **options,
    )
    times = np.array([0.0, 10.0, 25.0])
    wavelengths = np.array([5e-6, 10e-6])
    temperature = scene.surface_temperature(times)[..., np.newaxis]
    expected_radiance = effective_emissivity * Blackbody(temperature)(
        wavelengths,
    )

    radiance = scene.thermal_radiance(times, wavelengths)
    intensity = scene.thermal_intensity(times, wavelengths)

    assert radiance.shape == intensity.shape == (3, 3, 2)
    assert_allclose(radiance, expected_radiance)
    assert isinstance(scene.subsolar_temperature, float)
    smooth = scene.with_updated_params(opening_angle=0.0, covering_factor=0.0)
    assert_allclose(scene.subsolar_temperature, smooth.subsolar_temperature)
    normalized_thermal_parameter = np.divide(
        material.thermal_inertia * np.sqrt(body.angular_frequency / 2.0),
        4.0 * material.emissivity * SIGMA_SB * temperature[..., 0]**3,
        out=np.zeros_like(temperature[..., 0]),
        where=temperature[..., 0] > 0.0,
    )
    beaming = np.stack([
        material.projected_beaming_factor(
            scene.solar_mu(time).ravel(), scene.observer_mu(time).ravel(),
            scene.relative_azimuth(time).ravel(),
            normalized_thermal_parameter[:, index],
            wavelengths, scene.subsolar_temperature,
        )
        for index, time in enumerate(times)
    ], axis=1)
    observer_mu = scene.observer_mu(times)
    visible_fraction = np.divide(
        scene.observer_visibility(times), observer_mu,
        out=np.zeros_like(observer_mu), where=observer_mu > 0,
    )
    assert_allclose(
        intensity,
        body.areas[..., np.newaxis, np.newaxis]
        * visible_fraction[..., np.newaxis] * beaming * expected_radiance,
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    ('facet_count', 'times', 'wavelengths'),
    [
        (1, 0.25, 5e-6),
        (3, np.array([0.0, 0.25, 0.75, 2.5]), np.array([5e-6, 10e-6])),
        (3, np.array([0.25]), np.array([3e-6, 5e-6, 10e-6, 20e-6])),
        (3, np.array([0.0, 0.25, 0.75]), np.array([5e-6, 10e-6, 20e-6])),
        (1, np.array([]), np.array([5e-6, 10e-6])),
        (3, np.array([0.25, 0.75]), np.array([])),
    ],
    ids=['scalar', 'unequal-axes', 'single-time', 'equal-axes',
         'empty-times', 'empty-wavelengths'],
)
def test_thermal_intensity_pairs_beaming_directions_and_preserves_axes(
    unequal_area_facets, scene_type, facet_count, times, wavelengths,
):
    @dataclass(frozen=True)
    class AngularBeamingMaterial(LambertMaterial):
        def projected_beaming_factor(
            self, solar_mu, observer_mu, relative_azimuth,
            normalized_thermal_parameter, wavelength, subsolar_temperature,
        ):
            assert (
                solar_mu.ndim == observer_mu.ndim == relative_azimuth.ndim == 2
            )
            assert normalized_thermal_parameter.shape == solar_mu.shape
            temperature = scene.surface_temperature(t)
            expected_normalized_thermal_parameter = np.divide(
                self.thermal_inertia * np.sqrt(body.angular_frequency / 2.0),
                4.0 * self.emissivity * SIGMA_SB * temperature**3,
                out=np.zeros_like(temperature), where=temperature > 0.0,
            )
            assert_allclose(
                normalized_thermal_parameter,
                expected_normalized_thermal_parameter,
            )
            assert wavelength.ndim == 1
            assert isinstance(subsolar_temperature, float)
            pattern = 1 + 0.2 * solar_mu + 0.3 * np.sin(relative_azimuth)
            return (
                (np.maximum(observer_mu, 0.0) * pattern)[..., np.newaxis]
                * (wavelength / 1e-5)
                * (subsolar_temperature / 300.0)
            )

    material = AngularBeamingMaterial(
        100.0, emissivity=0.8, opening_angle=0.6, covering_factor=0.4,
    )
    body = Body(
        unequal_area_facets[:facet_count], material, rotation_period=4.0,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        body, 1.0, phase_angle=0.8, expansion_order=4, **options,
    )
    t = np.atleast_1d(times)
    wavelength = np.atleast_1d(wavelengths)
    pattern = (
        1 + 0.2 * scene.solar_mu(t) + 0.3 * np.sin(scene.relative_azimuth(t))
    )
    area = np.where(scene.observer_mu(t) > 0, scene.projected_area(t), 0.0)
    expected = (
        area[..., np.newaxis] * pattern[..., np.newaxis]
        * (wavelength / 1e-5)
        * (scene.subsolar_temperature / 300.0)
        * scene.thermal_radiance(t, wavelength)
    )

    with np.errstate(all='raise'):
        actual = scene.thermal_intensity(times, wavelengths)

    assert actual.shape == (facet_count, t.size, wavelength.size)
    assert_allclose(actual, expected)
    assert np.all(np.isfinite(actual))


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
        intensity = scene.thermal_intensity(times, np.array([1e-6, 1e-5]))

    assert_array_equal(scene.q0, [2.0, 0.0])
    assert_array_equal(shift, [0.0, 0.0])
    assert np.all(scene.projected_area(times)[1] > 0.0)
    assert_array_equal(temperature[1], [0.0, 0.0])
    assert_array_equal(intensity[1], np.zeros((2, 2)))
    assert np.all(np.isfinite(intensity))
    assert np.all(temperature[0] > 0.0)


@pytest.mark.parametrize('temperature', [0.0, -10.0])
def test_crater_intensity_is_zero_for_nonpositive_surface_temperature(
    axis_facets, monkeypatch, temperature,
):
    material = LambertMaterial(
        100.0, opening_angle=np.pi / 2, covering_factor=1.0,
    )
    scene = ConvexScene(
        Body(axis_facets[:1], material, 100.0), 1.0, phase_angle=0.0,
    )

    def surface_temperature(self, t):
        return np.full((1, np.size(t)), temperature)

    monkeypatch.setattr(
        ConvexScene, 'surface_temperature', surface_temperature,
    )
    with np.errstate(all='raise'):
        intensity = scene.thermal_intensity(0.0, np.array([5e-6, 10e-6]))

    assert intensity.shape == (1, 1, 2)
    assert_array_equal(intensity, 0.0)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('coverage', [0.4, 1.0])
def test_warm_craters_emit_at_night_with_smooth_angular_pattern(
    axis_facets, scene_type, coverage,
):
    facet = Facet(axis_facets[0].vertices[::-1])
    material = LambertMaterial(
        200.0, opening_angle=np.pi / 2, covering_factor=coverage,
    )
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(
        Body([facet], material, 100.0), 1.0, phase_angle=np.pi,
        expansion_order=4, **options,
    )
    wavelength = np.array([5e-6, 10e-6])
    expected = (
        scene.projected_area(0.0)[..., np.newaxis]
        * scene.thermal_radiance(0.0, wavelength)
    )

    assert scene.solar_mu(0.0)[0, 0] < 0.0
    assert scene.surface_temperature(0.0)[0, 0] > 0.0
    assert np.all(expected > 0.0)
    assert_allclose(scene.thermal_intensity(0.0, wavelength), expected)


@pytest.mark.parametrize(
    'times', [0.0, np.array([]), np.array([0.0, 0.25, 0.75, 1.5])],
    ids=['scalar', 'empty', 'multiple'],
)
def test_reflected_intensity_uses_material_brdf(
    axis_facets, angular_material_class, times,
):
    material = angular_material_class(100.0, albedo=0.4)
    body = Body(axis_facets[:1], material, rotation_period=4.0)
    scene = ConvexScene(body, 1.0, phase_angle=np.pi / 3)
    phase = (np.pi / 2) * np.atleast_1d(times)
    μ_in = np.cos(phase)
    μ_out = np.cos(phase - np.pi / 3)
    expected = (
        scene.solar_flux * (0.4 / np.pi)
        * (1.0 + (μ_in - 2.0 / 3.0) * (μ_out - 2.0 / 3.0))
        * np.maximum(μ_in, 0.0) * np.maximum(μ_out, 0.0) * 0.5
    )

    actual = scene.reflected_intensity(times)

    assert actual.shape == (1, phase.size)
    assert_allclose(actual[0], expected, atol=1e-12)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'times', [0.0, np.array([]), np.array([0.0, 0.25, 0.75, 1.5])],
    ids=['scalar', 'empty', 'multiple'],
)
def test_reflected_intensity_applies_material_shadowing_factor(
    axis_facets, scene_type, times,
):
    @dataclass(frozen=True)
    class ShadowingMaterial(LambertMaterial):
        def shadowing_factor(self, solar_mu, observer_mu, relative_azimuth):
            assert solar_mu.ndim == 1
            assert observer_mu.shape == solar_mu.shape
            assert relative_azimuth.shape == solar_mu.shape
            assert np.all(solar_mu > 0.0) and np.all(observer_mu > 0.0)
            return (
                0.4 + 0.3 * solar_mu + 0.1 * observer_mu
                + 0.05 * np.sin(relative_azimuth)
            )

    material = ShadowingMaterial(
        100.0, albedo=0.2, emissivity=0.8, covering_factor=1.0,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets[:2], material, rotation_period=4.0),
        1.0, phase_angle=0.7, pole=(0.0, np.pi / 2),
        expansion_order=4, **options,
    )
    plain = scene.with_updated_params(
        material=LambertMaterial(100.0, albedo=0.2, emissivity=0.8),
    )
    reference = plain.reflected_intensity(times)
    factor = (
        0.4 + 0.3 * scene.solar_mu(times) + 0.1 * scene.observer_mu(times)
        + 0.05 * np.sin(scene.relative_azimuth(times))
    )

    actual = scene.reflected_intensity(times)

    assert actual.shape == (2, np.size(times))
    assert_allclose(actual, reference * factor, atol=1e-12)
    if actual.size:
        assert np.any(reference > 0.0)
        assert not np.allclose(actual, reference)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('phase_angle', [-np.pi / 3, np.pi / 3])
def test_reflected_intensity_uses_signed_relative_azimuth(
    scene_type, phase_angle,
):
    @dataclass(frozen=True)
    class AzimuthMaterial(LambertMaterial):
        def brdf(self, μ_in, μ_out, φ):
            return super().brdf(μ_in, μ_out, φ) * (1.0 + 0.2 * np.sin(φ))

    facet = Facet([(0, 0, 0), (0, 1, 0), (-1, 0, 1)])
    body = Body([facet], AzimuthMaterial(100.0, albedo=0.4), 4.0)
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(body, 1.0, phase_angle=phase_angle, **options)
    times = np.array([0.0, 0.25, 0.75, 1.5])
    φ = scene.relative_azimuth(times)
    active = (scene.solar_mu(times) > 0) & (scene.observer_mu(times) > 0)
    expected = (
        scene.solar_flux * (body.material.albedo / np.pi)
        * (1.0 + 0.2 * np.sin(φ)) * scene.thermal_input_factor(times)
        * scene.projected_area(times)
    )

    assert np.any(np.abs(φ[active]) > 0.1)
    assert_allclose(
        scene.reflected_intensity(times), np.where(active, expected, 0.0),
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'material_class', [LommelSeeligerMaterial, LSLMaterial]
)
def test_reflection_avoids_unilluminated_or_hidden_facets(
    scene_type, material_class,
):
    body = create_single_facet_body(material=material_class)
    times = np.array([0.0, 25.0, 50.0])
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(body, 1.0, phase_angle=np.pi, **options)

    with np.errstate(all='raise'):
        intensity = scene.reflected_intensity(times)

    assert_array_equal(intensity, np.zeros((1, times.size)))


@pytest.mark.parametrize(
    ('material_class', 'options', 'coefficient'),
    [
        (
            LommelSeeligerMaterial,
            {},
            1.0 / (8.0 * (1.0 - np.log(2.0))),
        ),
        (
            LSLMaterial,
            {'lambert_fraction': 0.4},
            0.4 / 2.0 + 0.6 / (8.0 * (1.0 - np.log(2.0))),
        ),
    ],
)
def test_reflection_includes_incidence_and_projection(
    material_class, options, coefficient,
):
    body = Body(
        create_single_facet_body().facets,
        material_class(100.0, **options),
        rotation_period=4.0,
    )
    scene = ConvexScene(body, 1.0, phase_angle=np.pi / 3)

    intensity = scene.reflected_intensity(0.0)

    # μ_in = 1, μ_out = 1/2, and the facet area is one square meter.
    expected = scene.solar_flux * body.material.albedo * coefficient / np.pi
    assert_allclose(intensity, [[expected]])


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('coverage', [0.0, 0.3, 1.0])
def test_reflected_intensity_mixes_smooth_and_shadowed_crater_reflection(
    axis_facets, scene_type, coverage,
):
    albedo, emissivity, period = 0.18, 0.82, 100.0
    material = LambertMaterial(
        100.0, albedo=albedo, emissivity=emissivity,
        opening_angle=np.pi / 2, covering_factor=coverage,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets[:1], material, rotation_period=period),
        1.0, phase_angle=np.pi / 2, pole=(0.0, np.pi / 2),
        expansion_order=4, **options,
    )
    flat = scene.with_updated_params(opening_angle=0.0, covering_factor=0.0)
    times = period * np.array([0.05, 0.125, 0.2])
    reference = flat.reflected_intensity(times)

    actual = scene.reflected_intensity(times)

    assert np.all(reference > 0.0)
    expected_ratio = 1.0 - coverage + coverage * albedo / (4.0 - 2.0 * albedo)
    assert_allclose(actual / reference, expected_ratio)
