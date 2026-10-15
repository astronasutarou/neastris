"""Checks for reflected radiant intensity and material scattering laws."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import (
    Body,
    ConvexScene,
    Facet,
    LambertMaterial,
    LommelSeeligerMaterial,
    LSLMaterial,
    Scene,
)
from neastris.body import create_single_facet_body


pytestmark = pytest.mark.usefixtures(
    'crater_coefficients',
)


@pytest.mark.parametrize(
    'times',
    [0.0, np.array([]), np.array([0.0, 0.25, 0.75, 1.5])],
    ids=['scalar', 'empty', 'multiple'],
)
def test_reflected_intensity_uses_material_brdf(
    axis_facets,
    angular_material_class,
    times,
):
    material = angular_material_class(100.0, albedo=0.4)
    body = Body(axis_facets[:1], material, rotation_period=4.0)
    scene = ConvexScene(body, 1.0, phase_angle=np.pi / 3)
    phase = (np.pi / 2) * np.atleast_1d(times)
    μ_in = np.cos(phase)
    μ_out = np.cos(phase - np.pi / 3)
    expected = (
        scene.solar_flux
        * (0.4 / np.pi)
        * (1.0 + (μ_in - 2.0 / 3.0) * (μ_out - 2.0 / 3.0))
        * np.maximum(μ_in, 0.0)
        * np.maximum(μ_out, 0.0)
        * 0.5
    )

    actual = scene.reflected_intensity(times)

    assert actual.shape == (1, phase.size)
    assert_allclose(actual[0], expected, atol=1e-12)


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'times',
    [0.0, np.array([]), np.array([0.0, 0.25, 0.75, 1.5])],
    ids=['scalar', 'empty', 'multiple'],
)
def test_reflected_intensity_applies_material_shadowing_factor(
    axis_facets,
    scene_type,
    times,
):
    @dataclass(frozen=True)
    class ShadowingMaterial(LambertMaterial):
        def shadowing_factor(self, solar_mu, observer_mu, relative_azimuth):
            assert solar_mu.ndim == 1
            assert observer_mu.shape == solar_mu.shape
            assert relative_azimuth.shape == solar_mu.shape
            assert np.all(solar_mu > 0.0) and np.all(observer_mu > 0.0)
            return (
                0.4
                + 0.3 * solar_mu
                + 0.1 * observer_mu
                + 0.05 * np.sin(relative_azimuth)
            )

    material = ShadowingMaterial(
        100.0,
        albedo=0.2,
        emissivity=0.8,
        covering_factor=1.0,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets[:2], material, rotation_period=4.0),
        1.0,
        phase_angle=0.7,
        pole=(0.0, np.pi / 2),
        expansion_order=4,
        **options,
    )
    plain = scene.with_updated_params(
        material=LambertMaterial(100.0, albedo=0.2, emissivity=0.8),
    )
    reference = plain.reflected_intensity(times)
    factor = (
        0.4
        + 0.3 * scene.solar_mu(times)
        + 0.1 * scene.observer_mu(times)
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
    scene_type,
    phase_angle,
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
        scene.solar_flux
        * (body.material.albedo / np.pi)
        * (1.0 + 0.2 * np.sin(φ))
        * scene.thermal_input_factor(times)
        * scene.projected_area(times)
    )

    assert np.any(np.abs(φ[active]) > 0.1)
    assert_allclose(
        scene.reflected_intensity(times),
        np.where(active, expected, 0.0),
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'material_class', [LommelSeeligerMaterial, LSLMaterial]
)
def test_reflection_avoids_unilluminated_or_hidden_facets(
    scene_type,
    material_class,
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
    material_class,
    options,
    coefficient,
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
    axis_facets,
    scene_type,
    coverage,
):
    albedo, emissivity, period = 0.18, 0.82, 100.0
    material = LambertMaterial(
        100.0,
        albedo=albedo,
        emissivity=emissivity,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets[:1], material, rotation_period=period),
        1.0,
        phase_angle=np.pi / 2,
        pole=(0.0, np.pi / 2),
        expansion_order=4,
        **options,
    )
    flat = scene.with_updated_params(opening_angle=0.0, covering_factor=0.0)
    times = period * np.array([0.05, 0.125, 0.2])
    reference = flat.reflected_intensity(times)

    actual = scene.reflected_intensity(times)

    assert np.all(reference > 0.0)
    expected_ratio = 1.0 - coverage + coverage * albedo / (4.0 - 2.0 * albedo)
    assert_allclose(actual / reference, expected_ratio)
