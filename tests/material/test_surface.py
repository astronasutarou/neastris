"""Checks for spherical-crater roughness and its material interface."""

from dataclasses import FrozenInstanceError, dataclass, replace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import LambertMaterial, LommelSeeligerMaterial, LSLMaterial
from neastris.material import (
    BaseMaterial,
    LambertBRDF,
    LommelSeeligerBRDF,
    LSLBRDF,
    SmoothSurface,
)
from neastris.material import surface


pytestmark = pytest.mark.usefixtures(
    'crater_coefficients',
)


@pytest.fixture
def material_type():
    """A material exercising the shared crater surface implementation."""

    return LambertMaterial


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_smooth_surface_returns_intrinsic_emissivity(emissivity):
    @dataclass(frozen=True)
    class SmoothMaterial(LambertBRDF, SmoothSurface, BaseMaterial):
        pass

    material = SmoothMaterial(100.0, emissivity=emissivity)
    updated = replace(material, emissivity=0.5)

    assert material.effective_emissivity == emissivity
    assert updated.effective_emissivity == 0.5


@pytest.mark.parametrize(
    ('material_type', 'brdf_type'),
    [
        (LambertMaterial, LambertBRDF),
        (LommelSeeligerMaterial, LommelSeeligerBRDF),
        (LSLMaterial, LSLBRDF),
    ],
)
def test_reflection_models_compose_with_smooth_and_crater_surfaces(
    material_type,
    brdf_type,
):
    @dataclass(frozen=True)
    class SmoothMaterial(brdf_type, SmoothSurface, BaseMaterial):
        pass

    parameters = dict(thermal_inertia=100.0, albedo=0.2, emissivity=0.8)
    smooth = SmoothMaterial(**parameters)
    rough = material_type(
        **parameters,
        opening_angle=np.pi / 2,
        covering_factor=0.4,
    )
    reference = LambertMaterial(
        **parameters,
        opening_angle=np.pi / 2,
        covering_factor=0.4,
    )
    solar = np.array([0.2, 0.5, 0.9])
    observer = np.array([0.3, 0.6, 0.9])
    azimuth = np.array([-0.4, 0.0, 1.2])
    beaming_args = (
        solar,
        observer,
        azimuth,
        np.array([1.0]),
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert smooth.effective_emissivity == 0.8
    assert_allclose(rough.effective_emissivity, 0.8 + 0.4 * 4.0 / 45.0)
    assert_allclose(
        rough.brdf(solar, observer, azimuth),
        smooth.brdf(solar, observer, azimuth),
    )
    assert_allclose(
        rough.projected_beaming_factor(*beaming_args),
        reference.projected_beaming_factor(*beaming_args),
    )
    assert_allclose(
        rough.shadowing_factor(solar, observer, azimuth),
        reference.shadowing_factor(solar, observer, azimuth),
    )


@pytest.mark.parametrize('coverage', [0.0, 0.3, 1.0])
def test_hemispherical_crater_effective_emissivity(
    material_type,
    coverage,
):
    material = material_type(
        100.0,
        emissivity=0.8,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 0.8 + 4.0 / 45.0 * coverage)
    assert material.emissivity == 0.8


def test_crater_emissivity_uses_spherical_cap_view_factor(material_type):
    # Cap area 2*pi*R*h divided by 4*pi*R**2 gives h/(2*R).
    height, radius, coverage = 0.2, 1.0, 0.6
    angle = np.arccos(1 - height / radius)
    material = material_type(
        100.0,
        emissivity=0.5,
        opening_angle=angle,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 49.0 / 95.0)


def test_unit_emissivity_stays_unity_with_crater_roughness(material_type):
    material = material_type(
        100.0,
        emissivity=1.0,
        opening_angle=np.pi / 2,
        covering_factor=1.0,
    )

    assert material.effective_emissivity == 1.0


@pytest.mark.parametrize(
    ('emissivity', 'angle', 'coverage'),
    [
        (1e-12, np.pi / 2, 1.0),
        (0.7, 1e-10, 1.0),
        (0.7, np.pi / 3, 0.4),
        (np.nextafter(1.0, 0.0), np.pi / 2, 1.0),
    ],
)
def test_effective_emissivity_matches_definition_and_bounds(
    material_type,
    emissivity,
    angle,
    coverage,
):
    material = material_type(
        100.0,
        emissivity=emissivity,
        opening_angle=angle,
        covering_factor=coverage,
    )
    s = np.sin(angle / 2.0) ** 2
    beta = emissivity * s / (1.0 - (1.0 - emissivity) * s)
    expected = emissivity * (
        1.0 - coverage + coverage * (1.0 - beta) / (1.0 - s)
    )

    assert_allclose(material.effective_emissivity, expected, atol=0.0)
    assert emissivity <= material.effective_emissivity <= 1.0


def test_replacing_emissivity_updates_effective_emissivity(material_type):
    material = material_type(
        100.0,
        emissivity=0.8,
        opening_angle=np.pi / 2,
        covering_factor=1.0,
    )
    updated = replace(material, emissivity=1.0)

    assert_allclose(material.effective_emissivity, 8.0 / 9.0)
    assert updated.effective_emissivity == 1.0


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('opening_angle', -0.1),
        ('opening_angle', np.nextafter(np.pi / 2, np.inf)),
        ('opening_angle', np.nan),
        ('opening_angle', np.inf),
        ('opening_angle', [0.1]),
        ('covering_factor', -0.1),
        ('covering_factor', np.nextafter(1.0, np.inf)),
        ('covering_factor', np.nan),
        ('covering_factor', np.inf),
        ('covering_factor', [0.1]),
        ('beaming_strength', 0.0),
        ('beaming_strength', -0.1),
        ('beaming_strength', np.nan),
        ('beaming_strength', np.inf),
        ('beaming_strength', [1.0]),
    ],
)
def test_material_rejects_invalid_crater_parameters(
    material_type,
    name,
    value,
):
    material = material_type(100.0)

    with pytest.raises(ValueError, match=name):
        material_type(100.0, **{name: value})
    with pytest.raises(ValueError, match=name):
        replace(material, **{name: value})


def test_crater_parameters_are_immutable_and_preserved(material_type):
    angle, coverage = np.array(np.pi / 2), np.array(0.5)
    strength = np.array(2.5)
    material = material_type(
        100.0,
        opening_angle=angle,
        covering_factor=coverage,
        beaming_strength=strength,
    )
    angle[...] = 0.0
    coverage[...] = 0.0
    strength[...] = 1.0

    updated = replace(material, thermal_inertia=200.0)

    assert isinstance(material.opening_angle, float)
    assert isinstance(material.covering_factor, float)
    assert updated.opening_angle == material.opening_angle == np.pi / 2
    assert updated.covering_factor == material.covering_factor == 0.5
    assert updated.beaming_strength == material.beaming_strength == 2.5
    for name in ('opening_angle', 'covering_factor', 'beaming_strength'):
        with pytest.raises(FrozenInstanceError):
            setattr(material, name, 0.0)


def test_crater_parameters_preserve_positional_lsl_arguments():
    material = LSLMaterial(
        100.0,
        2000.0,
        700.0,
        0.3,
        0.7,
        0.4,
        opening_angle=np.pi / 2,
        covering_factor=0.5,
    )

    assert material.lambert_fraction == 0.4
    assert_allclose(material.effective_emissivity, 259.0 / 340.0)


@pytest.mark.parametrize('coverage', [0.4, 1.0])
def test_crater_projected_beaming_weights_smooth_and_crater_areas(
    material_type,
    monkeypatch,
    coverage,
):
    crater = np.array([[0.0, 0.0], [0.6, 0.9], [0.4, 1.2]])
    evaluate = Mock(return_value=crater)
    compile_factor = Mock(return_value=evaluate)
    monkeypatch.setattr(
        surface,
        '_compile_projected_beaming_factor',
        compile_factor,
    )
    material = material_type(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
        beaming_strength=2.5,
    )
    solar_mu = np.array([0.2, 0.5, 0.9])
    observer_mu = np.array([-0.2, 0.3, 0.8])
    azimuth = np.array([-0.4, 0.0, 1.2])
    normalized_thermal_parameter = np.array([0.5, 1.0, 2.0])
    wavelength = np.array([5e-6, 10e-6])
    subsolar_temperature = 300.0
    smooth = np.array([[0.0, 0.0], [0.3, 0.3], [0.8, 0.8]])

    for _ in range(2):
        result = material.projected_beaming_factor(
            solar_mu,
            observer_mu,
            azimuth,
            normalized_thermal_parameter=normalized_thermal_parameter,
            wavelength=wavelength,
            subsolar_temperature=subsolar_temperature,
        )
        assert result.shape == (3, 2)
        assert_allclose(result, (1 - coverage) * smooth + coverage * crater)

    compile_factor.assert_called_once_with(0.6)
    assert evaluate.call_count == 2
    for actual, expected in zip(
        evaluate.call_args.args,
        (
            solar_mu,
            observer_mu,
            azimuth,
            4.0 * normalized_thermal_parameter / 2.5,
            wavelength,
            subsolar_temperature,
        ),
    ):
        assert_allclose(actual, expected)


@pytest.mark.parametrize('coverage', [0.4, 1.0])
def test_night_beaming_is_smooth_independently_of_crater_coverage(
    material_type,
    coverage,
):
    material = material_type(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
    )
    observer = np.array([-0.1, 0.0, 0.7])
    wavelength = np.array([5e-6, 10e-6])
    actual = material.projected_beaming_factor(
        np.array([[-0.2], [-0.8]]),
        observer,
        0.3,
        np.array([1.0]),
        wavelength,
        300.0,
    )

    assert actual.shape == (2, 3, 2)
    assert_allclose(
        actual,
        np.broadcast_to(np.array([0.0, 0.0, 0.7])[..., np.newaxis], (2, 3, 2)),
    )


@pytest.mark.parametrize(
    'angle, coverage',
    [(0.0, 0.7), (0.6, 0.0), (0.0, 0.0)],
)
def test_flat_or_uncovered_surface_skips_crater_calculation(
    material_type,
    monkeypatch,
    angle,
    coverage,
):
    compile_factor = Mock(
        side_effect=AssertionError('Crater must not be loaded'),
    )
    monkeypatch.setattr(
        surface,
        '_compile_projected_beaming_factor',
        compile_factor,
    )
    material = material_type(
        100.0,
        opening_angle=angle,
        covering_factor=coverage,
    )
    args = (
        np.array([0.2, 0.5, 0.9]),
        np.array([-0.2, 0.3, 0.8]),
        np.array([-0.4, 0.0, 1.2]),
        np.array([1.0]),
        np.array([5e-6, 10e-6]),
        300.0,
    )
    result = material.projected_beaming_factor(*args)

    assert result.shape == (3, 1)
    assert_array_equal(result, [[0.0], [0.3], [0.8]])
    compile_factor.assert_not_called()


@pytest.mark.parametrize('attribute', ['opening_angle', 'covering_factor'])
def test_replacing_roughness_with_zero_returns_smooth(
    material_type,
    attribute,
):
    material = material_type(
        100.0,
        opening_angle=0.4,
        covering_factor=0.7,
    )
    smooth = replace(material, **{attribute: 0.0})
    rough = replace(smooth, **{attribute: getattr(material, attribute)})
    args = (
        np.array([0.5]),
        np.array([0.7]),
        np.array([0.3]),
        np.array([1.0]),
        np.array([5e-6]),
        300.0,
    )

    assert_array_equal(smooth.projected_beaming_factor(*args), [[0.7]])
    assert_allclose(
        rough.projected_beaming_factor(*args),
        material.projected_beaming_factor(*args),
    )


def test_replacing_crater_angle_rebuilds_projected_beaming(material_type):
    material = material_type(
        100.0,
        opening_angle=0.4,
        covering_factor=1.0,
        beaming_strength=2.0,
    )
    updated = replace(material, opening_angle=1.2)
    wavelength = np.array([5e-6, 10e-6])
    args = (
        np.array([0.5]),
        np.array([0.7]),
        np.array([0.3]),
        np.array([1.0]),
        wavelength,
        300.0,
    )

    expected = surface._compile_projected_beaming_factor(1.2)(
        *args[:3],
        4.0 * args[3] / material.beaming_strength,
        *args[4:],
    )
    assert_allclose(updated.projected_beaming_factor(*args), expected)
    assert not np.allclose(material.projected_beaming_factor(*args), expected)
    assert material == replace(material)


@pytest.mark.parametrize('coverage', [0.0, 0.4, 1.0])
def test_crater_surface_broadcasts_direction_axes(material_type, coverage):
    material = material_type(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
    )
    solar_mu = np.array([[0.2], [0.8]])
    observer_mu = np.array([0.1, 0.5, 0.9])
    wavelength = np.array([5e-6, 10e-6])
    actual = material.projected_beaming_factor(
        solar_mu,
        observer_mu,
        0.3,
        np.array([1.0]),
        wavelength,
        300.0,
    )
    expected = np.stack([
        material.projected_beaming_factor(
            solar,
            observer_mu,
            0.3,
            np.array([1.0]),
            wavelength,
            300.0,
        )
        for solar in solar_mu[:, 0]
    ])

    assert actual.shape == (2, 3, 1 if coverage == 0.0 else 2)
    assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ('observer_mu', 'expected'),
    [
        (0.5, np.array([[0.5]])),
        (np.array([]), np.empty((0, 1))),
        (
            np.array([-0.3, 0.0, 0.5, 1.0]),
            np.array([[0.0], [0.0], [0.5], [1.0]]),
        ),
    ],
    ids=['scalar', 'empty', 'visible-and-hidden'],
)
def test_smooth_projected_beaming_returns_emergence_cosines(
    observer_mu,
    expected,
):
    result = SmoothSurface().projected_beaming_factor(
        np.zeros_like(observer_mu),
        observer_mu,
        np.zeros_like(observer_mu),
        np.array([1.0]),
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert result.shape == expected.shape
    assert_array_equal(result, expected)


def test_smooth_projected_beaming_broadcasts_over_wavelengths():
    factor = SmoothSurface().projected_beaming_factor(
        np.ones(2),
        np.array([0.25, 0.75]),
        np.zeros(2),
        np.array([1.0]),
        np.array([5e-6, 10e-6, 20e-6]),
        300.0,
    )
    spectral_radiance = np.array([2.0, 4.0, 8.0])

    assert_array_equal(
        factor * spectral_radiance,
        [[0.5, 1.0, 2.0], [1.5, 3.0, 6.0]],
    )


def test_smooth_projected_beaming_broadcasts_direction_axes():
    actual = SmoothSurface().projected_beaming_factor(
        np.ones((2, 1)),
        np.array([0.1, 0.5, 0.9]),
        0.3,
        np.array([1.0]),
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert actual.shape == (2, 3, 1)
    assert_array_equal(actual[..., 0], [[0.1, 0.5, 0.9], [0.1, 0.5, 0.9]])


@pytest.mark.parametrize('subsolar_temperature', [0.0, -10.0, 300.0])
def test_smooth_projected_beaming_is_independent_of_subsolar_temperature(
    subsolar_temperature,
):
    actual = SmoothSurface().projected_beaming_factor(
        0.4,
        np.array([-0.2, 0.5, 0.9]),
        0.3,
        np.array([1.0]),
        np.array([5e-6, 10e-6]),
        subsolar_temperature,
    )

    assert actual.shape == (3, 1)
    assert_array_equal(actual[..., 0], [0.0, 0.5, 0.9])


@pytest.mark.parametrize('coverage', [0.0, 1.0])
def test_crater_surface_pairs_scalar_directions_with_facet_parameters(
    material_type,
    coverage,
):
    material = material_type(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
    )
    normalized_thermal_parameter = np.array([0.1, 1.0, 10.0])
    wavelength = np.array([5e-6, 10e-6])

    actual = material.projected_beaming_factor(
        0.4,
        0.7,
        0.3,
        normalized_thermal_parameter,
        wavelength,
        300.0,
    )
    expected = np.concatenate([
        material.projected_beaming_factor(
            0.4,
            0.7,
            0.3,
            np.array([theta]),
            wavelength,
            300.0,
        )
        for theta in normalized_thermal_parameter
    ])

    assert actual.shape == (3, 1 if coverage == 0.0 else 2)
    assert_allclose(actual, expected)
    if coverage > 0.0:
        assert not np.allclose(actual[0], actual[-1])


def test_smooth_surface_retains_facet_axis_with_scalar_directions():
    actual = SmoothSurface().projected_beaming_factor(
        0.4,
        0.7,
        0.3,
        np.array([0.1, 1.0, 10.0]),
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert actual.shape == (3, 1)
    assert_array_equal(actual, np.full((3, 1), 0.7))
