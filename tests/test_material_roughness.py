"""Checks for spherical-crater roughness and its material interface."""

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import LambertMaterial, LommelSeeligerMaterial, LSLMaterial
from astris.material import (
    BaseMaterial, LambertBRDF, LommelSeeligerBRDF, LSLBRDF, SmoothSurface,
)


@pytest.fixture(params=[LambertMaterial, LommelSeeligerMaterial, LSLMaterial])
def material_type(request):
    """Reflection materials sharing the crater roughness parameters."""

    return request.param


@pytest.mark.parametrize(
    'brdf_type', [LambertBRDF, LommelSeeligerBRDF, LSLBRDF],
)
@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_smooth_surface_returns_intrinsic_emissivity(brdf_type, emissivity):
    @dataclass(frozen=True)
    class SmoothMaterial(brdf_type, SmoothSurface, BaseMaterial):
        pass

    material = SmoothMaterial(100.0, emissivity=emissivity)
    updated = replace(material, emissivity=0.5)

    assert material.effective_emissivity == emissivity
    assert updated.effective_emissivity == 0.5


def test_material_defaults_to_a_smooth_surface(material_type):
    material = material_type(100.0)

    assert material.opening_angle == 0.0
    assert material.covering_factor == 0.0
    assert material.effective_emissivity == material.emissivity


@pytest.mark.parametrize('coverage', [0.0, 0.3, 1.0])
def test_hemispherical_crater_effective_emissivity(
    material_type, coverage,
):
    material = material_type(
        100.0, emissivity=0.8, opening_angle=np.pi / 2,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 0.8 + 4.0 / 45.0 * coverage)
    assert material.emissivity == 0.8


def test_crater_emissivity_uses_spherical_cap_view_factor(material_type):
    # Cap area 2*pi*R*h divided by 4*pi*R**2 gives h/(2*R).
    height, radius, coverage = 0.2, 1.0, 0.6
    angle = np.arccos(1 - height / radius)
    material = material_type(
        100.0, emissivity=0.5, opening_angle=angle,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 49.0 / 95.0)


def test_unit_emissivity_stays_unity_with_crater_roughness(material_type):
    material = material_type(
        100.0, emissivity=1.0, opening_angle=np.pi / 2,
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
    material_type, emissivity, angle, coverage,
):
    material = material_type(
        100.0, emissivity=emissivity, opening_angle=angle,
        covering_factor=coverage,
    )
    s = np.sin(angle / 2.0)**2
    beta = emissivity * s / (1.0 - (1.0 - emissivity) * s)
    expected = emissivity * (
        1.0 - coverage + coverage * (1.0 - beta) / (1.0 - s)
    )

    assert_allclose(material.effective_emissivity, expected, atol=0.0)
    assert emissivity <= material.effective_emissivity <= 1.0


def test_replacing_emissivity_updates_effective_emissivity(material_type):
    material = material_type(
        100.0, emissivity=0.8, opening_angle=np.pi / 2,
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
    ],
)
def test_material_rejects_invalid_crater_parameters(
    material_type, name, value,
):
    material = material_type(100.0)

    with pytest.raises(ValueError, match=name):
        material_type(100.0, **{name: value})
    with pytest.raises(ValueError, match=name):
        replace(material, **{name: value})


def test_crater_parameters_are_immutable_and_preserved(material_type):
    angle, coverage = np.array(np.pi / 2), np.array(0.5)
    material = material_type(
        100.0, opening_angle=angle, covering_factor=coverage,
    )
    angle[...] = 0.0
    coverage[...] = 0.0

    updated = replace(material, thermal_inertia=200.0)

    assert isinstance(material.opening_angle, float)
    assert isinstance(material.covering_factor, float)
    assert updated.opening_angle == material.opening_angle == np.pi / 2
    assert updated.covering_factor == material.covering_factor == 0.5
    for name in ('opening_angle', 'covering_factor'):
        with pytest.raises(FrozenInstanceError):
            setattr(material, name, 0.0)


def test_crater_parameters_preserve_positional_lsl_arguments():
    material = LSLMaterial(
        100.0, 2000.0, 700.0, 0.3, 0.7, 0.4,
        opening_angle=np.pi / 2, covering_factor=0.5,
    )

    assert material.lambert_fraction == 0.4
    assert_allclose(material.effective_emissivity, 259.0 / 340.0)


@pytest.mark.parametrize(
    'surface_type',
    [SmoothSurface, LambertMaterial, LommelSeeligerMaterial, LSLMaterial],
)
@pytest.mark.parametrize(
    ('solar_mu', 'observer_mu', 'azimuth', 'shape'),
    [
        (np.array(1.0), np.array(0.5), np.array(0.2), ()),
        (np.empty((1, 0)), np.ones((2, 1)), np.empty((1, 0)), (2, 0)),
        (
            np.array([[-0.2], [0.7]]), np.array([0.1, 0.5, 0.9]),
            np.zeros(3), (2, 3),
        ),
    ],
    ids=['scalar', 'empty', 'broadcast'],
)
def test_surface_beaming_is_unity_with_broadcast_shape(
    surface_type, solar_mu, observer_mu, azimuth, shape,
):
    surface = (
        SmoothSurface() if surface_type is SmoothSurface else surface_type(
            100.0, opening_angle=np.pi / 2, covering_factor=0.5,
        )
    )
    result = surface.beaming_factor(solar_mu, observer_mu, azimuth)

    assert isinstance(result, np.ndarray)
    assert result.shape == shape
    assert_array_equal(result, np.ones(shape))
