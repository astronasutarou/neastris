"""Checks for surface composition, roughness parameters, and emissivity."""

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import LambertMaterial, LommelSeeligerMaterial, LSLMaterial
from neastris.material import (
    BaseMaterial,
    LambertBRDF,
    LommelSeeligerBRDF,
    LSLBRDF,
    SmoothSurface,
)


pytestmark = pytest.mark.usefixtures('crater_coefficients')


def test_smooth_surface_returns_intrinsic_emissivity():
    emissivity = 0.7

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
    solar = np.array([0.2, 0.5, 0.9])
    observer = np.array([0.3, 0.6, 0.9])
    azimuth = np.array([-0.4, 0.0, 1.2])

    assert smooth.effective_emissivity == 0.8
    assert_allclose(rough.effective_emissivity, 0.8 + 0.4 * 4.0 / 45.0)
    assert_allclose(
        rough.brdf(solar, observer, azimuth),
        smooth.brdf(solar, observer, azimuth),
    )


@pytest.mark.parametrize('coverage', [0.0, 0.3, 1.0])
def test_hemispherical_crater_effective_emissivity(
    coverage,
):
    material = LambertMaterial(
        100.0,
        emissivity=0.8,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 0.8 + 4.0 / 45.0 * coverage)
    assert material.emissivity == 0.8


def test_crater_emissivity_uses_spherical_cap_view_factor():
    # Cap area 2*pi*R*h divided by 4*pi*R**2 gives h/(2*R).
    height, radius, coverage = 0.2, 1.0, 0.6
    angle = np.arccos(1 - height / radius)
    material = LambertMaterial(
        100.0,
        emissivity=0.5,
        opening_angle=angle,
        covering_factor=coverage,
    )

    assert_allclose(material.effective_emissivity, 49.0 / 95.0)


@pytest.mark.parametrize(
    ('emissivity', 'angle', 'coverage'),
    [
        (1.0, np.pi / 2, 1.0),
        (1e-12, np.pi / 2, 1.0),
        (0.7, 1e-10, 1.0),
        (0.7, np.pi / 3, 0.4),
        (np.nextafter(1.0, 0.0), np.pi / 2, 1.0),
    ],
)
def test_effective_emissivity_matches_definition_and_bounds(
    emissivity,
    angle,
    coverage,
):
    material = LambertMaterial(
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


def test_replacing_emissivity_updates_effective_emissivity():
    material = LambertMaterial(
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
    name,
    value,
):
    with pytest.raises(ValueError, match=name):
        LambertMaterial(100.0, **{name: value})


def test_crater_parameters_are_immutable_and_preserved():
    angle, coverage = np.array(np.pi / 2), np.array(0.5)
    strength = np.array(2.5)
    material = LambertMaterial(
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


def test_invalid_roughness_replacement_preserves_original():
    material = LambertMaterial(100.0, opening_angle=0.4, covering_factor=0.7)

    with pytest.raises(ValueError, match='opening_angle'):
        replace(material, opening_angle=-0.1)

    assert material.opening_angle == 0.4
    assert material.covering_factor == 0.7
