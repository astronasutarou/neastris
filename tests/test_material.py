"""Checks for material parameters that keep thermal response defined."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astris import (
    BaseMaterial, LambertMaterial, LommelSeeligerMaterial, LSLMaterial,
)


INVALID_MATERIAL_VALUES = [
    ('thermal_inertia', 0.0),
    ('thermal_inertia', -1.0),
    ('thermal_inertia', np.nan),
    ('thermal_inertia', np.inf),
    ('thermal_inertia', -np.inf),
    ('albedo', -1.0),
    ('albedo', 1.0),
    ('albedo', 1.1),
    ('albedo', np.nan),
    ('albedo', np.inf),
    ('albedo', -np.inf),
    ('emissivity', 0.0),
    ('emissivity', -1.0),
    ('emissivity', 1.1),
    ('emissivity', np.nan),
    ('emissivity', np.inf),
]


@pytest.mark.parametrize(('attribute', 'value'), INVALID_MATERIAL_VALUES)
def test_material_rejects_invalid_values_at_construction(attribute, value):
    arguments = {'thermal_inertia': 100.0, attribute: value}
    with pytest.raises(ValueError, match=attribute):
        LambertMaterial(**arguments)


@pytest.mark.parametrize(('attribute', 'value'), INVALID_MATERIAL_VALUES)
def test_material_rejects_invalid_updates_without_changing_value(
    attribute, value
):
    material = LambertMaterial(100.0)
    previous = getattr(material, attribute)

    with pytest.raises(ValueError, match=attribute):
        setattr(material, attribute, value)

    assert getattr(material, attribute) == previous


def test_material_allows_valid_updates_and_unit_emissivity():
    material = LambertMaterial(100.0, emissivity=1.0, albedo=0.0)
    material.thermal_inertia = 250.0
    material.albedo = 0.5
    material.emissivity = 0.5

    assert material.thermal_inertia == 250.0
    assert material.emissivity == 0.5
    assert material.albedo == 0.5


@pytest.mark.parametrize('albedo', [0.0, np.nextafter(1.0, 0.0)])
def test_material_accepts_albedo_boundaries_at_construction_and_assignment(
    albedo,
):
    material = LambertMaterial(100.0, albedo=albedo)
    assert material.albedo == albedo

    material.albedo = 0.3
    material.albedo = albedo
    assert material.albedo == albedo


def test_base_material_requires_a_reflection_law():
    with pytest.raises(TypeError, match='brdf'):
        BaseMaterial(100.0)


@pytest.mark.parametrize(
    ('incidence_shape', 'emergence_shape', 'expected_shape'),
    [
        ((), (), ()),
        ((3,), (), (3,)),
        ((2, 1), (3,), (2, 3)),
        ((1, 0), (2, 1), (2, 0)),
    ],
)
def test_lambert_brdf_is_constant_with_broadcast_shape(
    incidence_shape, emergence_shape, expected_shape,
):
    material = LambertMaterial(100.0, albedo=0.4)
    μ_in = np.full(incidence_shape, 0.2)
    μ_out = np.full(emergence_shape, 0.8)

    result = material.brdf(μ_in, μ_out)

    assert isinstance(result, np.ndarray)
    assert result.shape == expected_shape
    assert_allclose(result, 0.4 / np.pi)

    material.albedo = 0.0
    assert_allclose(material.brdf(μ_in, μ_out), 0.0)


def test_lsl_material_defaults_to_ten_percent_lambert():
    material = LSLMaterial(100.0, albedo=0.4)

    result = material.brdf(np.array(1.0), np.array(1.0))

    assert material.lambert_fraction == 0.1
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert_allclose(result, (0.4 / np.pi) * (0.1 + 0.9 / 8.0))


@pytest.mark.parametrize('fraction', [0.0, 0.1, 0.4, 1.0])
def test_lsl_brdf_mixes_the_two_reflection_laws(fraction):
    material = LSLMaterial(100.0, albedo=0.4, lambert_fraction=fraction)
    μ_in = np.array([[0.25], [0.75]])
    μ_out = np.array([0.25, 0.75])
    lambert = LambertMaterial(100.0, albedo=0.4).brdf(μ_in, μ_out)
    lommel_seeliger = LommelSeeligerMaterial(100.0, albedo=0.4).brdf(
        μ_in, μ_out
    )

    result = material.brdf(μ_in, μ_out)

    assert result.shape == (2, 2)
    assert_allclose(
        result, fraction * lambert + (1.0 - fraction) * lommel_seeliger
    )
    assert_allclose(result, material.brdf(μ_out, μ_in))


@pytest.mark.parametrize('fraction', [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_lsl_material_rejects_invalid_lambert_fraction(fraction):
    with pytest.raises(ValueError, match='lambert_fraction'):
        LSLMaterial(100.0, lambert_fraction=fraction)

    material = LSLMaterial(100.0)
    with pytest.raises(ValueError, match='lambert_fraction'):
        material.lambert_fraction = fraction
    assert material.lambert_fraction == 0.1


def test_lsl_material_can_switch_between_pure_reflection_laws():
    material = LSLMaterial(100.0, albedo=0.4)
    μ = np.array(1.0)
    material.lambert_fraction = 0.0
    assert_allclose(material.brdf(μ, μ), 0.4 / (8.0 * np.pi))

    material.lambert_fraction = 1.0
    zeros = np.zeros((2, 3))
    # The pure Lambert case does not evaluate the singular LS component.
    with np.errstate(all='raise'):
        result = material.brdf(zeros, zeros)
    assert_allclose(result, np.full((2, 3), 0.4 / np.pi))


@pytest.mark.parametrize(
    ('μ_in', 'μ_out', 'expected'),
    [
        (np.array(1.0), np.array(1.0), np.array(0.4 / (8.0 * np.pi))),
        (
            np.array([0.0, 0.25, 1.0]), np.array([1.0, 0.75, 0.0]),
            np.full(3, 0.4 / (4.0 * np.pi)),
        ),
        (
            np.array([[0.25], [0.75]]), np.array([0.25, 0.75]),
            (0.4 / np.pi) * np.array([[0.5, 0.25], [0.25, 1.0 / 6.0]]),
        ),
        (np.empty((1, 0)), np.ones((2, 1)), np.empty((2, 0))),
    ],
    ids=['scalar', 'grazing-and-unequal-angles', 'broadcast', 'empty'],
)
def test_lommel_seeliger_brdf(μ_in, μ_out, expected):
    material = LommelSeeligerMaterial(100.0, albedo=0.4)

    result = material.brdf(μ_in, μ_out)

    assert isinstance(result, np.ndarray)
    assert result.shape == expected.shape
    assert_allclose(result, expected)
    assert_allclose(result, material.brdf(μ_out, μ_in))

    material.albedo = 0.0
    assert_allclose(material.brdf(μ_in, μ_out), 0.0)
