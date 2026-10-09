"""Checks for material parameters that keep thermal response defined."""

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astris import (
    BaseMaterial, LambertMaterial, LommelSeeligerMaterial, LSLMaterial,
)
from astris.material import LambertBRDF, SmoothSurface


LS_MEAN_REFLECTANCE = 2.0 * (1.0 - np.log(2.0)) / 3.0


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
def test_material_rejects_invalid_replacements_without_changing_value(
    attribute, value
):
    material = LambertMaterial(100.0)
    previous = getattr(material, attribute)

    with pytest.raises(ValueError, match=attribute):
        replace(material, **{attribute: value})

    assert getattr(material, attribute) == previous


def test_material_allows_replacement_and_unit_emissivity():
    material = LambertMaterial(100.0, emissivity=1.0, albedo=0.0)
    updated = replace(
        material, thermal_inertia=250.0, albedo=0.5, emissivity=0.5
    )

    assert updated.thermal_inertia == 250.0
    assert updated.emissivity == 0.5
    assert updated.albedo == 0.5
    assert material == LambertMaterial(100.0, emissivity=1.0, albedo=0.0)


@pytest.mark.parametrize(
    'material_type', [LambertMaterial, LommelSeeligerMaterial, LSLMaterial]
)
@pytest.mark.parametrize(
    'attribute',
    ['thermal_inertia', 'albedo', 'emissivity', 'density',
     'specific_heat_capacity', 'new_attribute'],
)
def test_material_attributes_are_immutable(material_type, attribute):
    material = material_type(100.0)
    with pytest.raises(FrozenInstanceError):
        setattr(material, attribute, 0.5)
    with pytest.raises(FrozenInstanceError):
        delattr(material, attribute)


def test_lsl_fraction_is_immutable_and_preserved_by_replacement():
    material = LSLMaterial(100.0, lambert_fraction=0.4)
    with pytest.raises(FrozenInstanceError):
        material.lambert_fraction = 0.2
    updated = replace(material, thermal_inertia=200.0)
    assert isinstance(updated, LSLMaterial)
    assert updated.lambert_fraction == material.lambert_fraction


def test_material_copies_scalar_array_values():
    arguments = {
        'thermal_inertia': np.array(100.0),
        'specific_heat_capacity': np.array(2000.0),
        'density': np.array(700.0),
        'albedo': np.array(0.3),
        'emissivity': np.array(0.7),
        'lambert_fraction': np.array(0.1),
    }
    material = LSLMaterial(**arguments)
    for value in arguments.values():
        value[...] = 0.0
    assert material == LSLMaterial(100.0, lambert_fraction=0.1)
    assert all(
        isinstance(getattr(material, name), float) for name in arguments
    )


@pytest.mark.parametrize('albedo', [0.0, np.nextafter(1.0, 0.0)])
def test_material_accepts_albedo_boundaries(
    albedo,
):
    material = LambertMaterial(100.0, albedo=albedo)
    assert material.albedo == albedo


@pytest.mark.parametrize(
    ('mixin', 'missing'),
    [(SmoothSurface, 'brdf'), (LambertBRDF, 'effective_emissivity')],
)
def test_base_material_requires_reflection_and_surface_models(mixin, missing):
    @dataclass(frozen=True)
    class IncompleteMaterial(mixin, BaseMaterial):
        pass

    with pytest.raises(TypeError, match=missing):
        IncompleteMaterial(100.0)


def test_base_material_requires_a_beaming_law():
    @dataclass(frozen=True)
    class MaterialWithoutBeaming(LambertBRDF, BaseMaterial):
        @property
        def effective_emissivity(self):
            return self.emissivity

    with pytest.raises(TypeError, match='beaming_factor'):
        MaterialWithoutBeaming(100.0)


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
    φ = np.array(0.5)

    result = material.brdf(μ_in, μ_out, φ)

    assert isinstance(result, np.ndarray)
    assert result.shape == expected_shape
    assert_allclose(result, 0.4 / np.pi)

    material = replace(material, albedo=0.0)
    assert_allclose(material.brdf(μ_in, μ_out, φ), 0.0)


def test_lsl_material_default_fraction_and_brdf():
    material = LSLMaterial(100.0, albedo=0.4)

    result = material.brdf(np.array(1.0), np.array(1.0), np.array(0.5))

    assert material.lambert_fraction == 0.1
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert_allclose(
        result, (0.4 / np.pi)
        * (0.1 + 0.9 / (8.0 * LS_MEAN_REFLECTANCE)),
    )


@pytest.mark.parametrize('fraction', [0.0, 0.1, 0.4, 1.0])
def test_lsl_brdf_mixes_the_two_reflection_laws(fraction):
    material = LSLMaterial(100.0, albedo=0.4, lambert_fraction=fraction)
    μ_in = np.array([[0.25], [0.75]])
    μ_out = np.array([0.25, 0.75])
    φ = np.array([-0.3, 0.4])
    lambert = LambertMaterial(100.0, albedo=0.4).brdf(μ_in, μ_out, φ)
    lommel_seeliger = LommelSeeligerMaterial(100.0, albedo=0.4).brdf(
        μ_in, μ_out, φ,
    )

    result = material.brdf(μ_in, μ_out, φ)

    assert result.shape == (2, 2)
    assert_allclose(
        result, fraction * lambert + (1.0 - fraction) * lommel_seeliger
    )
    assert_allclose(result, material.brdf(μ_out, μ_in, -φ))


@pytest.mark.parametrize('fraction', [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_lsl_material_rejects_invalid_lambert_fraction(fraction):
    with pytest.raises(ValueError, match='lambert_fraction'):
        LSLMaterial(100.0, lambert_fraction=fraction)

    material = LSLMaterial(100.0)
    previous = material.lambert_fraction
    with pytest.raises(ValueError, match='lambert_fraction'):
        replace(material, lambert_fraction=fraction)
    assert material.lambert_fraction == previous


def test_lsl_material_can_switch_between_pure_reflection_laws():
    material = LSLMaterial(100.0, albedo=0.4)
    μ = np.array(1.0)
    material = replace(material, lambert_fraction=0.0)
    assert_allclose(
        material.brdf(μ, μ, np.array(0.5)),
        0.4 / (8.0 * np.pi * LS_MEAN_REFLECTANCE),
    )

    material = replace(material, lambert_fraction=1.0)
    zeros = np.zeros((2, 3))
    # The pure Lambert case does not evaluate the singular LS component.
    with np.errstate(all='raise'):
        result = material.brdf(zeros, zeros, zeros)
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
    φ = np.array(0.5)

    result = material.brdf(μ_in, μ_out, φ)

    assert isinstance(result, np.ndarray)
    assert result.shape == expected.shape
    assert_allclose(result, expected / LS_MEAN_REFLECTANCE)
    assert_allclose(result, material.brdf(μ_out, μ_in, -φ))

    material = replace(material, albedo=0.0)
    assert_allclose(material.brdf(μ_in, μ_out, φ), 0.0)


@pytest.mark.parametrize(
    ('material_type', 'options', 'expected'),
    [
        (LambertMaterial, {}, 0.4 / np.pi),
        (LommelSeeligerMaterial, {}, 0.4 / (4 * np.pi * LS_MEAN_REFLECTANCE)),
        (
            LSLMaterial, {'lambert_fraction': 0.4},
            (0.4 / np.pi) * (0.4 + 0.6 / (4 * LS_MEAN_REFLECTANCE)),
        ),
        (LSLMaterial, {'lambert_fraction': 1.0}, 0.4 / np.pi),
    ],
)
@pytest.mark.parametrize(
    'φ', [np.array(-0.5), np.linspace(-np.pi, np.pi, 5), np.empty((1, 0))],
    ids=['scalar', 'multiple-azimuths', 'empty'],
)
def test_brdf_ignores_azimuth_values_and_broadcasts_their_shape(
    material_type, options, expected, φ,
):
    material = material_type(100.0, albedo=0.4, **options)

    result = material.brdf(np.array(0.25), np.array(0.75), φ)

    assert isinstance(result, np.ndarray)
    assert result.shape == φ.shape
    assert_allclose(result, expected)


@pytest.mark.parametrize(
    'material_type', [LommelSeeligerMaterial, LSLMaterial]
)
def test_normalized_ls_material_preserves_default_albedo(material_type):
    material = material_type(100.0)

    assert material.albedo == 0.3
    assert material.albedo / LS_MEAN_REFLECTANCE > 1.0


@pytest.mark.parametrize(
    ('material_type', 'options', 'limit'),
    [
        (LommelSeeligerMaterial, {}, 2.0 * LS_MEAN_REFLECTANCE),
        (
            LSLMaterial, {'lambert_fraction': 0.0},
            2.0 * LS_MEAN_REFLECTANCE,
        ),
        (
            LSLMaterial, {'lambert_fraction': 0.1},
            1.0 / (0.1 + 0.9 / (2.0 * LS_MEAN_REFLECTANCE)),
        ),
        (
            LSLMaterial, {'lambert_fraction': 0.8},
            1.0 / (0.8 + 0.2 / (2.0 * LS_MEAN_REFLECTANCE)),
        ),
        (LSLMaterial, {'lambert_fraction': 1.0}, 1.0),
    ],
)
def test_normalized_ls_material_warns_above_directional_reflectance_limit(
    material_type, options, limit,
):
    allowed = np.nextafter(limit, 0.0) if limit == 1.0 else limit
    material = material_type(100.0, albedo=allowed, **options)
    above_limit = np.nextafter(limit, np.inf)

    assert material.albedo == allowed
    if limit == 1.0:
        with pytest.raises(ValueError, match='albedo'):
            material_type(100.0, albedo=above_limit, **options)
        return

    with pytest.warns(UserWarning, match='reflectance can exceed one'):
        warned = material_type(100.0, albedo=above_limit, **options)
    with pytest.warns(UserWarning, match='reflectance can exceed one'):
        updated = replace(material, albedo=above_limit)

    assert warned.albedo == above_limit
    assert updated.albedo == above_limit
    assert np.all(np.isfinite(warned.brdf(
        np.array(1.0), np.array(1.0), np.array(0.5),
    )))
    assert material.albedo == allowed


def test_lsl_fraction_update_warns_about_directional_reflectance():
    material = LSLMaterial(100.0, albedo=0.7, lambert_fraction=0.8)

    with pytest.warns(UserWarning, match='reflectance can exceed one'):
        updated = replace(material, lambert_fraction=0.0)

    assert updated.lambert_fraction == 0.0
    assert updated.albedo == 0.7
    assert material.lambert_fraction == 0.8
    assert material.albedo == 0.7
