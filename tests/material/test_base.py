"""Checks for material parameters, immutability, and abstract contracts."""

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest

from neastris import (
    BaseMaterial,
    LambertMaterial,
    LommelSeeligerMaterial,
    LSLMaterial,
)
from neastris.material import LambertBRDF, SmoothSurface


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
    [
        'thermal_inertia',
        'albedo',
        'emissivity',
        'density',
        'specific_heat_capacity',
        'new_attribute',
    ],
)
def test_material_attributes_are_immutable(material_type, attribute):
    material = material_type(100.0)
    with pytest.raises(FrozenInstanceError):
        setattr(material, attribute, 0.5)
    with pytest.raises(FrozenInstanceError):
        delattr(material, attribute)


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
    expected = LSLMaterial(**{
        name: float(value) for name, value in arguments.items()
    })
    for value in arguments.values():
        value[...] = 0.0
    assert material == expected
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


def test_base_material_requires_a_projected_beaming_law():
    @dataclass(frozen=True)
    class MaterialWithoutBeaming(LambertBRDF, BaseMaterial):
        @property
        def effective_emissivity(self):
            return self.emissivity

    with pytest.raises(TypeError, match='projected_beaming_factor'):
        MaterialWithoutBeaming(100.0)
