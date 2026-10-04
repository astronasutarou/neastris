"""Checks for material parameters that keep thermal response defined."""

import numpy as np
import pytest

from astris import Material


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
        Material(**arguments)


@pytest.mark.parametrize(('attribute', 'value'), INVALID_MATERIAL_VALUES)
def test_material_rejects_invalid_updates_without_changing_value(
    attribute, value
):
    material = Material(100.0)
    previous = getattr(material, attribute)

    with pytest.raises(ValueError, match=attribute):
        setattr(material, attribute, value)

    assert getattr(material, attribute) == previous


def test_material_allows_valid_updates_and_unit_emissivity():
    material = Material(100.0, emissivity=1.0, albedo=0.0)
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
    material = Material(100.0, albedo=albedo)
    assert material.albedo == albedo

    material.albedo = 0.3
    material.albedo = albedo
    assert material.albedo == albedo
