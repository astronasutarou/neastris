"""Checks for validated immutable updates of concrete material parameters."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import LambertMaterial, LommelSeeligerMaterial, LSLMaterial


@pytest.mark.parametrize(
    'material_type',
    [LambertMaterial, LommelSeeligerMaterial, LSLMaterial],
)
def test_material_update_preserves_type_and_unmodified_properties(
    material_type,
):
    original = material_type(
        100.0,
        albedo=0.2,
        emissivity=0.8,
        density=600.0,
    )

    updated = original.with_updated_params(thermal_inertia=250.0, albedo=0.1)

    assert type(updated) is material_type
    assert updated is not original
    assert updated.thermal_inertia == 250.0
    assert updated.albedo == 0.1
    assert updated.emissivity == original.emissivity
    assert updated.density == original.density
    assert original.thermal_inertia == 100.0
    assert original.albedo == 0.2


def test_material_update_accepts_brdf_mixin_parameter():
    original = LSLMaterial(100.0, albedo=0.2, lambert_fraction=0.2)
    updated = original.with_updated_params(lambert_fraction=0.8)
    directions = (np.array([0.2, 0.8]), np.array([0.5, 0.6]), np.zeros(2))
    expected = LSLMaterial(100.0, albedo=0.2, lambert_fraction=0.8)

    assert_allclose(updated.brdf(*directions), expected.brdf(*directions))
    assert not np.allclose(
        updated.brdf(*directions),
        original.brdf(*directions),
    )
    assert original.lambert_fraction == 0.2


def test_material_update_accepts_custom_subclass_parameter():
    @dataclass(frozen=True)
    class ScaledLambertMaterial(LambertMaterial):
        reflectance_scale: float = 1.0

        def brdf(self, mu_in, mu_out, azimuth):
            return self.reflectance_scale * super().brdf(
                mu_in,
                mu_out,
                azimuth,
            )

    original = ScaledLambertMaterial(
        100.0,
        albedo=0.2,
        reflectance_scale=0.5,
    )
    updated = original.with_updated_params(reflectance_scale=2.0)
    directions = (np.array([0.4]), np.array([0.7]), np.zeros(1))

    assert type(updated) is ScaledLambertMaterial
    assert_allclose(
        updated.brdf(*directions),
        4.0 * original.brdf(*directions),
    )
    assert original.reflectance_scale == 0.5


def test_material_update_validates_parameters():
    original = LambertMaterial(100.0)

    with pytest.raises(ValueError, match='thermal_inertia'):
        original.with_updated_params(thermal_inertia=0.0)

    assert original.thermal_inertia == 100.0


@pytest.mark.parametrize('parameter', ['unknown', '_shadowing_factor'])
@pytest.mark.parametrize('value', [None, 0.5])
def test_material_update_rejects_unknown_and_nonconstructor_parameters(
    parameter,
    value,
):
    original = LambertMaterial(100.0)

    with pytest.raises(TypeError, match=parameter):
        original.with_updated_params(**{parameter: value})


@pytest.mark.parametrize(
    'options',
    [{}, {'albedo': None, 'opening_angle': None}],
)
def test_material_update_ignores_none_and_preserves_unchanged_instance(
    options,
):
    original = LambertMaterial(100.0, albedo=0.2)

    assert original.with_updated_params(**options) is original
    updated = original.with_updated_params(albedo=None, thermal_inertia=200.0)
    assert updated.thermal_inertia == 200.0
    assert updated.albedo == 0.2


@pytest.mark.parametrize(
    'options',
    [{'emissivity': 0.6}, {'opening_angle': 0.7}],
)
def test_material_update_rebuilds_crater_reflection_model(
    crater_coefficients,
    options,
):
    parameters = {
        'thermal_inertia': 100.0,
        'albedo': 0.2,
        'emissivity': 0.8,
        'opening_angle': 0.4,
        'covering_factor': 0.7,
    }
    original = LambertMaterial(**parameters)
    updated = original.with_updated_params(**options)
    expected = LambertMaterial(**(parameters | options))
    arguments = (
        np.array([100.0, 200.0]),
        np.array([0.4, 0.7]),
        np.array([0.5, 0.8]),
        np.array([0.3, 1.0]),
    )

    assert_allclose(
        updated.reflected_radiance(*arguments),
        expected.reflected_radiance(*arguments),
    )
    assert not np.allclose(
        updated.reflected_radiance(*arguments),
        original.reflected_radiance(*arguments),
    )
    assert original.emissivity == 0.8
    assert original.opening_angle == 0.4
