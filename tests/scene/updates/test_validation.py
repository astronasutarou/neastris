"""Scene-owned validation and dispatch to Body and Material validation."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neastris import LambertMaterial


@pytest.mark.parametrize(
    'parameters, error, message',
    [
        ({'body': 1.0}, TypeError, 'Body instance'),
        ({'material': LambertMaterial}, TypeError, 'BaseMaterial instance'),
        (
            {'material': LambertMaterial(100.0), 'albedo': 0.2},
            ValueError,
            'cannot both',
        ),
        (
            {'material': LambertMaterial(100.0), 'thermal_inertia': 200.0},
            ValueError,
            'cannot both',
        ),
        (
            {'material': LambertMaterial(100.0), 'unknown_parameter': None},
            TypeError,
            'unknown_parameter',
        ),
        # Body and Material unit tests cover detailed value validation.
        ({'rotation_period': 0.0}, ValueError, 'rotation_period'),
        ({'thermal_inertia': 0.0}, ValueError, 'thermal_inertia'),
        ({'phase_angle': np.nan}, ValueError, 'phase_angle'),
        ({'phase_angle': np.pi + 0.1}, ValueError, 'phase_angle'),
        ({'phase_angle': [0.0]}, ValueError, 'phase_angle'),
        ({'pole': [0.0, np.inf]}, ValueError, 'pole'),
        ({'pole': [0.0, np.pi]}, ValueError, 'pole'),
        ({'pole': [0.0]}, ValueError, 'pole'),
    ],
)
def test_invalid_update_preserves_original(
    simple_scene,
    parameters,
    error,
    message,
):
    before = simple_scene.surface_temperature([0.0, 13.0])

    with pytest.raises(error, match=message):
        simple_scene.with_updated_params(**parameters)

    assert_array_equal(simple_scene.surface_temperature([0.0, 13.0]), before)


@pytest.mark.parametrize(
    'name, value',
    [
        ('distance', 1.0),
        ('n_sampling', None),
        ('_thermal_response_cache', None),
        ('unknown_parameter', 1.0),
    ],
)
def test_update_rejects_unsupported_arguments(simple_scene, name, value):
    with pytest.raises(TypeError, match=name):
        simple_scene.with_updated_params(**{name: value})


@pytest.mark.parametrize('rotation_period', [None, 150.0])
def test_body_and_period_cannot_be_specified_together(
    simple_scene, rotation_period
):
    with pytest.raises(ValueError, match='cannot both'):
        simple_scene.with_updated_params(
            body=simple_scene.body,
            rotation_period=rotation_period,
        )


def test_update_requires_keyword_arguments(simple_scene):
    with pytest.raises(TypeError):
        simple_scene.with_updated_params(0.0)
