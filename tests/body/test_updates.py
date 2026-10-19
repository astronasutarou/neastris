"""Checks for body updates preserving geometry and original instances."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, LambertMaterial


@pytest.mark.parametrize('replace_material', [False, True])
def test_body_spin_update_shares_geometry_and_changes_rotation(
    axis_facets, replace_material
):
    original = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    material = (
        LambertMaterial(200.0) if replace_material else original.material
    )
    updated = original._with_updated_params(
        rotation_period=8.0,
        material=material,
    )

    assert updated is not original
    assert updated.material is material
    assert updated.facets is original.facets
    assert updated._vertices is original._vertices
    assert updated._normals is original._normals
    assert updated.areas is original.areas
    assert updated.rotation_frequency == pytest.approx(0.125)
    assert updated.angular_frequency == pytest.approx(np.pi / 4.0)
    assert_allclose(updated.normals(2.0), original.normals(1.0), atol=1e-15)
    assert_allclose(updated.vertices(2.0), original.vertices(1.0), atol=1e-15)
    assert original.rotation_frequency == pytest.approx(0.25)
    assert original.rotation_period == 4.0
    assert original.material.thermal_inertia == 100.0


def test_body_update_retains_explicit_same_valued_material(axis_facets):
    original = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    material = LambertMaterial(100.0)

    updated = original._with_updated_params(material=material)

    assert updated is not original
    assert updated.material is material
    assert original.material is not material
    assert updated._vertices is original._vertices
    assert updated.rotation_period == original.rotation_period


@pytest.mark.parametrize(
    'options',
    [
        {},
        {'material': None, 'rotation_period': None},
        {'rotation_period': 4.0},
    ],
)
def test_body_unchanged_update_preserves_instance(axis_facets, options):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)

    assert body._with_updated_params(**options) is body


@pytest.mark.parametrize(
    ('options', 'parameter'),
    [
        ({'rotation_period': 0.0}, 'rotation_period'),
        ({'material': object()}, 'BaseMaterial'),
    ],
)
def test_body_update_validates_changes_without_modifying_original(
    axis_facets,
    options,
    parameter,
):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)

    error = ValueError if parameter == 'rotation_period' else TypeError
    with pytest.raises(error, match=parameter):
        body._with_updated_params(**options)

    assert body.rotation_period == 4.0
    assert body.material.thermal_inertia == 100.0
