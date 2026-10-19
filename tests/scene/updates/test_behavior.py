"""Updated parameters produce the same observables as fresh scenes."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neastris import LambertMaterial, Scene
from neastris.body import create_pyramid_body, create_single_facet_body
from ._assertions import assert_matches_fresh


@pytest.mark.parametrize(
    'parameters',
    [
        {'phase_angle': np.float64(-0.5)},
        {'pole': np.array([-0.7, 0.3])},
        {'phase_angle': -0.5, 'pole': (-0.7, 0.3)},
    ],
)
def test_direction_update_matches_fresh(scene, parameters):
    updated = scene.with_updated_params(**parameters)
    assert_matches_fresh(updated, replace(scene, **parameters))


@pytest.mark.parametrize(
    'options',
    [
        {
            'thermal_inertia': 350.0,
            'density': 1400.0,
            'specific_heat_capacity': 2500.0,
        },
        {'albedo': 0.1, 'emissivity': 0.9},
        {
            'lambert_fraction': 0.8,
            'opening_angle': 1.2,
            'covering_factor': 0.8,
            'beaming_strength': 2.0,
        },
    ],
)
def test_material_options_match_fresh(scene, options):
    material = replace(scene.body.material, **options)
    fresh = replace(scene, body=replace(scene.body, material=material))
    updated = scene.with_updated_params(**options)

    assert updated.body.material == material
    assert_matches_fresh(updated, fresh)


def test_material_replacement_can_combine_with_period_and_none_options(scene):
    material = LambertMaterial(150.0, albedo=0.1, emissivity=0.9)
    updated = scene.with_updated_params(
        material=material,
        rotation_period=150.0,
        thermal_inertia=None,
        opening_angle=None,
    )
    body = replace(scene.body, material=material, rotation_period=150.0)

    assert updated.body.material is material
    assert_matches_fresh(updated, replace(scene, body=body))


@pytest.mark.parametrize('override', ['preserve', 'material', 'options'])
def test_body_replacement_rebuilds_facet_sized_values(
    scene_factory,
    override,
):
    # Cover both directions of the one-facet/multiple-facet transition.
    original = scene_factory(
        create_single_facet_body if override == 'preserve' else None,
    )
    builder = (
        create_pyramid_body
        if override == 'preserve'
        else create_single_facet_body
    )
    body = builder(80.0, 150.0)
    parameters = {'body': body}
    expected_body, expected_pole = body, original.pole
    if override == 'material':
        material = LambertMaterial(120.0, albedo=0.1)
        parameters['material'] = material
        expected_body = replace(body, material=material)
    elif override == 'options':
        parameters.update(
            pole=(-0.7, 0.3),
            thermal_inertia=120.0,
            albedo=0.1,
        )
        expected_pole = (-0.7, 0.3)
        expected_body = replace(
            body,
            material=replace(body.material, thermal_inertia=120.0, albedo=0.1),
        )
    updated = original.with_updated_params(**parameters)

    assert_matches_fresh(
        updated,
        replace(original, body=expected_body, pole=expected_pole),
    )
    assert updated.body.facets is body.facets
    assert updated.body._vertices is body._vertices
    assert updated.equilibrium_temperature.shape == (len(body.facets),)
    assert (
        updated._fourier_parameters()[0]
        is not (original._fourier_parameters()[0])
    )
    if override == 'preserve':
        assert updated.body is body
    if isinstance(updated, Scene):
        assert updated._thermal_coupling.shape == (len(body.facets),) * 2
        assert updated._thermal_coupling is not original._thermal_coupling


def test_zero_order_single_facet_update_preserves_empty_response(
    scene_factory,
):
    original = scene_factory(create_single_facet_body, expansion_order=0)
    material = replace(original.body.material, thermal_inertia=350.0)
    updated = original.with_updated_params(
        pole=(-0.7, 0.3),
        thermal_inertia=350.0,
    )
    fresh = replace(
        original,
        pole=(-0.7, 0.3),
        body=replace(original.body, material=material),
    )

    assert_matches_fresh(updated, fresh)
    for response in updated._thermal_response_parameters():
        assert response.shape == (1, 0)


def test_update_preserves_original_and_protects_cached_arrays(scene):
    before = scene.temperature_profile([0.0, 13.0], [0.0, 0.0005])
    material = scene.body.material
    equilibrium, response = (
        scene.equilibrium_temperature,
        scene._thermal_response_cache,
    )
    updated = scene.with_updated_params(pole=(-0.7, 0.3), albedo=0.1)

    assert updated is not scene
    assert scene.body.material is material
    assert scene.equilibrium_temperature is equilibrium
    assert scene._thermal_response_cache is response
    assert_array_equal(
        scene.temperature_profile([0.0, 13.0], [0.0, 0.0005]),
        before,
    )
    with pytest.raises(FrozenInstanceError):
        updated.phase_angle = 0.0
    for cached in (
        updated._rotation_matrix,
        updated.equilibrium_temperature,
        *updated._thermal_response_parameters(),
        *updated._fourier_parameters(),
    ):
        assert not cached.flags.writeable


def test_update_copies_mutable_scalar_and_pole_inputs(simple_scene):
    distance = np.array(simple_scene.distance)
    depth = np.array(simple_scene.subsurface_depth)
    original = replace(simple_scene, distance=distance, subsurface_depth=depth)
    pole = np.array([-0.7, 0.3])
    updated = original.with_updated_params(pole=pole)
    before = updated.temperature_profile([0.0, 13.0], [0.0, 0.0005])

    distance[...] = depth[...] = 0.0
    pole[...] = 0.0

    assert updated.distance == simple_scene.distance
    assert updated.subsurface_depth == simple_scene.subsurface_depth
    assert updated.pole == (-0.7, 0.3)
    assert_array_equal(
        updated.temperature_profile([0.0, 13.0], [0.0, 0.0005]),
        before,
    )
