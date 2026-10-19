"""Scene updates recompute only parameters affected by the change."""

from dataclasses import replace
from weakref import ref

import numpy as np
import pytest

from neastris import Scene
from neastris.geometry import Raycaster
from neastris.scene import nonconvex
from ._assertions import assert_matches_fresh


def assert_reused_geometry(updated, original):
    assert updated.body.facets is original.body.facets
    for name in ('_vertices', '_normals', '_areas'):
        assert getattr(updated.body, name) is getattr(original.body, name)
    assert updated._rotation_matrix is original._rotation_matrix
    for new, old in zip(
        updated._fourier_parameters(),
        original._fourier_parameters(),
        strict=True,
    ):
        assert new is old
    if isinstance(updated, Scene):
        for name in (
            '_thermal_coupling',
            '_observer_visibility_coefficients',
            '_observer_visibility_phase',
        ):
            assert getattr(updated, name) is getattr(original, name)


@pytest.mark.parametrize('change_pole', [False, True])
def test_direction_update_casts_required_rays_and_releases_mesh(
    scene,
    change_pole,
    monkeypatch,
):
    references, directions = [], []
    evaluate = Raycaster._eval

    def capture_raycaster(vertices):
        caster = Raycaster(vertices)
        references.extend((ref(caster), ref(caster.samples)))
        return caster

    def capture_evaluation(caster, direction):
        directions.append(direction.copy())
        return evaluate(caster, direction)

    def reject_coupling(*args, **kwargs):
        pytest.fail('direction updates must reuse the thermal coupling matrix')

    monkeypatch.setattr(nonconvex, 'Raycaster', capture_raycaster)
    monkeypatch.setattr(Raycaster, '_eval', capture_evaluation)
    monkeypatch.setattr(Raycaster, 'facet_visibility', reject_coupling)
    parameters = {'phase_angle': -0.5}
    if change_pole:
        parameters['pole'] = (-0.7, 0.3)
    updated = scene.with_updated_params(**parameters)

    assert updated.body is scene.body
    if isinstance(scene, Scene):
        assert len(directions) == scene.n_sampling * (2 if change_pole else 1)
        assert len(references) == 2
        assert all(reference() is None for reference in references)
        assert updated._thermal_coupling is scene._thermal_coupling
        assert updated._observer_visibility_coefficients is not (
            scene._observer_visibility_coefficients
        )
    else:
        assert not references and not directions
    assert not hasattr(updated, '_raycaster')
    for new, old in (
        (updated._rotation_matrix, scene._rotation_matrix),
        (updated._fourier_parameters()[0], scene._fourier_parameters()[0]),
        (updated.equilibrium_temperature, scene.equilibrium_temperature),
        (updated._thermal_response_cache, scene._thermal_response_cache),
    ):
        assert (new is old) == (not change_pole)


@pytest.mark.parametrize(
    'options, reuse_equilibrium, reuse_response',
    [
        ({'thermal_inertia': 350.0}, True, False),
        ({'density': 1400.0}, True, True),
        ({'lambert_fraction': 0.8}, True, True),
        ({'albedo': 0.1}, False, False),
        ({'emissivity': 0.9}, False, False),
        ({'opening_angle': 1.2}, False, False),
        ({'covering_factor': 0.8}, False, False),
        ({'beaming_strength': 2.0}, True, True),
    ],
)
def test_material_update_reuses_only_independent_parameters(
    scene,
    options,
    reuse_equilibrium,
    reuse_response,
    monkeypatch,
):
    def reject_raycasting(*args, **kwargs):
        pytest.fail('material updates must not create a Raycaster')

    monkeypatch.setattr(nonconvex, 'Raycaster', reject_raycasting)
    updated = scene.with_updated_params(**options)

    assert_reused_geometry(updated, scene)
    assert (
        updated.equilibrium_temperature is scene.equilibrium_temperature
    ) == reuse_equilibrium
    assert (
        updated._thermal_response_cache is scene._thermal_response_cache
    ) == reuse_response
    if 'beaming_strength' in options:
        assert not np.allclose(
            updated.thermal_intensity([0.0, 13.0], [5e-6, 20e-6]),
            scene.thermal_intensity([0.0, 13.0], [5e-6, 20e-6]),
        )


def test_period_update_reuses_geometry_and_recomputes_response(
    scene, monkeypatch
):
    def reject_raycasting(*args, **kwargs):
        pytest.fail('rotation-period updates must not create a Raycaster')

    # Fresh construction is independent of the optimized update path.
    fresh = replace(scene, body=replace(scene.body, rotation_period=150.0))
    monkeypatch.setattr(nonconvex, 'Raycaster', reject_raycasting)
    updated = scene.with_updated_params(rotation_period=150.0)

    assert updated.body.rotation_period == 150.0
    assert updated.body.material is scene.body.material
    assert_reused_geometry(updated, scene)
    assert updated.equilibrium_temperature is scene.equilibrium_temperature
    assert updated._thermal_response_cache is not scene._thermal_response_cache
    assert_matches_fresh(updated, fresh)


@pytest.mark.parametrize(
    'parameters',
    [
        {},
        {'phase_angle': np.float64(0.7), 'pole': [0.4, 0.6]},
        dict.fromkeys([
            'phase_angle',
            'pole',
            'body',
            'material',
            'rotation_period',
            'thermal_inertia',
            'opening_angle',
            'covering_factor',
            'density',
            'lambert_fraction',
        ]),
    ],
)
def test_unchanged_update_returns_new_scene_with_shared_caches(
    scene, parameters
):
    updated = scene.with_updated_params(**parameters)

    assert updated is not scene
    assert updated.body is scene.body
    assert_reused_geometry(updated, scene)
    assert updated.equilibrium_temperature is scene.equilibrium_temperature
    assert updated._thermal_response_cache is scene._thermal_response_cache
