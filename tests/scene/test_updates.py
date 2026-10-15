"""Checks for immutable scene updates and reuse of computed parameters."""

from dataclasses import FrozenInstanceError, replace
from weakref import ref

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import ConvexScene, LambertMaterial, LSLMaterial, Scene
from neastris.body import (
    create_concave_body,
    create_pyramid_body,
    create_single_facet_body,
)
from neastris.geometry import Raycaster
from neastris.scene import nonconvex


pytestmark = pytest.mark.usefixtures(
    'crater_coefficients',
)


@pytest.fixture(
    params=[
        (ConvexScene, create_single_facet_body),
        (ConvexScene, create_pyramid_body),
        (Scene, create_single_facet_body),
        (Scene, create_concave_body),
    ]
)
def scene(request):
    """Single-facet and closed-body scenes with a nondefault material."""

    scene_type, builder = request.param
    material = LSLMaterial(
        200.0,
        albedo=0.25,
        emissivity=0.8,
        lambert_fraction=0.4,
        opening_angle=0.4,
        covering_factor=0.3,
    )
    body = replace(builder(), material=material)
    kwargs = {'n_sampling': 32} if scene_type is Scene else {}
    return scene_type(
        body,
        1.3,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        subsurface_depth=0.001,
        expansion_order=3,
        **kwargs,
    )


@pytest.fixture
def simple_scene():
    """A single facet for BaseScene's shared argument validation."""

    return ConvexScene(
        create_single_facet_body(200.0, 100.0),
        1.3,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        subsurface_depth=0.001,
        expansion_order=3,
    )


@pytest.mark.parametrize(
    'parameters',
    [
        {},
        {'phase_angle': -0.5},
        {'pole': np.array([-0.7, 0.3])},
        {'thermal_inertia': 350.0},
        {'opening_angle': 1.2},
        {'covering_factor': 0.8},
        {
            'thermal_inertia': 350.0,
            'opening_angle': 1.2,
            'covering_factor': 0.8,
        },
        {'material': LambertMaterial(150.0, albedo=0.1, emissivity=0.9)},
        {'phase_angle': -0.5, 'pole': (-0.7, 0.3), 'thermal_inertia': 350.0},
        {
            'phase_angle': -0.5,
            'pole': (-0.7, 0.3),
            'material': LambertMaterial(150.0, albedo=0.1, emissivity=0.9),
        },
    ],
)
def test_update_matches_fresh_scene_and_preserves_original(
    scene,
    parameters,
):
    _assert_update_matches_fresh_scene(scene, parameters)


def _assert_update_matches_fresh_scene(original, parameters):
    """Compare updated geometry, observables, and cached thermal values."""

    times, depths = [-10.0, 0.0, 13.0, 55.0], [0.0, 0.0005]
    before = original.temperature_profile(times, depths)
    before_observer = original.projected_area(times)
    material = original.body.material
    equilibrium = original.equilibrium_temperature
    response = original._thermal_response_cache

    updated = original.with_updated_params(**parameters)
    fresh = replace(
        original,
        body=updated.body,
        pole=updated.pole,
        phase_angle=updated.phase_angle,
    )

    assert updated is not original
    assert type(updated) is type(original)
    assert updated.body.rotation_period == original.body.rotation_period
    assert updated.distance == original.distance
    assert updated.subsurface_depth == original.subsurface_depth
    assert updated.expansion_order == original.expansion_order
    if isinstance(updated, Scene):
        assert updated.n_sampling == original.n_sampling
    assert_allclose(updated.vertices(13.0), fresh.vertices(13.0))
    assert_allclose(updated.normals(13.0), fresh.normals(13.0))
    assert_allclose(
        updated.equilibrium_temperature, fresh.equilibrium_temperature
    )
    assert_allclose(
        updated.temperature_profile(times, depths),
        fresh.temperature_profile(times, depths),
    )
    assert_allclose(updated.solar_mu(times), fresh.solar_mu(times))
    assert_allclose(updated.observer_mu(times), fresh.observer_mu(times))
    assert_allclose(updated.projected_area(times), fresh.projected_area(times))
    assert_allclose(
        updated.reflected_intensity(times), fresh.reflected_intensity(times)
    )
    assert_array_equal(original.temperature_profile(times, depths), before)
    assert_array_equal(original.projected_area(times), before_observer)
    assert original.body.material is material
    assert original.equilibrium_temperature is equilibrium
    assert original._thermal_response_cache is response
    with pytest.raises(FrozenInstanceError):
        updated.phase_angle = 0.0
    for cached in (
        updated._rotation_matrix,
        updated.equilibrium_temperature,
        *updated._thermal_response_parameters(),
        *updated._fourier_parameters(),
    ):
        assert not cached.flags.writeable


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
def test_zero_order_update_preserves_empty_thermal_response(scene_type):
    material = LSLMaterial(
        200.0,
        albedo=0.25,
        emissivity=0.8,
        lambert_fraction=0.4,
        opening_angle=0.4,
        covering_factor=0.3,
    )
    body = create_single_facet_body(200.0, 100.0)
    options = {'n_sampling': 1} if scene_type is Scene else {}
    original = scene_type(
        replace(body, material=material),
        1.3,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        subsurface_depth=0.001,
        expansion_order=0,
        **options,
    )
    parameters = {
        'phase_angle': -0.5,
        'pole': (-0.7, 0.3),
        'thermal_inertia': 350.0,
        'opening_angle': 1.2,
        'covering_factor': 0.8,
    }

    _assert_update_matches_fresh_scene(original, parameters)
    updated = original.with_updated_params(**parameters)

    for response in (
        *original._thermal_response_parameters(),
        *updated._thermal_response_parameters(),
    ):
        assert response.shape == (1, 0)


@pytest.mark.parametrize('change_pole', [False, True])
def test_direction_update_casts_only_required_rays_and_releases_mesh(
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
    if change_pole:
        assert updated._rotation_matrix is not scene._rotation_matrix
        assert (
            updated._fourier_parameters()[0]
            is not (scene._fourier_parameters()[0])
        )
        assert updated.equilibrium_temperature is not (
            scene.equilibrium_temperature
        )
        assert updated._thermal_response_cache is not (
            scene._thermal_response_cache
        )
    else:
        assert updated._rotation_matrix is scene._rotation_matrix
        assert (
            updated._fourier_parameters()[0]
            is (scene._fourier_parameters()[0])
        )
        assert updated.equilibrium_temperature is scene.equilibrium_temperature
        assert updated._thermal_response_cache is scene._thermal_response_cache


@pytest.mark.parametrize(
    'change',
    [
        'inertia',
        'diffusivity',
        'brdf',
        'heating',
        'opening_angle',
        'covering_factor',
        'rough_material',
    ],
)
def test_material_update_reuses_geometry_and_independent_thermal_values(
    scene,
    change,
    monkeypatch,
):
    def reject_raycasting(*args, **kwargs):
        pytest.fail('material updates must not create a Raycaster')

    monkeypatch.setattr(nonconvex, 'Raycaster', reject_raycasting)
    material = scene.body.material
    if change == 'inertia':
        updated = scene.with_updated_params(thermal_inertia=350.0)
        assert isinstance(updated.body.material, LSLMaterial)
        assert updated.body.material.lambert_fraction == (
            material.lambert_fraction
        )
        assert updated.body.material == replace(
            material, thermal_inertia=350.0
        )
    elif change in ('opening_angle', 'covering_factor'):
        value = 1.2 if change == 'opening_angle' else 0.8
        updated = scene.with_updated_params(**{change: value})
        assert type(updated.body.material) is type(material)
        assert updated.body.material == replace(material, **{change: value})
    else:
        attribute, value = {
            'diffusivity': ('density', 2 * material.density),
            'brdf': ('lambert_fraction', 0.8),
            'heating': ('albedo', 0.1),
            'rough_material': ('opening_angle', 1.2),
        }[change]
        replacement = replace(material, **{attribute: value})
        updated = scene.with_updated_params(material=replacement)
        assert updated.body.material is replacement

    assert updated.body is not scene.body
    assert updated.body.facets is scene.body.facets
    for name in ('_vertices', '_normals', '_areas'):
        assert getattr(updated.body, name) is getattr(scene.body, name)
    assert updated._rotation_matrix is scene._rotation_matrix
    for new, old in zip(
        updated._fourier_parameters(), scene._fourier_parameters(), strict=True
    ):
        assert new is old
    if isinstance(scene, Scene):
        assert updated._thermal_coupling is scene._thermal_coupling
        assert updated._observer_visibility_coefficients is (
            scene._observer_visibility_coefficients
        )
    if change in ('inertia', 'diffusivity', 'brdf'):
        assert updated.equilibrium_temperature is scene.equilibrium_temperature
    else:
        assert updated.equilibrium_temperature is not (
            scene.equilibrium_temperature
        )
    if change in ('diffusivity', 'brdf'):
        assert updated._thermal_response_cache is scene._thermal_response_cache
    else:
        assert updated._thermal_response_cache is not (
            scene._thermal_response_cache
        )


@pytest.mark.parametrize(
    'parameters',
    [
        {},
        {'phase_angle': np.float64(0.7), 'pole': [0.4, 0.6]},
        {
            'phase_angle': None,
            'pole': None,
            'thermal_inertia': None,
            'opening_angle': None,
            'covering_factor': None,
            'material': None,
        },
    ],
)
def test_unchanged_update_returns_new_scene_sharing_cached_values(
    scene,
    parameters,
):
    updated = scene.with_updated_params(**parameters)
    assert updated is not scene
    assert updated.body is scene.body
    assert updated._rotation_matrix is scene._rotation_matrix
    assert updated.equilibrium_temperature is scene.equilibrium_temperature
    assert updated._thermal_response_cache is scene._thermal_response_cache


@pytest.mark.parametrize(
    'parameters, error, message',
    [
        (
            {'material': LambertMaterial(100.0), 'thermal_inertia': 200.0},
            ValueError,
            'cannot both',
        ),
        (
            {'material': LambertMaterial(100.0), 'opening_angle': 0.4},
            ValueError,
            'cannot both',
        ),
        (
            {'material': LambertMaterial(100.0), 'covering_factor': 0.3},
            ValueError,
            'cannot both',
        ),
        ({'material': LambertMaterial}, TypeError, 'BaseMaterial instance'),
        ({'material': 100.0}, TypeError, 'BaseMaterial instance'),
        ({'phase_angle': np.nan}, ValueError, 'phase_angle'),
        ({'phase_angle': np.pi + 0.1}, ValueError, 'phase_angle'),
        ({'phase_angle': [0.0]}, ValueError, 'phase_angle'),
        ({'pole': [0.0, np.inf]}, ValueError, 'pole'),
        ({'pole': [0.0, np.pi]}, ValueError, 'pole'),
        ({'pole': [0.0]}, ValueError, 'pole'),
        ({'thermal_inertia': 0.0}, ValueError, 'thermal_inertia'),
        ({'thermal_inertia': np.inf}, ValueError, 'thermal_inertia'),
        ({'thermal_inertia': [100.0]}, ValueError, 'thermal_inertia'),
        ({'opening_angle': -0.1}, ValueError, 'opening_angle'),
        ({'opening_angle': np.pi}, ValueError, 'opening_angle'),
        ({'opening_angle': np.nan}, ValueError, 'opening_angle'),
        ({'opening_angle': [0.4]}, ValueError, 'opening_angle'),
        ({'covering_factor': -0.1}, ValueError, 'covering_factor'),
        ({'covering_factor': 1.1}, ValueError, 'covering_factor'),
        ({'covering_factor': np.nan}, ValueError, 'covering_factor'),
        ({'covering_factor': [0.3]}, ValueError, 'covering_factor'),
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
    'name',
    [
        'body',
        'distance',
        'rotation_period',
        'subsurface_depth',
        'expansion_order',
        'n_sampling',
    ],
)
def test_update_rejects_unsupported_arguments(simple_scene, name):
    with pytest.raises(TypeError, match=name):
        simple_scene.with_updated_params(**{name: 1})


def test_update_requires_keyword_arguments(simple_scene):
    with pytest.raises(TypeError):
        simple_scene.with_updated_params(0.0)


def test_scene_copies_scalar_array_values_and_updated_pole(scene):
    distance = np.array(scene.distance)
    depth = np.array(scene.subsurface_depth)
    original = replace(scene, distance=distance, subsurface_depth=depth)
    pole = np.array([-0.7, 0.3])
    updated = original.with_updated_params(pole=pole)
    before = updated.temperature_profile([0.0, 13.0], [0.0, 0.0005])

    distance[...] = 0.0
    depth[...] = 0.0
    pole[...] = 0.0

    assert updated.distance == scene.distance
    assert updated.subsurface_depth == scene.subsurface_depth
    assert updated.pole == (-0.7, 0.3)
    assert_array_equal(
        updated.temperature_profile([0.0, 13.0], [0.0, 0.0005]), before
    )
