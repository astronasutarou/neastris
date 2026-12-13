"""Tests for saving and restoring prepared scenes."""

import pickle

import h5py
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neastris import Body, ConvexScene, LSLMaterial, Scene, TumblingBody
from neastris.body import create_concave_body, create_pyramid_body
from neastris.material import surface
from neastris.scene import convex, load_scene, nonconvex, thermal


def _reject_preparation(*args, **kwargs):
    pytest.fail('Restoring a prepared scene must not repeat preparation')


def _block_preparation(monkeypatch):
    monkeypatch.setattr(Scene, '__post_init__', _reject_preparation)
    monkeypatch.setattr(ConvexScene, '__post_init__', _reject_preparation)
    monkeypatch.setattr(nonconvex, 'Raycaster', _reject_preparation)
    monkeypatch.setattr(
        thermal, '_coupled_equilibrium_temperature', _reject_preparation
    )
    monkeypatch.setattr(
        thermal, '_coupled_thermal_response', _reject_preparation
    )
    monkeypatch.setattr(convex, '_thermal_amplitude', _reject_preparation)


def _assert_restored_scene(restored, original):
    assert type(restored) is type(original)
    assert type(restored.body) is type(original.body)
    assert restored.body.material == original.body.material
    assert_array_equal(restored.normals(1.7), original.normals(1.7))
    times = np.array([-1.1, 0.0, 1.7, 3.9])
    wavelengths = np.array([8e-6, 12e-6])
    for name in (
        'thermal_input_factor',
        'observer_visibility',
        'surface_temperature',
        'reflected_intensity',
    ):
        assert_array_equal(
            getattr(restored, name)(times),
            getattr(original, name)(times),
        )
    assert_array_equal(
        restored.thermal_intensity(times, wavelengths),
        original.thermal_intensity(times, wavelengths),
    )

    arrays = (
        restored._thermal_input_coefficients,
        restored.equilibrium_temperature,
        *restored._thermal_response_parameters(),
        restored.body._vertices,
        restored.body.facets[0].vertices,
        restored.body.facets[0].normal,
    )
    if type(restored) is Scene:
        assert_array_equal(
            restored._thermal_coupling,
            original._thermal_coupling,
        )
        arrays += (
            restored._thermal_coupling,
            restored._observer_visibility_coefficients,
        )
    assert all(not array.flags.writeable for array in arrays)


@pytest.mark.parametrize('scene_class', [Scene, ConvexScene])
def test_save_and_load_prepared_scene(scene_class, tmp_path, monkeypatch):
    geometry = (
        create_concave_body()
        if scene_class is Scene
        else create_pyramid_body()
    )
    body = Body(
        geometry.facets,
        LSLMaterial(95.0, lambert_fraction=0.35),
        15.0,
    )
    options = {'n_sampling': 12} if scene_class is Scene else {}
    scene = scene_class(
        body,
        1.2,
        phase_angle=-0.6,
        pole=(0.2, 0.7),
        subsurface_depth=0.02,
        expansion_order=3,
        **options,
    )
    path = tmp_path / 'scene.pkl'
    scene.save(str(path))

    _block_preparation(monkeypatch)
    _assert_restored_scene(scene_class.load(path), scene)
    assert type(load_scene(str(path))) is scene_class
    other = ConvexScene if scene_class is Scene else Scene
    with pytest.raises(TypeError):
        other.load(path)


def test_load_rebuilds_crater_and_attitude_functions(
    tmp_path,
    monkeypatch,
    crater_coefficients,
):
    material = LSLMaterial(
        120.0,
        emissivity=0.8,
        opening_angle=0.4,
        covering_factor=0.5,
        beaming_strength=0.7,
        lambert_fraction=0.35,
    )
    body = TumblingBody(
        create_concave_body().facets,
        material,
        12.0,
        inertia_tensor=[
            [0.84, 0.0, 0.12],
            [0.0, 0.75, 0.0],
            [0.12, 0.0, 0.91],
        ],
        max_denominator=10,
        phase_tolerance=1e-8,
    )
    scene = Scene(
        body,
        1.0,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        expansion_order=3,
        n_sampling=12,
    )
    path = tmp_path / 'tumbling.pkl'
    scene.save(path)

    with monkeypatch.context() as guard:
        _block_preparation(guard)
        restored = Scene.load(path)
        _assert_restored_scene(restored, scene)
    assert restored.body.period_ratio_fraction == body.period_ratio_fraction
    assert not restored.body.inertia_tensor.flags.writeable

    monkeypatch.setattr(nonconvex, 'Raycaster', _reject_preparation)
    updated = restored.with_updated_params(rotation_period=19.0)
    assert updated._thermal_input_coefficients is (
        restored._thermal_input_coefficients
    )

    coefficients_path = (
        tmp_path / 'data' / surface._PROJECTED_BEAMING_FACTOR_GRID
    )
    with h5py.File(coefficients_path, 'r+') as handle:
        coefficients = handle['database']
        first = (0,) * coefficients.ndim
        coefficients[first] = coefficients[first] + 0.01
    with pytest.raises(ValueError, match='coefficient'):
        Scene.load(path)


def test_save_atomically_replaces_a_scene(tmp_path, monkeypatch):
    scene = ConvexScene(create_pyramid_body(), 1.0, phase_angle=0.3)
    updated = scene.with_updated_params(phase_angle=-0.8)
    path = tmp_path / 'scene.pkl'
    scene.save(path)
    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        updated.save(path)
    assert path.read_bytes() == original

    def fail_to_write(snapshot, stream, *, protocol):
        stream.write(b'incomplete snapshot')
        raise OSError('incomplete write')

    with monkeypatch.context() as writer:
        writer.setattr(pickle, 'dump', fail_to_write)
        with pytest.raises(OSError, match='incomplete write'):
            updated.save(path, overwrite=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

    updated.save(path, overwrite=True)
    assert load_scene(path).phase_angle == updated.phase_angle
