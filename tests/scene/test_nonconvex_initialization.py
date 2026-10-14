"""Checks for sampled-scene initialization, cache lifetime, and validation."""

from dataclasses import FrozenInstanceError
from weakref import ref

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Scene
from neastris.body import create_concave_body, create_single_facet_body
from neastris.geometry import Raycaster
from neastris.scene import nonconvex


def test_general_scene_cached_spectra_are_read_only(smooth_scene):
    scene, _ = smooth_scene
    arrays = (
        '_observer_visibility_coefficients',
        '_observer_visibility_phase',
        '_thermal_input_coefficients',
        '_thermal_input_phase',
    )
    for name in arrays:
        values = getattr(scene, name)
        with pytest.raises(ValueError, match='read-only'):
            values.flat[0] = 0.0
        with pytest.raises(FrozenInstanceError):
            setattr(scene, name, values)
    with pytest.raises(FrozenInstanceError):
        scene.n_sampling = 128


def test_general_scene_discards_samples_and_uses_spectra_after_initialization(
    smooth_scene,
    monkeypatch,
):
    scene, _ = smooth_scene
    for name in (
        '_raycaster',
        '_spin_phase',
        '_solar_visibility_samples',
        '_observer_visibility_samples',
    ):
        assert not hasattr(scene, name)

    times = np.array([0.0, 0.11, -0.23, 4.0])
    expected_solar = scene.thermal_input_factor(times)
    expected_visibility = scene.observer_visibility(times)
    expected_temperature = scene.surface_temperature(times)

    def reject_raycasting(*args, **kwargs):
        pytest.fail('raycasting must not occur after initialization')

    monkeypatch.setattr(Raycaster, '_eval', reject_raycasting)
    monkeypatch.setattr(Raycaster, 'facet_visibility', reject_raycasting)
    monkeypatch.setattr(Scene, 'observer_mu', reject_raycasting)
    monkeypatch.setattr(Scene, 'solar_mu', reject_raycasting)

    assert_allclose(scene.thermal_input_factor(times), expected_solar)
    assert_allclose(scene.observer_visibility(times), expected_visibility)
    assert_allclose(
        scene.projected_area(times),
        scene.body.areas[..., np.newaxis] * expected_visibility,
    )
    assert_allclose(scene.surface_temperature(times), expected_temperature)


def test_general_scene_releases_raycaster_and_facet_samples(monkeypatch):
    references = []

    def capture_raycaster(vertices):
        raycaster = Raycaster(vertices)
        references.extend((ref(raycaster), ref(raycaster.samples)))
        return raycaster

    monkeypatch.setattr(nonconvex, 'Raycaster', capture_raycaster)
    scene = Scene(create_concave_body(), 1.0, n_sampling=64)

    assert len(references) == 2
    assert all(reference() is None for reference in references)
    assert not hasattr(scene, '_raycaster')


@pytest.mark.parametrize('count', [True, np.bool_(False), 3.0])
def test_general_scene_rejects_noninteger_sampling_counts(count):
    with pytest.raises(TypeError, match='n_sampling'):
        Scene(create_single_facet_body(), 1.0, n_sampling=count)


@pytest.mark.parametrize('count', [0, -1, 6])
def test_general_scene_requires_enough_samples_for_fourier_order(count):
    with pytest.raises(ValueError, match='n_sampling'):
        Scene(
            create_single_facet_body(),
            1.0,
            expansion_order=3,
            n_sampling=count,
        )
