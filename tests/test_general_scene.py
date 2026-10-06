"""Checks for cached visibility and heating spectra of general scenes."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Material, Scene
from astris.body import create_concave_body, create_single_facet_body
from astris.geometry import Raycaster, observer_direction, sun_direction


def _visibility_waveform(azimuth):
    """Two smooth, band-limited visible fractions for known directions."""

    return np.array([
        0.5 + 0.2 * np.cos(azimuth) + 0.1 * np.sin(2 * azimuth),
        0.25 + 0.1 * np.cos(azimuth + 0.3),
    ])


@pytest.fixture
def smooth_scene(axis_facets, monkeypatch):
    """A scene with independently prescribed directional visibility."""

    directions = []

    def evaluate(caster, direction, offset=1e-3):
        directions.append(direction.copy())
        return _visibility_waveform(np.arctan2(direction[1], direction[0]))

    monkeypatch.setattr(Raycaster, '_eval', evaluate)
    scene = Scene(
        Body(axis_facets[:2], Material(100.0), 4.0),
        distance=1.0, phase_angle=0.7, expansion_order=3, n_sampling=64,
    )
    return scene, directions


def test_general_scene_caches_visibility_spectra_and_independent_phases(
    smooth_scene,
):
    scene, directions = smooth_scene
    phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    expected_amplitude = np.array([[1.0, 0.2, 0.1, 0.0], [0.5, 0.1, 0, 0]])

    assert len(directions) == 2 * scene.n_sampling
    assert_allclose(
        directions[:scene.n_sampling], sun_direction(phase, scene.pole),
        atol=1e-15,
    )
    assert_allclose(
        directions[scene.n_sampling:],
        observer_direction(phase, scene.pole, scene.phase_angle), atol=1e-15,
    )
    assert_allclose(
        scene._solar_visibility_coefficients, expected_amplitude, atol=1e-15
    )
    assert_allclose(
        scene._observer_visibility_coefficients, expected_amplitude,
        atol=1e-15,
    )
    assert_allclose(
        scene._solar_visibility_phase[:, 1], [0.0, 0.3], atol=1e-15
    )
    assert_allclose(
        scene._solar_visibility_phase[0, 2], -np.pi / 2, atol=1e-15
    )
    assert_allclose(scene._observer_visibility_phase[:, 1], [0.7, 1.0])
    assert_allclose(scene._observer_visibility_phase[0, 2], 1.4 - np.pi / 2)
    assert_array_equal(scene._solar_visibility_phase[:, 0], [0.0, 0.0])
    assert_array_equal(scene._observer_visibility_phase[:, 0], [0.0, 0.0])


def test_general_scene_heating_spectrum_matches_cosine_and_sine_integrals(
    smooth_scene,
):
    scene, _ = smooth_scene
    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    mu = np.array([np.cos(spin_phase), -np.sin(spin_phase)])
    heating = _visibility_waveform(-spin_phase) * np.maximum(mu, 0.0)
    basis = np.arange(4)[..., np.newaxis] * spin_phase
    cosine = 2 * heating @ np.cos(basis).T / spin_phase.size
    sine = 2 * heating @ np.sin(basis).T / spin_phase.size
    amplitude, phase = scene._fourier_parameters()

    assert amplitude.shape == phase.shape == (2, 4)
    assert_allclose(amplitude * np.cos(phase), cosine, atol=1e-15)
    assert_allclose(amplitude * np.sin(phase), sine, atol=1e-15)
    assert_allclose(scene.q0, 2 * heating.mean(axis=1), atol=1e-15)
    for order in range(4):
        coeff, harmonic_phase = scene._harmonic_parameters(order)
        assert_array_equal(coeff, amplitude[:, order])
        assert_array_equal(harmonic_phase, phase[:, order])


@pytest.mark.parametrize(
    'times',
    [np.array([]), np.array([0.11]), np.array([0.0, 0.11, -0.23, 4.0])],
)
def test_general_scene_observer_visibility_matches_known_waveform(
    smooth_scene, times
):
    scene, directions = smooth_scene
    expected = _visibility_waveform(
        scene.phase_angle - scene.body.angular_frequency * times
    )

    actual = scene._observer_visibility(times)

    assert actual.shape == (2, times.size)
    assert_allclose(actual, expected, atol=1e-15)
    assert len(directions) == 2 * scene.n_sampling


def test_general_scene_projected_area_uses_observer_visibility(smooth_scene):
    scene, _ = smooth_scene
    times = np.array([0.0, 0.11, -0.23, 4.0])
    azimuth = scene.phase_angle - scene.body.angular_frequency * times
    mu = np.array([np.cos(azimuth), np.sin(azimuth)])
    expected = (
        scene.body.areas[..., np.newaxis] * np.maximum(mu, 0.0)
        * _visibility_waveform(azimuth)
    )

    assert_allclose(scene.projected_area(times), expected, atol=1e-15)


def test_general_scene_concave_visibility_matches_direct_raycasting():
    scene = Scene(
        create_concave_body(), 1.0, phase_angle=0.7, pole=(0.4, 0.6),
        expansion_order=6, n_sampling=64,
    )
    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    raycaster = Raycaster(scene.body.vertices())
    directions = (
        sun_direction(spin_phase, scene.pole),
        observer_direction(spin_phase, scene.pole, scene.phase_angle),
    )
    basis = np.arange(scene.expansion_order + 1)[..., np.newaxis] * spin_phase
    samples = []
    for direction, (amplitude, phase) in zip(directions, (
        (scene._solar_visibility_coefficients, scene._solar_visibility_phase),
        (scene._observer_visibility_coefficients,
         scene._observer_visibility_phase),
    )):
        visibility = np.column_stack([
            raycaster._eval(d) for d in direction
        ])
        samples.append(visibility)
        cosine = 2 * visibility @ np.cos(basis).T / scene.n_sampling
        sine = 2 * visibility @ np.sin(basis).T / scene.n_sampling
        assert_allclose(amplitude * np.cos(phase), cosine, atol=1e-15)
        assert_allclose(amplitude * np.sin(phase), sine, atol=1e-15)
        assert np.any((visibility > 0.0) & (visibility < 1.0))
    heating = samples[0] * np.maximum(
        scene.solar_mu(spin_phase / scene.body.angular_frequency), 0.0
    )
    assert_allclose(scene.q0 / 2, heating.mean(axis=1), atol=1e-15)
    emitted = scene.body.material.emissivity * 5.670374419e-8 * (
        scene.equilibrium_temperature**4
    )
    assert_allclose(
        emitted - (
            scene.body.material.emissivity * scene._thermal_coupling @ emitted
        ),
        scene.thermal_input * scene.q0 / 2,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ('order', 'sample_count'), [(0, 1), (2, 5), (2, 9), (2, np.int64(9))]
)
def test_general_scene_single_facet_has_unit_unoccluded_visibility(
    order, sample_count
):
    scene = Scene(
        create_single_facet_body(), 1.0, expansion_order=order,
        n_sampling=sample_count,
    )
    expected = np.zeros((1, order + 1))
    expected[:, 0] = 2.0

    assert_allclose(scene._solar_visibility_coefficients, expected, atol=1e-15)
    assert_allclose(
        scene._observer_visibility_coefficients, expected, atol=1e-15
    )
    assert_array_equal(scene._observer_visibility([0.0, 1.0]), [[1.0, 1.0]])


def test_general_scene_cached_spectra_are_read_only(smooth_scene):
    scene, _ = smooth_scene
    arrays = (
        '_solar_visibility_coefficients',
        '_solar_visibility_phase', '_observer_visibility_coefficients',
        '_observer_visibility_phase', '_coefficients', '_phase',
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
    smooth_scene, monkeypatch,
):
    scene, _ = smooth_scene
    for name in (
        '_spin_phase', '_solar_visibility_samples',
        '_observer_visibility_samples',
    ):
        assert not hasattr(scene, name)

    times = np.array([0.0, 0.11, -0.23, 4.0])
    expected_visibility = _visibility_waveform(
        scene.phase_angle - scene.body.angular_frequency * times
    )
    expected_temperature = scene.surface_temperature(times)

    def reject_raycasting(*args, **kwargs):
        pytest.fail('raycasting must not occur after initialization')

    monkeypatch.setattr(Raycaster, '_eval', reject_raycasting)
    monkeypatch.setattr(Raycaster, 'facet_visibility', reject_raycasting)

    assert_allclose(scene._observer_visibility(times), expected_visibility)
    assert_allclose(
        scene.projected_area(times),
        scene.body.areas[..., np.newaxis]
        * np.maximum(scene.observer_mu(times), 0.0) * expected_visibility,
    )
    assert_allclose(scene.surface_temperature(times), expected_temperature)


def test_general_scene_rebuilds_visibility_when_phase_angle_changes(
    smooth_scene,
):
    scene, directions = smooth_scene
    changed = replace(scene, phase_angle=-0.3)

    assert len(directions) == 4 * scene.n_sampling
    assert_array_equal(
        changed._solar_visibility_coefficients,
        scene._solar_visibility_coefficients,
    )
    assert_array_equal(
        changed._solar_visibility_phase, scene._solar_visibility_phase
    )
    times = np.array([0.0, 0.11, -0.23, 4.0])
    assert_allclose(
        changed._observer_visibility(times),
        _visibility_waveform(-0.3 - scene.body.angular_frequency * times),
        atol=1e-15,
    )
    assert_allclose(
        changed._observer_visibility_phase[:, 1], [-0.3, 0.0], atol=1e-15
    )


@pytest.mark.parametrize('count', [True, np.bool_(False), 3.0])
def test_general_scene_rejects_noninteger_sampling_counts(count):
    with pytest.raises(TypeError, match='n_sampling'):
        Scene(create_single_facet_body(), 1.0, n_sampling=count)


@pytest.mark.parametrize('count', [0, -1, 6])
def test_general_scene_requires_enough_samples_for_fourier_order(count):
    with pytest.raises(ValueError, match='n_sampling'):
        Scene(
            create_single_facet_body(), 1.0, expansion_order=3,
            n_sampling=count,
        )
