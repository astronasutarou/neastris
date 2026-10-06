"""Checks for cached visibility and heating spectra of general scenes."""

from dataclasses import FrozenInstanceError, replace
from weakref import ref

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, ConvexScene, Material, Scene
from astris.body import create_concave_body, create_single_facet_body
from astris.geometry import Raycaster, observer_direction, sun_direction
from astris.scene import general


def _visibility_waveform(azimuth):
    """Two smooth, band-limited visible fractions for known directions."""

    return np.array([
        0.5 + 0.2 * np.cos(azimuth) + 0.1 * np.sin(2 * azimuth),
        0.25 + 0.1 * np.cos(azimuth + 0.3),
    ])


def _observer_projection_coefficients(scene):
    """Integrate the known visibility times positive observer incidence."""

    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    azimuth = scene.phase_angle - spin_phase
    mu = np.array([np.cos(azimuth), np.sin(azimuth)])
    samples = _visibility_waveform(azimuth) * np.maximum(mu, 0.0)
    basis = np.arange(scene.expansion_order + 1)[..., np.newaxis] * spin_phase
    return (
        2 * samples @ np.cos(basis).T / scene.n_sampling,
        2 * samples @ np.sin(basis).T / scene.n_sampling,
    )


def _observer_projection_waveform(scene, times):
    """Reconstruct the projection series from independent integrals."""

    cosine, sine = _observer_projection_coefficients(scene)
    phase = (
        np.arange(1, scene.expansion_order + 1)[..., np.newaxis]
        * scene.body.angular_frequency * np.atleast_1d(times)
    )
    result = (
        cosine[..., 0, np.newaxis] / 2
        + cosine[:, 1:] @ np.cos(phase)
        + sine[:, 1:] @ np.sin(phase)
    )
    return np.clip(result, 0.0, 1.0)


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


def test_general_scene_caches_observer_spectrum_and_independent_phases(
    smooth_scene,
):
    scene, directions = smooth_scene
    phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling

    assert len(directions) == 2 * scene.n_sampling
    assert_allclose(
        directions[:scene.n_sampling], sun_direction(phase, scene.pole),
        atol=1e-15,
    )
    assert_allclose(
        directions[scene.n_sampling:],
        observer_direction(phase, scene.pole, scene.phase_angle), atol=1e-15,
    )
    cosine, sine = _observer_projection_coefficients(scene)
    amplitude = scene._observer_visibility_coefficients
    observer_phase = scene._observer_visibility_phase
    assert_allclose(amplitude * np.cos(observer_phase), cosine, atol=1e-15)
    assert_allclose(amplitude * np.sin(observer_phase), sine, atol=1e-15)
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
    [
        np.array([]), np.array([0.11]), np.array([0.0, 0.11, -0.23, 4.0]),
        0.11, np.float64(-0.23), np.array(0.5),
    ],
)
def test_general_scene_observer_visibility_matches_projection_series(
    smooth_scene, times
):
    scene, directions = smooth_scene
    sampling_times = np.atleast_1d(times)
    expected = _observer_projection_waveform(scene, sampling_times)

    actual = scene._observer_visibility(times)

    assert actual.shape == (2, sampling_times.size)
    assert_allclose(actual, expected, atol=1e-15)
    assert len(directions) == 2 * scene.n_sampling


def test_general_scene_projected_area_uses_observer_projection(smooth_scene):
    scene, _ = smooth_scene
    times = np.array([0.0, 0.11, -0.23, 4.0])
    expected = (
        scene.body.areas[..., np.newaxis]
        * _observer_projection_waveform(scene, times)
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
    weights = (
        np.maximum(
            scene.solar_mu(spin_phase / scene.body.angular_frequency), 0.0
        ),
        np.maximum(
            scene.observer_mu(spin_phase / scene.body.angular_frequency), 0.0
        ),
    )
    for direction, weight, (amplitude, phase) in zip(directions, weights, (
        (scene._thermal_input_coefficients, scene._thermal_input_phase),
        (scene._observer_visibility_coefficients,
         scene._observer_visibility_phase),
    )):
        visibility = np.column_stack([
            raycaster._eval(d) for d in direction
        ])
        samples.append(visibility)
        projected = visibility * weight
        cosine = 2 * projected @ np.cos(basis).T / scene.n_sampling
        sine = 2 * projected @ np.sin(basis).T / scene.n_sampling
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
def test_general_scene_single_facet_projection_includes_incidence(
    order, sample_count
):
    scene = Scene(
        create_single_facet_body(), 1.0, phase_angle=0.7,
        expansion_order=order, n_sampling=sample_count,
    )
    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    projected = np.maximum(np.cos(0.7 - spin_phase), 0.0)
    basis = np.arange(order + 1)[..., np.newaxis] * spin_phase
    cosine = 2 * projected @ np.cos(basis).T / scene.n_sampling
    sine = 2 * projected @ np.sin(basis).T / scene.n_sampling
    amplitude = scene._observer_visibility_coefficients[0]
    phase = scene._observer_visibility_phase[0]
    assert_allclose(amplitude * np.cos(phase), cosine, atol=1e-15)
    assert_allclose(amplitude * np.sin(phase), sine, atol=1e-15)


@pytest.mark.parametrize('phase_angle', [0.7, np.pi])
def test_general_and_convex_projection_agree_for_constant_incidence(
    axis_facets, phase_angle,
):
    body = Body(axis_facets[2:], Material(100.0), 4.0)
    settings = dict(
        phase_angle=phase_angle, pole=(0.0, 0.0), expansion_order=0,
    )
    general_scene = Scene(body, 1.0, **settings, n_sampling=1)
    convex_scene = ConvexScene(body, 1.0, **settings)
    times = np.array([0.0, 0.25, -0.7, 4.0])
    expected = np.full((1, times.size), max(np.cos(phase_angle), 0.0))

    assert_allclose(general_scene._observer_visibility(times), expected)
    assert_allclose(convex_scene._observer_visibility(times), expected)
    assert_allclose(
        general_scene.projected_area(times), convex_scene.projected_area(times)
    )


def test_general_scene_cached_spectra_are_read_only(smooth_scene):
    scene, _ = smooth_scene
    arrays = (
        '_observer_visibility_coefficients', '_observer_visibility_phase',
        '_thermal_input_coefficients', '_thermal_input_phase',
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
        '_raycaster', '_spin_phase', '_solar_visibility_samples',
        '_observer_visibility_samples',
    ):
        assert not hasattr(scene, name)

    times = np.array([0.0, 0.11, -0.23, 4.0])
    expected_visibility = _observer_projection_waveform(scene, times)
    expected_temperature = scene.surface_temperature(times)

    def reject_raycasting(*args, **kwargs):
        pytest.fail('raycasting must not occur after initialization')

    monkeypatch.setattr(Raycaster, '_eval', reject_raycasting)
    monkeypatch.setattr(Raycaster, 'facet_visibility', reject_raycasting)
    monkeypatch.setattr(Scene, 'observer_mu', reject_raycasting)

    assert_allclose(scene._observer_visibility(times), expected_visibility)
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

    monkeypatch.setattr(general, 'Raycaster', capture_raycaster)
    scene = Scene(create_concave_body(), 1.0, n_sampling=64)

    assert len(references) == 2
    assert all(reference() is None for reference in references)
    assert not hasattr(scene, '_raycaster')


def test_general_scene_rebuilds_visibility_when_phase_angle_changes(
    smooth_scene,
):
    scene, directions = smooth_scene
    changed = replace(scene, phase_angle=-0.3)

    assert len(directions) == 4 * scene.n_sampling
    assert_array_equal(
        changed._thermal_input_coefficients,
        scene._thermal_input_coefficients,
    )
    assert_array_equal(
        changed._thermal_input_phase, scene._thermal_input_phase
    )
    times = np.array([0.0, 0.11, -0.23, 4.0])
    assert_allclose(
        changed._observer_visibility(times),
        _observer_projection_waveform(changed, times),
        atol=1e-15,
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
