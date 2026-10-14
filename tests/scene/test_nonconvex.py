"""Checks for sampled scene illumination and observer projection."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, LambertMaterial, Scene
from neastris.body import create_concave_body, create_single_facet_body
from neastris.coordinate import observer_direction, sun_direction
from neastris.geometry import Raycaster


def _visibility_waveform(azimuth):
    """Two smooth, band-limited visible fractions for known directions."""

    return np.array([
        0.5 + 0.2 * np.cos(azimuth) + 0.1 * np.sin(2 * azimuth),
        0.25 + 0.1 * np.cos(azimuth + 0.3),
    ])


def _projection_coefficients(scene, phase_angle=None):
    """Integrate the known visibility times positive directional incidence."""

    if phase_angle is None:
        phase_angle = scene.phase_angle
    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    azimuth = phase_angle - spin_phase
    mu = np.array([np.cos(azimuth), np.sin(azimuth)])
    samples = _visibility_waveform(azimuth) * np.maximum(mu, 0.0)
    basis = np.arange(scene.expansion_order + 1)[..., np.newaxis] * spin_phase
    return (
        2 * samples @ np.cos(basis).T / scene.n_sampling,
        2 * samples @ np.sin(basis).T / scene.n_sampling,
    )


def _projection_waveform(scene, times, phase_angle=None):
    """Reconstruct the projection series from independent integrals."""

    cosine, sine = _projection_coefficients(scene, phase_angle)
    phase = (
        np.arange(1, scene.expansion_order + 1)[..., np.newaxis]
        * scene.body.angular_frequency
        * np.atleast_1d(times)
    )
    result = (
        cosine[..., 0, np.newaxis] / 2
        + cosine[:, 1:] @ np.cos(phase)
        + sine[:, 1:] @ np.sin(phase)
    )
    return np.clip(result, 0.0, 1.0)


def test_general_scene_caches_observer_spectrum_and_independent_phases(
    smooth_scene,
):
    scene, directions = smooth_scene
    phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling

    assert len(directions) == 2 * scene.n_sampling
    assert_allclose(
        directions[: scene.n_sampling],
        sun_direction(phase, scene.pole),
        atol=1e-15,
    )
    assert_allclose(
        directions[scene.n_sampling :],
        observer_direction(phase, scene.pole, scene.phase_angle),
        atol=1e-15,
    )
    cosine, sine = _projection_coefficients(scene)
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
    ('method', 'phase_angle'),
    [('thermal_input_factor', 0.0), ('observer_visibility', None)],
)
@pytest.mark.parametrize(
    'times',
    [
        np.array([]),
        np.array([0.11]),
        np.array([0.0, 0.11, -0.23, 4.0]),
        0.11,
        np.float64(-0.23),
        np.array(0.5),
    ],
)
def test_general_scene_visibility_matches_projection_series(
    smooth_scene, method, phase_angle, times
):
    scene, directions = smooth_scene
    sampling_times = np.atleast_1d(times)
    expected = _projection_waveform(scene, sampling_times, phase_angle)

    actual = getattr(scene, method)(times)

    assert actual.shape == (2, sampling_times.size)
    assert_allclose(actual, expected, atol=1e-15)
    assert len(directions) == 2 * scene.n_sampling


def test_general_scene_projected_area_uses_observer_projection(smooth_scene):
    scene, _ = smooth_scene
    times = np.array([0.0, 0.11, -0.23, 4.0])
    expected = scene.body.areas[..., np.newaxis] * _projection_waveform(
        scene, times
    )

    assert_allclose(scene.projected_area(times), expected, atol=1e-15)


@pytest.mark.parametrize('solar_fraction', [0.0, 0.25, 1.0])
def test_general_scene_reflected_intensity_includes_solar_occultation(
    axis_facets, monkeypatch, solar_fraction
):
    observer_fraction = 0.6

    def visibility(caster, direction, offset=1e-3):
        fraction = solar_fraction if direction[2] > 0.75 else observer_fraction
        return np.array([fraction])

    monkeypatch.setattr(Raycaster, '_eval', visibility)
    scene = Scene(
        Body(axis_facets[2:], LambertMaterial(100.0, albedo=0.4), 4.0),
        1.0,
        phase_angle=np.pi / 3,
        pole=(0.0, 0.0),
        expansion_order=0,
        n_sampling=1,
    )
    times = np.array([0.0, 0.5, -1.0, 4.0])
    # Area is 0.5; solar and observer incidence cosines are 1 and 0.5.
    expected = (
        (scene.solar_flux / np.pi)
        * 0.4
        * solar_fraction
        * 0.5
        * observer_fraction
        * 0.5
    )

    reflection = scene.reflected_intensity(times)

    assert reflection.shape == (1, times.size)
    assert_allclose(reflection, expected, atol=1e-15)


def test_general_scene_concave_visibility_matches_direct_raycasting():
    scene = Scene(
        create_concave_body(),
        1.0,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        expansion_order=6,
        n_sampling=64,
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
    for direction, weight, (amplitude, phase) in zip(
        directions,
        weights,
        (
            (scene._thermal_input_coefficients, scene._thermal_input_phase),
            (
                scene._observer_visibility_coefficients,
                scene._observer_visibility_phase,
            ),
        ),
    ):
        visibility = np.column_stack([raycaster._eval(d) for d in direction])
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
    emitted = (
        scene.body.material.emissivity
        * 5.670374419e-8
        * (scene.equilibrium_temperature**4)
    )
    assert_allclose(
        emitted
        - (scene.body.material.emissivity * scene._thermal_coupling @ emitted),
        scene.thermal_input * scene.q0 / 2,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ('order', 'sample_count'), [(0, 1), (2, 5), (2, 9), (2, np.int64(9))]
)
@pytest.mark.parametrize(
    ('method', 'angle', 'coeff_attribute', 'phase_attribute'),
    [
        (
            'thermal_input_factor',
            0.0,
            '_thermal_input_coefficients',
            '_thermal_input_phase',
        ),
        (
            'observer_visibility',
            0.7,
            '_observer_visibility_coefficients',
            '_observer_visibility_phase',
        ),
    ],
)
def test_general_scene_single_facet_projection_includes_incidence(
    order, sample_count, method, angle, coeff_attribute, phase_attribute
):
    scene = Scene(
        create_single_facet_body(),
        1.0,
        phase_angle=0.7,
        expansion_order=order,
        n_sampling=sample_count,
    )
    spin_phase = 2 * np.pi * np.arange(scene.n_sampling) / scene.n_sampling
    projected = np.maximum(np.cos(angle - spin_phase), 0.0)
    basis = np.arange(order + 1)[..., np.newaxis] * spin_phase
    cosine = 2 * projected @ np.cos(basis).T / scene.n_sampling
    sine = 2 * projected @ np.sin(basis).T / scene.n_sampling
    amplitude = getattr(scene, coeff_attribute)[0]
    phase = getattr(scene, phase_attribute)[0]
    assert_allclose(amplitude * np.cos(phase), cosine, atol=1e-15)
    assert_allclose(amplitude * np.sin(phase), sine, atol=1e-15)

    times = np.array([0.0, 0.11, -0.23, 4.0])
    basis = np.arange(1, order + 1)[..., np.newaxis] * (
        scene.body.angular_frequency * times
    )
    expected = np.clip(
        cosine[0] / 2 + cosine[1:] @ np.cos(basis) + sine[1:] @ np.sin(basis),
        0.0,
        1.0,
    )
    actual = getattr(scene, method)(times)
    assert actual.shape == (1, times.size)
    assert_allclose(actual[0], expected, atol=1e-15)


@pytest.mark.parametrize('phase_angle', [0.7, np.pi])
def test_general_and_convex_projection_agree_for_constant_incidence(
    axis_facets,
    phase_angle,
):
    body = Body(axis_facets[2:], LambertMaterial(100.0), 4.0)
    settings = dict(
        phase_angle=phase_angle,
        pole=(0.0, 0.0),
        expansion_order=0,
    )
    general_scene = Scene(body, 1.0, **settings, n_sampling=1)
    convex_scene = ConvexScene(body, 1.0, **settings)
    times = np.array([0.0, 0.25, -0.7, 4.0])
    expected = np.full((1, times.size), max(np.cos(phase_angle), 0.0))

    assert_allclose(general_scene.observer_visibility(times), expected)
    assert_allclose(convex_scene.observer_visibility(times), expected)
    assert_allclose(
        general_scene.projected_area(times), convex_scene.projected_area(times)
    )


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
        changed.observer_visibility(times),
        _projection_waveform(changed, times),
        atol=1e-15,
    )
