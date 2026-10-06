"""Checks for Fourier parameters of incidence-weighted visibility."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import ConvexScene
from astris.body import create_concave_body, create_pyramid_body
from astris.geometry import Raycaster, sun_direction
from astris.scene.general import _visibility_fourier_parameters


@pytest.mark.parametrize('sample_count', [7, 8, 64])
def test_visibility_fourier_parameters_recover_independent_phases(
    sample_count,
):
    spin_phase = np.linspace(0, 2 * np.pi, sample_count, endpoint=False)
    expected_amplitude = np.array([
        [1.0, 0.15, 0.08, 0.04],
        [0.6, 0.06, 0.025, 0.015],
    ])
    expected_phase = np.array([
        [0.0, 0.3, -1.1, 2.1],
        [0.0, -0.6, 0.9, -2.4],
    ])
    visibility = np.broadcast_to(
        expected_amplitude[..., 0, np.newaxis] / 2.0, (2, sample_count)
    ).copy()
    for order in range(1, 4):
        visibility += expected_amplitude[..., order, np.newaxis] * np.cos(
            order * spin_phase - expected_phase[..., order, np.newaxis]
        )
    mu = np.broadcast_to([[0.8], [0.6]], visibility.shape)
    expected_amplitude *= mu[:, :1]
    original = visibility.copy()

    amplitude, phase = _visibility_fourier_parameters(3, visibility, mu)

    assert amplitude.shape == phase.shape == (2, 4)
    assert_allclose(amplitude, expected_amplitude, atol=1e-15)
    assert_allclose(phase, expected_phase, atol=1e-14)
    assert_array_equal(visibility, original)

    reconstructed = np.broadcast_to(
        amplitude[..., 0, np.newaxis] / 2.0, visibility.shape
    ).copy()
    for order in range(1, 4):
        reconstructed += amplitude[..., order, np.newaxis] * np.cos(
            order * spin_phase - phase[..., order, np.newaxis]
        )
    assert_allclose(reconstructed, visibility * mu, atol=1e-15)


def test_visibility_fourier_parameters_handle_constant_and_dark_facets():
    visibility = np.broadcast_to([[0.25], [0.0], [1.0], [1.0], [0.25]], (5, 8))
    mu = np.broadcast_to([[0.5], [0.5], [-0.5], [1.0], [0.0]], (5, 8))

    amplitude, phase = _visibility_fourier_parameters(3, visibility, mu)

    expected = np.zeros((5, 4))
    expected[:, 0] = [0.25, 0.0, 0.0, 2.0, 0.0]
    assert_array_equal(amplitude, expected)
    assert_array_equal(phase, np.zeros((5, 4)))


@pytest.mark.parametrize('sample_count', [1, 2, 9])
def test_visibility_fourier_parameters_zeroth_order_is_twice_mean(
    sample_count,
):
    visibility = np.full((1, sample_count), 0.5)
    mu = np.full((1, sample_count), 0.25)

    amplitude, phase = _visibility_fourier_parameters(0, visibility, mu)

    assert amplitude.shape == phase.shape == (1, 1)
    assert_allclose(amplitude, [[0.25]])
    assert_array_equal(phase, [[0.0]])


def test_raycast_convex_heating_matches_analytic_fourier_series():
    body = create_pyramid_body()
    scene = ConvexScene(body, 1.0, pole=(0.4, 0.6), expansion_order=6)
    sample_count = 1024
    times = np.linspace(0, body.rotation_period, sample_count, endpoint=False)
    visibility = Raycaster(body.vertices()).evaluate(
        scene.pole, n_sampling=sample_count
    )

    amplitude, phase = _visibility_fourier_parameters(
        scene.expansion_order, visibility, scene.solar_mu(times)
    )

    coeff, fundamental_phase = scene._fourier_parameters()
    order = np.arange(scene.expansion_order + 1)
    expected = coeff * np.exp(-1j * fundamental_phase[..., np.newaxis] * order)
    assert_allclose(amplitude * np.exp(-1j * phase), expected, atol=1e-5)


def test_raycast_concave_heating_matches_cosine_and_sine_integrals():
    body = create_concave_body()
    pole = (0.4, 0.6)
    sample_count = 512
    order = np.arange(7)
    spin_phase = np.linspace(0, 2 * np.pi, sample_count, endpoint=False)
    visibility = Raycaster(body.vertices()).evaluate(
        pole, n_sampling=sample_count
    )
    mu = body.normals(0.0) @ sun_direction(spin_phase, pole).T
    illumination = visibility * np.maximum(mu, 0.0)

    amplitude, phase = _visibility_fourier_parameters(6, visibility, mu)

    basis_phase = order[..., np.newaxis] * spin_phase
    cosine_coeff = 2.0 * illumination @ np.cos(basis_phase).T / sample_count
    sine_coeff = 2.0 * illumination @ np.sin(basis_phase).T / sample_count
    assert_allclose(amplitude * np.cos(phase), cosine_coeff, atol=1e-15)
    assert_allclose(amplitude * np.sin(phase), sine_coeff, atol=1e-15)
    assert np.any((visibility > 0.0) & (visibility < 1.0) & (mu > 0.0))


@pytest.mark.parametrize(
    ('order', 'error'), [(-1, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_visibility_fourier_parameters_reject_invalid_order(order, error):
    with pytest.raises(error, match='m must'):
        _visibility_fourier_parameters(order, np.ones((1, 8)), np.ones((1, 8)))


@pytest.mark.parametrize('sample_count', [0, 3, 4])
def test_visibility_fourier_parameters_require_enough_samples(sample_count):
    values = np.ones((1, sample_count))
    with pytest.raises(ValueError, match='samples'):
        _visibility_fourier_parameters(2, values, values)


@pytest.mark.parametrize(
    ('visibility', 'mu'),
    [([1.0], [1.0]), ([[1.0]], [1.0]), ([[1.0], [1.0]], [[1.0]])],
)
def test_visibility_fourier_parameters_require_matching_facet_and_phase_axes(
    visibility, mu
):
    with pytest.raises(ValueError, match='shape'):
        _visibility_fourier_parameters(0, visibility, mu)


@pytest.mark.parametrize('visibility', [-0.1, 1.1, np.nan, np.inf])
def test_visibility_fourier_parameters_reject_invalid_visibility(visibility):
    with pytest.raises(ValueError, match='visibility'):
        _visibility_fourier_parameters(0, [[visibility]], [[1.0]])


def test_visibility_fourier_parameters_reject_nonfinite_cosines():
    with pytest.raises(ValueError, match='mu'):
        _visibility_fourier_parameters(0, [[1.0]], [[np.nan]])
