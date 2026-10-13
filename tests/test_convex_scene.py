"""Checks for analytic convex illumination and harmonic phases."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, LambertMaterial


def test_solar_mu_parameters_for_polar_spin(axis_facets):
    scene = ConvexScene(
        Body(axis_facets[:2], LambertMaterial(200.0), 4.0), 1.0
    )
    parameters = scene._solar_mu()
    assert isinstance(parameters, tuple)
    amplitude, phase, offset = parameters
    assert_allclose(amplitude, [1, 1], atol=1e-15)
    assert_allclose(phase, [0, -np.pi / 2], atol=1e-15)
    assert_allclose(offset, [0, 0], atol=1e-15)


def test_solar_mu_reproduces_rotation_about_diagonal_axis(axis_facets):
    body = Body(axis_facets, LambertMaterial(200.0), rotation_period=12.0)
    scene = ConvexScene(body, 1.0, pole=(np.pi / 4, np.arcsin(1 / np.sqrt(3))))
    initial = scene.normals(0)
    # Positive 120 degrees about (1, 1, 1) cycles external components.
    assert_allclose(scene.normals(4), initial[:, [2, 0, 1]], atol=1e-15)
    amplitude, phase, offset = scene._solar_mu()
    times = np.array([0.0, 4.0, 8.0, 12.0])
    mu = (
        amplitude[..., np.newaxis]
        * np.cos(body.angular_frequency * times - phase[..., np.newaxis])
        + offset[..., np.newaxis]
    )
    expected = np.column_stack((
        initial[:, 0],
        initial[:, 2],
        initial[:, 1],
        initial[:, 0],
    ))
    assert_allclose(mu, expected, atol=1e-15)


def test_solar_mu_zero_amplitude_has_zero_phase(axis_facets):
    scene = ConvexScene(
        Body(axis_facets, LambertMaterial(200.0), 4.0), 1.0, pole=(0.0, 0.0)
    )
    amplitude, phase, offset = scene._solar_mu()
    assert_array_equal(amplitude, [0, 0, 0])
    assert_array_equal(phase, [0, 0, 0])
    assert_array_equal(offset, [0, 0, 1])


@pytest.mark.parametrize('facet_count', [1, 2, 3])
def test_q0_has_one_coefficient_per_facet(axis_facets, facet_count):
    scene = ConvexScene(
        Body(axis_facets[:facet_count], LambertMaterial(100.0), 100.0), 1.0
    )
    assert scene.q0.shape == (facet_count,)
    assert_allclose(
        scene.q0, np.array([2 / np.pi, 2 / np.pi, 0])[:facet_count], atol=1e-15
    )


def test_convex_heating_harmonics_match_clipped_geometric_incidence(
    axis_facets,
):
    scene = ConvexScene(
        Body(axis_facets, LambertMaterial(200.0), 100.0),
        1.0,
        pole=(0.4, 0.6),
        expansion_order=6,
    )
    times = np.linspace(0, scene.body.rotation_period, 8192, endpoint=False)
    heating = np.maximum(scene.solar_mu(times), 0.0)
    spectrum = 2.0 * np.fft.rfft(heating, axis=1) / times.size

    for order in range(scene.expansion_order + 1):
        coeff, phase = scene._harmonic_parameters(order)
        assert_allclose(
            spectrum[:, order], coeff * np.exp(-1j * phase), atol=2e-7
        )
