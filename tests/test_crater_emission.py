"""Checks for scaled blackbody radiance on spherical crater walls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.emission import Blackbody
from neastris.material.crater import SphericalCrater


def test_crater_bb_recovers_planck_radiance_with_broadcast_inputs():
    crater = SphericalCrater(
        np.cos(np.pi / 6),
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
    )
    theta = np.array([[0.0], [np.pi / 6], [np.pi / 3]])
    phi = np.array([[0.0], [np.pi / 2], [np.pi]])
    wavelength = np.array([5e-6, 10e-6, 20e-6])
    temperature = np.array([250.0, 300.0, 350.0])
    local_temperature = temperature * crater.u4(theta, phi) ** 0.25
    expected = Blackbody(local_temperature).radiance(wavelength)

    factor = crater.bb(theta, phi, wavelength, temperature)
    radiance = (
        (2.0 * 6.62607015e-34 * 2.99792458e8**2)
        / wavelength**5
        * factor
        * 1e-6
    )

    assert factor.shape == (3, 3)
    assert_allclose(radiance, expected, rtol=1e-14)


@pytest.mark.parametrize(
    ('exponent', 'expected'),
    [(np.log(2.0), 1.0), (1e-12, 1e12 - 0.5), (1000.0, 0.0)],
    ids=['unit-factor', 'rayleigh-jeans-limit', 'wien-limit'],
)
def test_crater_bb_handles_scalar_inputs_and_spectral_limits(
    exponent,
    expected,
):
    crater = SphericalCrater(
        1.0,
        0.0,
        albedo=0.2,
        emissivity=0.85,
    )
    temperature = 300.0
    wavelength = (
        6.62607015e-34 * 2.99792458e8 / (1.380649e-23 * temperature * exponent)
    )

    with np.errstate(all='raise'):
        factor = crater.bb(0.0, 0.0, wavelength, temperature)

    assert isinstance(factor, np.ndarray)
    assert factor.shape == ()
    assert_allclose(factor, expected, rtol=1e-14)


@pytest.mark.parametrize(
    ('mu_sun', 'temperature'),
    [(-0.5, 300.0), (0.0, 300.0)],
)
def test_crater_bb_is_zero_at_zero_local_temperature(mu_sun, temperature):
    crater = SphericalCrater(
        mu_sun,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
    )

    with np.errstate(all='raise'):
        factor = crater.bb(0.0, 0.0, np.array([5e-6, 10e-6]), temperature)

    assert_array_equal(factor, np.zeros(2))


def test_crater_bb_preserves_empty_broadcast_dimensions():
    crater = SphericalCrater(
        0.6,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
    )

    factor = crater.bb(
        np.empty((0, 1)),
        0.0,
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert factor.shape == (0, 2)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('wavelength', 0.0),
        ('wavelength', -1e-6),
        ('wavelength', np.nan),
        ('wavelength', np.inf),
        ('temperature', 0.0),
        ('temperature', -1.0),
        ('temperature', np.nan),
        ('temperature', np.inf),
    ],
)
def test_crater_bb_rejects_invalid_wavelengths_and_temperatures(name, value):
    crater = SphericalCrater(
        0.6,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
    )
    arguments = {'wavelength': 10e-6, 'temperature': 300.0, name: value}

    with pytest.raises(ValueError):
        crater.bb(0.0, 0.0, **arguments)
