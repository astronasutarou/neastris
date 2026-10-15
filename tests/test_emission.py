"""Checks for stable Planck radiance, including the zero-temperature limit."""

import numpy as np
import pytest
from astropy import units as u
from astropy.modeling.models import BlackBody as AstropyBlackbody
from numpy.testing import assert_allclose, assert_array_equal

from neastris.emission import Blackbody


@pytest.mark.parametrize('temperature', [100.0, 300.0, 1000.0])
def test_blackbody_matches_astropy_in_wien_and_long_wavelength_limits(
    temperature,
):
    wavelengths = np.array([1e-6, 1e-5, 1e-3, 1.0])
    reference = AstropyBlackbody(temperature=temperature * u.K)(
        wavelengths * u.m
    ).to_value(
        u.W / (u.sr * u.m**2 * u.um),
        equivalencies=u.spectral_density(wavelengths * u.m),
    )

    with np.errstate(all='raise'):
        actual = Blackbody(temperature)(wavelengths)

    assert actual.shape == (1, wavelengths.size)
    assert_allclose(actual[0], reference, rtol=1e-13, atol=0.0)


def test_blackbody_mixed_temperatures_preserve_axes_and_zero_radiance():
    temperatures = np.array([[[0.0], [100.0]], [[300.0], [0.0]]])
    wavelengths = np.array([1e-6, 1e-5])

    with np.errstate(all='raise'):
        actual = Blackbody(temperatures)(wavelengths)

    assert actual.shape == (2, 2, 2)
    assert np.all(np.isfinite(actual))
    assert_array_equal(actual[0, 0], [0.0, 0.0])
    assert_array_equal(actual[1, 1], [0.0, 0.0])
    assert np.all(actual[0, 1] > 0.0)
    assert np.all(actual[1, 0] > 0.0)


def test_blackbody_scalar_zero_temperature_and_wavelength():
    with np.errstate(all='raise'):
        actual = Blackbody(0.0)(1e-5)

    assert_array_equal(actual, [[0.0]])


def test_blackbody_cold_temperatures_have_no_radiance_floor_or_overflow():
    temperatures = np.array([[-1.0], [0.0], [1e-6]])

    with np.errstate(all='raise'):
        actual = Blackbody(temperatures)(np.array([1e-6, 1e-5]))

    assert_array_equal(actual, np.zeros((3, 2)))


def test_blackbody_preserves_nan_temperature():
    actual = Blackbody(np.array([[np.nan], [0.0]]))(np.array([1e-5]))

    assert np.isnan(actual[0, 0])
    assert actual[1, 0] == 0.0


def test_blackbody_preserves_empty_wavelength_axis():
    actual = Blackbody(np.full((2, 3, 1), 300.0))(np.array([]))

    assert actual.shape == (2, 3, 0)
