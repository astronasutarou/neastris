"""Checks for spectral crater beaming against an analytic angular pattern."""

import numpy as np
import pytest
from numpy.testing import assert_allclose


@pytest.mark.parametrize(
    'direction_shape, wavelengths',
    [
        ((3,), 3),
        ((1,), 4),
        ((2, 3), 4),
        ((2, 1, 3), 4),
        ((2, 0), 3),
        ((2, 3), 0),
    ],
)
def test_projected_beaming_preserves_direction_and_wavelength_axes(
    projected_beaming,
    direction_shape,
    wavelengths,
):
    count = np.prod(direction_shape)
    solar_mu = np.linspace(0.15, 0.9, count).reshape(direction_shape)
    observer_mu = np.linspace(0.2, 0.8, count).reshape(direction_shape)
    azimuth = np.linspace(-0.7, 1.2, count).reshape(direction_shape)
    wavelength = np.geomspace(1e-6, 2e-5, wavelengths)
    opening_angle = 0.4

    actual = projected_beaming(
        solar_mu,
        observer_mu,
        azimuth,
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )

    s = solar_mu[..., np.newaxis]
    z = np.log10(wavelength * 500.0)[np.newaxis, ...]
    c0 = 1 + s + opening_angle + 0.05 * z
    c1 = 0.2 * s - 0.05 * opening_angle + 0.03 * z
    c2 = 0.3 * opening_angle + 0.04 * z + 0.1 * 0.8
    polar = (2 * observer_mu - 1)[..., np.newaxis]
    expected = (
        c0 / np.sqrt(2 * np.pi)
        + c1 * np.sqrt(3 / (2 * np.pi)) * polar
        - c2
        * np.sqrt(3 / (2 * np.pi))
        * np.sqrt(1 - polar**2)
        * np.cos(azimuth[..., np.newaxis])
    )

    assert actual.shape == (*direction_shape, wavelengths)
    assert_allclose(actual, expected, atol=1e-14)


def test_projected_beaming_broadcasts_scalar_directions(projected_beaming):
    observer_mu = np.array([0.2, 0.5, 0.8])
    wavelength = np.array([1e-6, 5e-6])
    actual = projected_beaming(
        0.4,
        observer_mu,
        0.3,
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )
    expected = projected_beaming(
        np.full(3, 0.4),
        observer_mu,
        np.full(3, 0.3),
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )

    assert actual.shape == (3, 2)
    assert_allclose(actual, expected)
    assert projected_beaming(
        0.4,
        0.5,
        0.3,
        np.array([1.0]),
        0.8,
        5e-6,
        500.0,
    ).shape == (1, 1)


def test_projected_beaming_broadcasts_direction_axes(projected_beaming):
    solar_mu = np.array([[0.2], [0.8]])
    observer_mu = np.array([0.1, 0.5, 0.9])
    azimuth = 0.3
    wavelength = np.array([5e-6, 10e-6])
    actual = projected_beaming(
        solar_mu,
        observer_mu,
        azimuth,
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )
    expected = np.stack([
        projected_beaming(
            solar,
            observer_mu,
            azimuth,
            np.array([1.0]),
            0.8,
            wavelength,
            500.0,
        )
        for solar in solar_mu[:, 0]
    ])

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected)


def test_projected_beaming_depends_on_wavelength_subsolar_temperature_product(
    projected_beaming,
):
    subsolar_temperature = 420.0
    observer = np.array([0.2, 0.5, 0.8])
    wavelength = np.array([5e-6, 10e-6])
    expected = projected_beaming(
        0.4,
        observer,
        0.3,
        np.array([1.0]),
        0.8,
        wavelength * subsolar_temperature / 500.0,
        500.0,
    )

    actual = projected_beaming(
        0.4,
        observer,
        0.3,
        np.array([1.0]),
        0.8,
        wavelength,
        subsolar_temperature,
    )

    assert actual.shape == (3, 2)
    assert_allclose(actual, expected)
