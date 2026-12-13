"""Checks for zero, inactive, and nighttime beaming inputs."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material import surface


@pytest.mark.parametrize('subsolar_temperature', [0.0, -10.0])
def test_projected_beaming_zeroes_nonpositive_subsolar_temperatures(
    projected_beaming,
    subsolar_temperature,
):
    solar_mu = np.array([-0.2, 0.0, 0.4])
    observer = np.array([0.2, 0.5, 0.8])
    wavelength = np.array([5e-6, 10e-6])

    with np.errstate(all='raise'):
        actual = projected_beaming(
            solar_mu,
            observer,
            0.3,
            np.array([1.0]),
            0.8,
            wavelength,
            subsolar_temperature,
        )

    assert actual.shape == (3, 2)
    assert_array_equal(actual, np.zeros((3, 2)))


def test_projected_beaming_skips_only_nonpositive_wavelengths(
    projected_beaming,
):
    solar = np.array([0.4, 0.5, 0.6])
    observer = np.array([0.3, 0.5, 0.7])
    wavelength = np.array([0.0, 5e-6, -1e-6, 10e-6])
    positive = wavelength > 0.0
    expected = np.zeros((3, 4))
    expected[:, positive] = projected_beaming(
        solar,
        observer,
        0.2,
        np.array([1.0]),
        0.8,
        wavelength[positive],
        500.0,
    )

    with np.errstate(all='raise'):
        actual = projected_beaming(
            solar,
            observer,
            0.2,
            np.array([1.0]),
            0.8,
            wavelength,
            500.0,
        )

    assert_allclose(actual, expected)
    assert_array_equal(actual[:, ~positive], 0.0)


def test_projected_beaming_zeroes_hidden_and_out_of_grid_values(
    projected_beaming,
):
    actual = projected_beaming(
        np.array([-0.2, 0.5, 0.8]),
        np.array([0.5, -0.3, 0.7]),
        np.zeros(3),
        np.array([1.0]),
        0.8,
        np.array([1e-9, 5e-6]),
        500.0,
    )

    assert_array_equal(actual[0], [0.5, 0.5])
    assert_array_equal(actual[1], 0.0)
    assert actual[2, 0] == 0.0
    assert actual[2, 1] > 0.0


def test_projected_beaming_evaluates_only_active_directions(
    projected_beaming,
    monkeypatch,
):
    solar = np.array([[0.0, 0.5, 0.7], [0.2, -0.1, 0.9]])
    observer = np.array([[0.4, 0.0, -0.2], [0.5, 0.7, 0.9]])
    azimuth = np.arange(6).reshape(2, 3) / 5
    wavelength = np.array([5e-6, 10e-6])
    expected = np.zeros((2, 3, 2))
    expected[1, 1] = 0.7
    for i, j in [(0, 1), (1, 0), (1, 2)]:
        expected[i, j] = projected_beaming(
            solar[i, j],
            observer[i, j],
            azimuth[i, j],
            np.array([1.0]),
            0.8,
            wavelength,
            500.0,
        )[0]
    original_basis = surface.hemispherical_basis
    evaluated = []

    def capture_basis(n, m, mu, phi):
        evaluated.append((mu.copy(), phi.copy()))
        return original_basis(n, m, mu, phi)

    monkeypatch.setattr(surface, 'hemispherical_basis', capture_basis)
    actual = projected_beaming(
        solar,
        observer,
        azimuth,
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected)
    assert len(evaluated) == 1
    assert_array_equal(evaluated[0][0], [0.0, 0.5, 0.9])
    assert_array_equal(evaluated[0][1], [0.2, 0.6, 1.0])
    assert np.any(actual[0, 1] != 0.0)


@pytest.mark.parametrize(
    ('solar', 'observer', 'wavelength', 'expected'),
    [
        (-0.2, 0.5, np.array([5e-6, 10e-6]), np.array([[0.5, 0.5]])),
        (0.5, -0.1, np.array([5e-6, 10e-6]), np.zeros((1, 2))),
        (0.5, 0.5, np.array([0.0, -1e-6]), np.zeros((1, 2))),
        (np.array([]), np.array([]), 5e-6, np.empty((0, 1))),
        (
            np.array([[-0.2], [-0.8]]),
            np.array([0.0, 0.5, -0.1]),
            5e-6,
            np.array([[[0.0], [0.5], [0.0]], [[0.0], [0.5], [0.0]]]),
        ),
    ],
)
def test_projected_beaming_skips_empty_or_inactive_calculations(
    projected_beaming,
    monkeypatch,
    solar,
    observer,
    wavelength,
    expected,
):
    def reject_calculation(*args, **kwargs):
        pytest.fail('inactive inputs must not calculate basis or interpolate')

    monkeypatch.setattr(surface, 'hemispherical_basis', reject_calculation)
    actual = projected_beaming(
        solar,
        observer,
        0.3,
        np.array([1.0]),
        0.8,
        wavelength,
        500.0,
    )
    assert actual.shape == expected.shape
    assert_array_equal(actual, expected)


def test_night_beaming_handles_nonpositive_wavelengths(
    projected_beaming,
):
    observer = np.array([[-0.2, 0.0, 0.3], [0.5, 0.8, 1.0]])
    wavelength = np.array([-1e-6, 0.0, 1e-9, 5e-6, 1e-3])
    expected = np.where(
        wavelength > 0.0,
        np.maximum(observer, 0.0)[..., np.newaxis],
        0.0,
    )

    with np.errstate(all='raise'):
        actual = projected_beaming(
            -0.2,
            observer,
            0.7,
            np.array([1.0]),
            0.8,
            wavelength,
            500.0,
        )

    assert actual.shape == (2, 3, 5)
    assert_array_equal(actual, expected)
