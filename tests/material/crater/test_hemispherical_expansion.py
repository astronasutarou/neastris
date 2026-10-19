"""Checks for normalized coefficient fits and hemispherical reconstruction."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    estimate_hemispherical_coefficients,
    evaluate_hemispherical_expansion,
    hemispherical_basis,
)


def _uniform_grid():
    """Return equal-area midpoint directions on the hemisphere."""

    mu, phi = np.meshgrid(
        (np.arange(16) + 0.5) / 16,
        np.linspace(-np.pi, np.pi, 8, endpoint=False),
        indexing='ij',
    )
    return mu.ravel(), phi.ravel()


@pytest.mark.parametrize('batch_shape', [(), (2,), (2, 3)])
def test_least_squares_preserves_batches_and_recovers_normalized_linear_field(
    batch_shape,
):
    mu, phi = _uniform_grid()
    slopes = (
        np.arange(np.prod(batch_shape, dtype=int)).reshape(
            batch_shape,
        )
        + 1.0
    ) / 25.0
    z = (2 * mu - 1).reshape((mu.size,) + (1,) * len(batch_shape))
    values = 0.5 + slopes * z
    expected = np.zeros(batch_shape + (6,))
    expected[..., 0] = np.sqrt(np.pi / 2)
    expected[..., 1] = slopes * np.sqrt(2 * np.pi / 3)

    coeff = estimate_hemispherical_coefficients(2, values, mu, phi)

    assert coeff.shape == batch_shape + (6,)
    assert_allclose(coeff, expected, atol=1e-14)
    assert_allclose(
        evaluate_hemispherical_expansion(coeff, mu, phi), values, atol=1e-14
    )


def test_least_squares_recovers_known_cosine_modes():
    rng = np.random.default_rng(731)
    mu = rng.uniform(0.0, 1.0, 64)
    phi = rng.uniform(-np.pi, np.pi, mu.size)
    z = 2 * mu - 1
    values = (
        0.5
        + 0.3 * np.sqrt(3 / (2 * np.pi)) * z
        - 0.4 * np.sqrt(3 / (2 * np.pi)) * np.sqrt(1 - z**2) * np.cos(phi)
    )

    coeff = estimate_hemispherical_coefficients(1, values, mu, phi)

    assert_allclose(coeff, [np.sqrt(np.pi / 2), 0.3, 0.4], atol=1e-14)


@pytest.mark.parametrize('batch_shape', [(), (2,), (2, 3)])
def test_reconstruction_contracts_only_the_coefficient_axis(batch_shape):
    coeff = (
        np.arange(
            np.prod(batch_shape + (3,)),
            dtype=float,
        ).reshape(batch_shape + (3,))
        / 5
    )
    mu = np.array([0.0, 0.2, 0.7, 1.0])
    phi = np.array([0.3, -1.4, 0.0, 0.9])
    z = (2 * mu - 1).reshape((mu.size,) + (1,) * len(batch_shape))
    phi = phi.reshape((mu.size,) + (1,) * len(batch_shape))
    expected = (
        coeff[..., 0] / np.sqrt(2 * np.pi)
        + coeff[..., 1] * np.sqrt(3 / (2 * np.pi)) * z
        - coeff[..., 2]
        * np.sqrt(3 / (2 * np.pi))
        * np.sqrt(1 - z**2)
        * np.cos(phi)
    )

    actual = evaluate_hemispherical_expansion(coeff, mu, phi.ravel())

    assert actual.shape == (mu.size,) + batch_shape
    assert_allclose(actual, expected, atol=1e-15)
    assert (
        evaluate_hemispherical_expansion(coeff, 0.7, 0.0).shape
        == (1,) + batch_shape
    )


def test_flat_crater_intensity_has_the_expected_hemisphere_expansion():
    crater = SphericalCrater(
        1.0,
        0.0,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=1.0,
    )
    mu, phi = _uniform_grid()
    wavelength = np.array([5e-6, 10e-6])
    wavelength_temperature = wavelength * 320.0
    values = crater.intensity(
        mu,
        phi,
        wavelength_temperature,
        n_sample=4,
        seed=18,
    )
    factor = crater.bb(0.0, 0.0, wavelength_temperature)
    expected = np.zeros((2, 3))
    expected[:, 0] = np.sqrt(np.pi / 2)
    expected[:, 1] = np.sqrt(np.pi / 6)

    coeff = estimate_hemispherical_coefficients(
        1,
        values / factor,
        mu,
        phi,
    )

    assert_allclose(values, mu[..., np.newaxis] * factor)
    assert_allclose(coeff, expected, atol=1e-14)


@pytest.mark.parametrize('degree', [0, 2, 7, 12])
def test_normalized_constant_field_has_no_spurious_high_order_modes(degree):
    rng = np.random.default_rng(42)
    mu = rng.uniform(0.0, 1.0, 256)
    phi = rng.uniform(-np.pi, np.pi, mu.size)
    expected = np.zeros((degree + 1) * (degree + 2) // 2)
    expected[0] = np.sqrt(np.pi / 2)

    coeff = estimate_hemispherical_coefficients(
        degree,
        np.full(mu.size, 0.5),
        mu,
        phi,
    )

    assert_array_equal(coeff, expected)
    assert_allclose(
        evaluate_hemispherical_expansion(coeff, mu, -phi),
        0.5,
        atol=1e-15,
    )


def test_least_squares_residual_does_not_increase_with_degree():
    rng = np.random.default_rng(42)
    mu = rng.uniform(0.0, 1.0, 256)
    phi = rng.uniform(-np.pi, np.pi, mu.size)
    values = np.exp(2 * mu - 1) / (2 * np.sinh(1.0))
    errors = []

    for degree in range(8):
        coeff = estimate_hemispherical_coefficients(
            degree,
            values,
            mu,
            phi,
        )
        residual = evaluate_hemispherical_expansion(coeff, mu, phi) - values
        errors.append(np.mean(residual**2))
        assert coeff[0] == np.sqrt(np.pi / 2)

    assert np.all(np.diff(errors) <= 1e-14)
    assert errors[-1] < errors[0] * 1e-8


@pytest.mark.parametrize('batch_shape', [(0,), (2, 0)])
def test_least_squares_preserves_empty_value_batches(batch_shape):
    mu = np.array([0.1, 0.3, 0.6, 0.9])
    phi = np.array([-2.0, -0.5, 0.4, 1.8])
    coeff = estimate_hemispherical_coefficients(
        2,
        np.empty((mu.size,) + batch_shape),
        mu,
        phi,
    )

    assert coeff.shape == batch_shape + (6,)


@pytest.mark.parametrize('max_degree', [-1, 1.5])
def test_fit_rejects_invalid_maximum_degrees(max_degree):
    with pytest.raises(ValueError):
        estimate_hemispherical_coefficients(
            max_degree,
            np.ones(2),
            np.array([0.2, 0.8]),
            np.zeros(2),
        )


@pytest.mark.parametrize('values', [np.array(1.0), np.empty(0), np.ones(3)])
def test_fit_rejects_empty_or_mismatched_sample_axes(values):
    with pytest.raises(ValueError):
        estimate_hemispherical_coefficients(
            1,
            values,
            np.array([0.2, 0.8]),
            np.zeros(2),
        )


@pytest.mark.parametrize('coeff', [np.array(1.0), np.empty(0), np.ones(2)])
def test_reconstruction_rejects_incomplete_coefficient_sequences(coeff):
    with pytest.raises(ValueError):
        evaluate_hemispherical_expansion(coeff, 0.5, 0.0)


@pytest.mark.parametrize('mu', [-1.1, 1.1, np.nan])
def test_reconstruction_rejects_invalid_polar_angle_cosines(mu):
    with pytest.raises(ValueError):
        evaluate_hemispherical_expansion(np.ones(3), mu, 0.0)


def test_negative_directions_do_not_change_visible_expansion_values():
    mu = np.array([-1.0, -1e-12, 0.0, 0.3, 1.0])
    phi = np.linspace(-np.pi, np.pi, mu.size)
    n, m = _hemispherical_indices(3)
    coeff = np.arange(2 * n.size).reshape((2, n.size)) / 5

    with np.errstate(all='raise'):
        basis = hemispherical_basis(n, m, mu, phi)
        value = evaluate_hemispherical_expansion(coeff, mu, phi)

    assert_array_equal(basis[:2], np.zeros((2, n.size)))
    assert_array_equal(value[:2], np.zeros((2, 2)))
    assert_allclose(
        basis[2:],
        hemispherical_basis(n, m, mu[2:], phi[2:]),
    )
    assert_allclose(
        value[2:], evaluate_hemispherical_expansion(coeff, mu[2:], phi[2:])
    )
    assert_allclose(basis[2:, 0], 1 / np.sqrt(2 * np.pi))


def test_reconstruction_preserves_an_empty_direction_axis():
    actual = evaluate_hemispherical_expansion(
        np.ones((2, 3)), np.empty(0), 0.0
    )

    assert_array_equal(actual, np.empty((0, 2)))
