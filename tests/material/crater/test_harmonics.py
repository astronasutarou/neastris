"""Checks for hemisphere basis orthogonality and expansion coefficients."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import gammaln, sph_harm_y

from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    _hemispherical_degree,
    estimate_hemispherical_coefficients,
    hemispherical_basis,
    evaluate_hemispherical_expansion,
)


def _uniform_grid():
    """Return equal-area midpoint directions on the hemisphere."""

    mu, phi = np.meshgrid(
        (np.arange(16) + 0.5) / 16,
        np.linspace(-np.pi, np.pi, 8, endpoint=False),
        indexing='ij',
    )
    return mu.ravel(), phi.ravel()


@pytest.mark.parametrize('degree', [0, 1, 4, 10])
def test_indices_cover_complete_degrees_in_coefficient_order(degree):
    n, m = _hemispherical_indices(degree)
    pairs = list(zip(n, m))

    assert pairs == [(i, j) for i in range(degree + 1) for j in range(i + 1)]
    assert _hemispherical_degree(n.size) == degree


def test_low_degree_basis_matches_analytic_normalization_and_phase():
    mu = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    phi = np.array([-np.pi, -0.7, 0.0, 0.4, np.pi])
    z = 2 * mu - 1
    expected = np.column_stack((
        np.full(mu.size, 1 / np.sqrt(2 * np.pi)),
        np.sqrt(3 / (2 * np.pi)) * z,
        -np.sqrt(3 / (2 * np.pi)) * np.sqrt(1 - z**2) * np.cos(phi),
        np.sqrt(5 / (2 * np.pi)) * (3 * z**2 - 1) / 2,
    ))

    actual = hemispherical_basis([0, 1, 1, 2], [0, 0, 1, 0], mu, phi)

    assert_allclose(actual, expected, atol=1e-15)


def test_real_basis_preserves_bundled_coefficient_convention():
    n, m = _hemispherical_indices(6)
    mu = np.array([-1.0, -0.2, 0.0, 1e-12, 0.2, 0.5, 0.8, 1 - 1e-12, 1.0])
    phi = np.linspace(-np.pi, np.pi, mu.size)
    theta = np.arccos(2 * np.maximum(mu, 0.0) - 1)[..., np.newaxis]
    expected = (
        np.where(m == 0, np.sqrt(2.0), 2.0)
        * np.real(sph_harm_y(n, m, theta, 0.0))
        * np.cos(m * phi[..., np.newaxis])
    )
    expected[mu < 0] = 0.0

    actual = hemispherical_basis(n, m, mu, phi)

    assert actual.dtype.kind == 'f'
    assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize('degree', [6, 100])
def test_sectoral_basis_stays_finite_and_normalized_at_high_degree(degree):
    phi = 0.13
    expected = (
        (-1.0) ** degree
        * np.sqrt((2 * degree + 1) / np.pi)
        * np.exp(
            0.5 * gammaln(2 * degree + 1)
            - degree * np.log(2.0)
            - gammaln(degree + 1)
        )
        * np.cos(degree * phi)
    )

    with np.errstate(all='raise'):
        actual = hemispherical_basis(degree, degree, 0.5, phi)

    assert_allclose(actual, [[expected]], rtol=1e-13, atol=1e-14)


def test_basis_is_orthonormal_over_the_hemisphere():
    nodes, weights = np.polynomial.legendre.leggauss(24)
    phi_nodes = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    mu, phi = np.meshgrid((nodes + 1) / 2, phi_nodes, indexing='ij')
    weights = np.repeat(weights / 2, phi_nodes.size) * (
        2 * np.pi / phi_nodes.size
    )
    n, m = _hemispherical_indices(5)
    basis = hemispherical_basis(n, m, mu.ravel(), phi.ravel())

    gram = basis.T @ (weights[..., np.newaxis] * basis)

    assert_allclose(gram, np.eye(n.size), atol=3e-14)


def test_basis_broadcasts_scalar_indices_and_azimuths():
    mu = np.array([0.1, 0.5, 0.9])
    actual = hemispherical_basis(1, [0, 1], mu, 0.4)

    assert actual.shape == (3, 2)
    assert_allclose(
        actual[:, 0],
        np.sqrt(3 / (2 * np.pi)) * (2 * mu - 1),
        atol=1e-15,
    )
    assert_allclose(
        actual[:, 1],
        -np.sqrt(3 / (2 * np.pi))
        * np.sqrt(1 - (2 * mu - 1) ** 2)
        * np.cos(0.4),
    )
    assert hemispherical_basis(0, 0, 0.5, 0.0).shape == (1, 1)
    assert hemispherical_basis(1, [0, 1], np.array([]), 0.0).shape == (
        0,
        2,
    )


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
def test_projection_rejects_invalid_maximum_degrees(max_degree):
    with pytest.raises(ValueError):
        estimate_hemispherical_coefficients(
            max_degree,
            np.ones(2),
            np.array([0.2, 0.8]),
            np.zeros(2),
        )


@pytest.mark.parametrize(
    ('n', 'm', 'mu', 'phi'),
    [
        (-1, 0, 0.5, 0.0),
        (1, -1, 0.5, 0.0),
        (1, 2, 0.5, 0.0),
        (1.5, 0, 0.5, 0.0),
        (1, 0.5, 0.5, 0.0),
        (0, 0, -1.1, 0.0),
        (0, 0, 1.1, 0.0),
        (0, 0, np.nan, 0.0),
        (0, 0, 0.5, np.inf),
        ([[1]], 0, 0.5, 0.0),
        (0, 0, [[0.5]], 0.0),
        (0, 0, [0.2, 0.8], [0.0, 0.1, 0.2]),
        ([0, 1], [0, 0, 0], 0.5, 0.0),
    ],
)
def test_basis_rejects_invalid_indices_and_directions(n, m, mu, phi):
    with pytest.raises(ValueError):
        hemispherical_basis(n, m, mu, phi)


@pytest.mark.parametrize('values', [np.array(1.0), np.empty(0), np.ones(3)])
def test_projection_rejects_empty_or_mismatched_sample_axes(values):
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


@pytest.mark.parametrize('mu', [-1.0, -0.5, -1e-12])
def test_basis_and_reconstruction_are_zero_for_negative_mu(mu):
    n, m = _hemispherical_indices(3)
    with np.errstate(all='raise'):
        basis = hemispherical_basis(n, m, mu, 0.3)
        value = evaluate_hemispherical_expansion(np.ones((2, n.size)), mu, 0.3)

    assert_array_equal(basis, np.zeros((1, n.size)))
    assert_array_equal(value, np.zeros((1, 2)))


def test_negative_mu_mask_preserves_nonnegative_direction_values():
    mu = np.array([-1.0, -0.2, 0.0, 0.3, 1.0])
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
