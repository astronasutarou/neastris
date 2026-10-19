"""Checks for hemispherical basis conventions, normalization, and domains."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import gammaln, sph_harm_y

from neastris.material.crater import (
    _hemispherical_degree,
    _hemispherical_indices,
    hemispherical_basis,
)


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
