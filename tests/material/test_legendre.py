"""Checks for tensor-product Legendre fits of parameter grids."""

import numpy as np
import pytest
from numpy.polynomial.legendre import legvander
from numpy.testing import assert_allclose

from neastris.material.legendre import (
    _fit_legendre_grid,
    _legendre_coordinate,
)


@pytest.mark.parametrize('ndim', [3, 5])
def test_tensor_fit_recovers_mixed_terms_and_trailing_values(ndim):
    axes = [np.linspace(0.2 * i, 1.0 + i, 4 + i) for i in range(ndim)]
    axes[1] = axes[1][::-1]
    expected = np.zeros((3,) * ndim + (2,))
    expected[(0,) * ndim] = (0.7, -0.2)
    expected[(1,) * ndim] = (-0.3, 0.4)
    expected[(2, 0) + (1,) * (ndim - 2)] = (0.1, 0.6)
    samples = expected
    for axis, coordinates in enumerate(axes):
        x = _legendre_coordinate(coordinates, coordinates)
        samples = np.moveaxis(
            np.tensordot(legvander(x, 2), samples, axes=(1, axis)),
            0,
            axis,
        )

    actual = _fit_legendre_grid(samples, axes, degree=2)

    assert actual.shape == expected.shape
    assert_allclose(actual, expected, atol=2e-15)


def test_tensor_fit_matches_full_least_squares_for_noisy_samples():
    axes = [np.array([-0.5, 0.0, 0.4, 1.0]), np.linspace(2.0, 5.0, 5)]
    samples = np.random.default_rng(37).normal(size=(4, 5, 3))
    x, y = np.meshgrid(
        *[_legendre_coordinate(axis, axis) for axis in axes], indexing='ij',
    )
    design = np.einsum(
        '...i,...j->...ij', legvander(x, 2), legvander(y, 2),
    ).reshape(-1, 9)
    expected = np.linalg.lstsq(
        design, samples.reshape(-1, 3), rcond=None,
    )[0].reshape(3, 3, 3)

    assert_allclose(
        _fit_legendre_grid(samples, axes, degree=2), expected, atol=2e-14,
    )


@pytest.mark.parametrize(
    ('axis', 'degree', 'message'),
    [
        ([0.0], 0, 'finite and monotonic'),
        ([0.0, 0.0], 0, 'finite and monotonic'),
        ([0.0, np.nan], 0, 'finite and monotonic'),
        ([0.0, 1.0], 2, 'below each grid size'),
        ([0.0, 1.0], -1, 'nonnegative integer'),
    ],
)
def test_tensor_fit_rejects_invalid_coordinate_grids(axis, degree, message):
    with pytest.raises(ValueError, match=message):
        _fit_legendre_grid(np.zeros(len(axis)), [np.asarray(axis)], degree)
