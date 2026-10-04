"""Checks of clipped-cosine coefficients against known series and integrals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris.body import _cosmu_fourier_coefficients


def test_half_wave_cosine_series():
    coefficients = _cosmu_fourier_coefficients(6, np.array([1.0, 2.0]), [0, 0])
    expected = np.array([
        2 / np.pi,
        0.5,
        2 / (3 * np.pi),
        0,
        -2 / (15 * np.pi),
        0,
        2 / (35 * np.pi),
    ])

    assert_allclose(coefficients, [expected, 2 * expected], atol=1e-15)


def test_constant_and_unclipped_signals():
    # Include zero amplitude, both clipping boundaries, and full darkness.
    amplitude = np.array([0, 0, 0, 1, 1, 1, 1], dtype=float)
    offset = np.array([2, 0, -2, 2, 1, -1, -2], dtype=float)
    coefficients = _cosmu_fourier_coefficients(4, amplitude, offset)

    assert_array_equal(
        coefficients,
        [
            [4, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [4, 1, 0, 0, 0],
            [2, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    )


def test_partial_illumination_against_numerical_integrals():
    amplitude = np.array([0.3, 0.8, 1.0, 1.0, 1.0])
    offset = np.array([0.12, -0.2, 0.9, -0.999999, 0.999999])
    m = 12
    coefficients = _cosmu_fourier_coefficients(m, amplitude, offset)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    expected = np.empty_like(coefficients)

    for i, (A, B) in enumerate(zip(amplitude, offset)):
        # Gaussian quadrature over the interval where the signal is positive.
        h = np.arccos(-B / A)
        x = (nodes + 1) * h / 2
        signal = np.maximum(A * np.cos(x) + B, 0.0)
        basis = np.cos(np.arange(m + 1)[:, None] * x)
        expected[i] = h / np.pi * (basis @ (weights * signal))

    assert_allclose(coefficients, expected, atol=1e-13, rtol=1e-11)
    # A nonzero offset produces higher odd harmonics too.
    assert abs(coefficients[0, 3]) > 1e-3


@pytest.mark.parametrize('m', [0, 1, np.int64(5)])
def test_maximum_order_and_output_shape(m):
    coefficients = _cosmu_fourier_coefficients(m, [0, 0], [1, 2])

    assert coefficients.shape == (2, m + 1)
    assert_array_equal(coefficients[:, 0], [2, 4])
    assert_array_equal(coefficients[:, 1:], np.zeros((2, m)))


def test_empty_inputs():
    assert _cosmu_fourier_coefficients(5, [], []).shape == (0, 6)


@pytest.mark.parametrize(
    ('amplitude', 'offset'),
    [(1.0, [0]), ([[1]], [[0]]), ([1, 2], [0])],
)
def test_invalid_input_shapes(amplitude, offset):
    with pytest.raises(ValueError, match='shape'):
        _cosmu_fourier_coefficients(2, amplitude, offset)


@pytest.mark.parametrize(
    ('amplitude', 'offset'),
    [([-1], [0]), ([np.inf], [0]), ([1], [np.nan])],
)
def test_invalid_input_values(amplitude, offset):
    with pytest.raises(ValueError):
        _cosmu_fourier_coefficients(2, amplitude, offset)


@pytest.mark.parametrize(
    ('m', 'error'), [(-1, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_invalid_maximum_order(m, error):
    with pytest.raises(error, match='m must'):
        _cosmu_fourier_coefficients(m, [1], [0])
