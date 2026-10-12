"""Checks for paired facet directions and spectral crater beaming."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import RegularGridInterpolator

from astris.material import surface
from astris.material.crater import evaluate_hemispherical_expansion


@pytest.fixture
def coefficient_file(tmp_path, monkeypatch):
    """Create an affine coefficient grid with three analytic basis modes."""

    directory = tmp_path / 'data'
    directory.mkdir()
    filename = 'affine.h5'
    solar = np.array([0.0, 1.0])
    opening = np.array([0.0, np.pi / 2])
    spectral = np.array([-4.0, -1.0])
    s, g, z = np.meshgrid(solar, opening, spectral, indexing='ij')
    grid = np.stack(
        (
            1 + s + g + 0.05 * z,
            0.2 * s - 0.05 * g + 0.03 * z,
            0.3 * g + 0.04 * z,
        ),
        axis=-1,
    )
    with h5py.File(directory / filename, 'w') as fp:
        fp['solar_mu'] = solar
        fp['opening_angle'] = opening
        fp['log_lambda_T'] = spectral
        fp['database'] = grid
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename


@pytest.fixture
def projected_beaming(coefficient_file, tmp_path):
    """Compile the factor at a fixed angle and release the source file."""

    factor = surface._compile_projected_beaming_factor(
        0.4, coefficient_file, reference_temperature=500.0
    )
    # Evaluation must use the loaded coefficients after the file is closed.
    (tmp_path / 'data' / coefficient_file).unlink()
    return factor


@pytest.mark.parametrize(
    'direction_shape, wavelengths',
    [
        ((3,), 5), ((3,), 3), ((1,), 4), ((4,), 1),
        ((2, 3), 4), ((3, 3), 3), ((2, 1, 3), 4),
        ((2, 0), 3), ((0, 3), 2), ((2, 3), 0),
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
        solar_mu, observer_mu, azimuth, wavelength
    )

    s = solar_mu[..., np.newaxis]
    z = np.log10(wavelength * 500.0)[np.newaxis, ...]
    c0 = 1 + s + opening_angle + 0.05 * z
    c1 = 0.2 * s - 0.05 * opening_angle + 0.03 * z
    c2 = 0.3 * opening_angle + 0.04 * z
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
    actual = projected_beaming(0.4, observer_mu, 0.3, wavelength)
    expected = projected_beaming(
        np.full(3, 0.4), observer_mu, np.full(3, 0.3), wavelength
    )

    assert actual.shape == (3, 2)
    assert_allclose(actual, expected)
    assert projected_beaming(0.4, 0.5, 0.3, 5e-6).shape == (1, 1)


def test_projected_beaming_broadcasts_direction_axes(projected_beaming):
    solar_mu = np.array([[0.2], [0.8]])
    observer_mu = np.array([0.1, 0.5, 0.9])
    azimuth = 0.3
    wavelength = np.array([5e-6, 10e-6])
    actual = projected_beaming(solar_mu, observer_mu, azimuth, wavelength)
    expected = np.stack([
        projected_beaming(solar, observer_mu, azimuth, wavelength)
        for solar in solar_mu[:, 0]
    ])

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected)


def test_projected_beaming_zeroes_hidden_and_out_of_grid_values(
    projected_beaming,
):
    actual = projected_beaming(
        np.array([-0.2, 0.5, 0.8]),
        np.array([0.5, -0.3, 0.7]),
        np.zeros(3),
        np.array([1e-9, 5e-6]),
    )

    assert_array_equal(actual[:2], 0.0)
    assert_array_equal(actual[:, 0], 0.0)
    assert actual[2, 1] > 0.0


def test_projected_beaming_evaluates_only_active_directions(
    projected_beaming, monkeypatch,
):
    solar = np.array([[0.0, 0.5, 0.7], [0.2, -0.1, 0.9]])
    observer = np.array([[0.4, 0.0, -0.2], [0.5, 0.7, 0.9]])
    azimuth = np.arange(6).reshape(2, 3) / 5
    wavelength = np.array([5e-6, 10e-6])
    expected = np.zeros((2, 3, 2))
    for i, j in [(0, 1), (1, 0), (1, 2)]:
        expected[i, j] = projected_beaming(
            solar[i, j], observer[i, j], azimuth[i, j], wavelength,
        )[0]
    original_basis = surface.hemispherical_basis
    evaluated = []

    def capture_basis(n, m, mu, phi):
        evaluated.append((mu.copy(), phi.copy()))
        return original_basis(n, m, mu, phi)

    monkeypatch.setattr(surface, 'hemispherical_basis', capture_basis)
    actual = projected_beaming(solar, observer, azimuth, wavelength)

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected)
    assert len(evaluated) == 1
    assert_array_equal(evaluated[0][0], [0.0, 0.5, 0.9])
    assert_array_equal(evaluated[0][1], [0.2, 0.6, 1.0])
    assert np.any(actual[0, 1] != 0.0)


@pytest.mark.parametrize(
    ('solar', 'observer', 'wavelength'),
    [
        (0.0, 0.5, np.array([5e-6, 10e-6])),
        (-0.2, 0.5, np.array([5e-6, 10e-6])),
        (0.5, -0.1, np.array([5e-6, 10e-6])),
        (0.5, 0.5, np.array([])),
        (np.array([]), np.array([]), np.array([5e-6, 10e-6])),
        (np.array([[-0.2], [0.0]]), np.array([0.0, 0.5, -0.1]), 5e-6),
    ],
)
def test_projected_beaming_skips_empty_or_inactive_calculations(
    projected_beaming, monkeypatch, solar, observer, wavelength,
):
    def reject_calculation(*args, **kwargs):
        pytest.fail('inactive inputs must not calculate basis or interpolate')

    monkeypatch.setattr(surface, 'hemispherical_basis', reject_calculation)
    monkeypatch.setattr(surface, 'RegularGridInterpolator', reject_calculation)
    actual = projected_beaming(solar, observer, 0.3, wavelength)
    direction_shape = np.broadcast_shapes(
        np.atleast_1d(solar).shape, np.atleast_1d(observer).shape,
    )

    assert actual.shape == direction_shape + (np.size(wavelength),)
    assert_array_equal(actual, 0.0)


@pytest.mark.parametrize('opening_angle', [0.0, 0.43, np.pi / 2])
@pytest.mark.parametrize(
    'reversed_axes', [(), (0,), (1,), (2,), (0, 1, 2)],
    ids=['ascending', 'solar-descending', 'opening-descending',
         'spectral-descending', 'all-descending'],
)
def test_two_stage_interpolation_matches_original_grid(
    coefficient_file, tmp_path, opening_angle, reversed_axes,
):
    with h5py.File(tmp_path / 'data' / coefficient_file, 'r+') as fp:
        fp['solar_mu'][...] = [0.1, 0.9]
        grid = np.random.default_rng(421).uniform(
            0.1, 1.0, size=fp['database'].shape,
        )
        for axis, name in enumerate(
            ('solar_mu', 'opening_angle', 'log_lambda_T'),
        ):
            if axis in reversed_axes:
                fp[name][...] = fp[name][...][::-1]
                grid = np.flip(grid, axis=axis)
        fp['database'][...] = grid
        axes = tuple(
            fp[name][...]
            for name in ('solar_mu', 'opening_angle', 'log_lambda_T')
        )
        grid = fp['database'][...]

    factor = surface._compile_projected_beaming_factor(
        opening_angle, coefficient_file, reference_temperature=500.0
    )
    interp = RegularGridInterpolator(
        axes, grid, bounds_error=False, fill_value=0.0,
    )
    solar_mu = np.array([0.0, 0.1, 0.4, 0.9, 1.0])
    observer_mu = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    azimuth = np.linspace(-0.7, 1.2, solar_mu.size)
    wavelength = np.array([1e-9, 1e-4 / 500.0, 5e-6, 0.1 / 500.0, 1e-3])
    spectral = np.log10(wavelength * 500.0)
    expected = np.array([
        evaluate_hemispherical_expansion(
            interp((solar, opening_angle, spectral)), observer, phi,
        )[0]
        for solar, observer, phi in zip(solar_mu, observer_mu, azimuth)
    ])

    assert_allclose(
        factor(solar_mu, observer_mu, azimuth, wavelength),
        expected, atol=1e-14,
    )
