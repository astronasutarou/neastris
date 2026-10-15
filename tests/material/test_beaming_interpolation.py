"""Checks for facet-wise thermal coordinates in crater coefficient grids."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import RegularGridInterpolator

from neastris.material import surface
from neastris.material.crater import (
    _hemispherical_indices,
    hemispherical_basis,
)


_AXIS_NAMES = (
    'opening_angle',
    'solar_mu',
    'log_thermal_parameter',
    'log_lambda_T',
)


@pytest.fixture
def thermal_coefficient_file(tmp_path, monkeypatch):
    """Write a nonaffine coefficient grid with degree-two basis modes."""

    directory = tmp_path / 'data'
    directory.mkdir()
    filename = 'thermal.h5'
    axes = (
        np.array([0.0, 0.8, np.pi / 2.0]),
        np.array([0.1, 0.6, 0.9]),
        np.array([-1.0, 0.0, 1.0]),
        np.array([-4.0, -2.5, -1.0]),
    )
    grid = np.random.default_rng(241).uniform(
        0.1,
        1.0,
        size=tuple(axis.size for axis in axes) + (6,),
    )
    with h5py.File(directory / filename, 'w') as fp:
        for name, axis in zip(_AXIS_NAMES, axes):
            fp[name] = axis
        dataset = fp.create_dataset('database', data=grid)
        dataset.attrs['axes'] = _AXIS_NAMES + ('coefficients',)
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename, directory / filename, axes, grid


@pytest.mark.parametrize(
    ('opening_angle', 'reversed_axes'),
    [
        (0.43, ()),
        (0.43, (0,)),
        (0.43, (2,)),
        (0.43, (1,)),
        (0.43, (3,)),
        (0.43, (0, 1, 2, 3)),
        (0.0, ()),
        (np.pi / 2, ()),
    ],
    ids=[
        'ascending',
        'opening-descending',
        'thermal-descending',
        'solar-descending',
        'spectral-descending',
        'all-descending',
        'opening-minimum',
        'opening-maximum',
    ],
)
def test_facet_thermal_interpolation_matches_full_grid(
    thermal_coefficient_file,
    opening_angle,
    reversed_axes,
):
    filename, path, axes, grid = thermal_coefficient_file
    axes = list(axes)
    for axis in reversed_axes:
        axes[axis] = axes[axis][::-1]
        grid = np.flip(grid, axis=axis)
    with h5py.File(path, 'r+') as fp:
        for name, axis in zip(_AXIS_NAMES, axes):
            fp[name][...] = axis
        fp['database'][...] = grid
    thermal_parameter = np.array([0.1, 0.7, 10.0])
    factor = surface._compile_projected_beaming_factor(
        opening_angle,
        filename,
    )
    path.unlink()
    solar = np.broadcast_to(np.array([0.1, 0.4, 0.9, 1.0]), (3, 4))
    observer = np.linspace(0.1, 0.9, 12).reshape(3, 4)
    azimuth = np.linspace(-0.8, 1.3, 12).reshape(3, 4)
    wavelength = np.array([1e-9, 1e-4 / 500.0, 5e-6, 0.1 / 500.0, 1e-3])
    coordinates = np.broadcast_arrays(
        opening_angle,
        solar[..., np.newaxis],
        np.log10(thermal_parameter)[:, np.newaxis, np.newaxis],
        np.log10(wavelength * 500.0),
    )
    query = np.stack(coordinates, axis=-1)
    coefficients = RegularGridInterpolator(
        axes,
        grid,
        bounds_error=False,
        fill_value=0.0,
    )(query)
    n, m = _hemispherical_indices(2)
    basis = hemispherical_basis(
        n,
        m,
        observer.ravel(),
        azimuth.ravel(),
    ).reshape(*observer.shape, grid.shape[-1])
    expected = np.sum(coefficients * basis[..., np.newaxis, :], axis=-1)

    actual = factor(
        solar,
        observer,
        azimuth,
        thermal_parameter,
        wavelength,
        500.0,
    )

    assert actual.shape == (3, 4, 5)
    assert_allclose(actual, expected, atol=1e-14)


def test_facet_thermal_coordinates_pair_with_scalar_directions(
    thermal_coefficient_file,
):
    filename, _, axes, grid = thermal_coefficient_file
    thermal_parameter = np.array([0.1, 0.7, 10.0])
    factor = surface._compile_projected_beaming_factor(
        0.43,
        filename,
    )
    wavelength = np.array([2e-6, 1e-5])
    coordinates = np.broadcast_arrays(
        0.43,
        0.4,
        np.log10(thermal_parameter)[..., np.newaxis],
        np.log10(wavelength * 500.0),
    )
    coefficients = RegularGridInterpolator(axes, grid)(
        np.stack(coordinates, axis=-1),
    )
    n, m = _hemispherical_indices(2)
    basis = hemispherical_basis(n, m, 0.6, 0.3)
    expected = np.sum(coefficients * basis, axis=-1)

    actual = factor(
        0.4,
        0.6,
        0.3,
        thermal_parameter,
        wavelength,
        500.0,
    )

    assert actual.shape == (3, 2)
    assert_allclose(actual, expected, atol=1e-14)


def test_thermal_grid_bounds_do_not_affect_nighttime_smooth_pattern(
    thermal_coefficient_file,
):
    filename, _, _, _ = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(
        0.43,
        filename,
    )
    solar = np.array([[0.4, -0.2], [0.6, -0.5]])
    observer = np.array([[0.3, 0.7], [0.5, 0.8]])
    wavelength = np.array([1e-9, 5e-6, 0.0])
    expected = np.zeros((2, 2, 3))
    expected[:, 1, :2] = observer[:, 1, np.newaxis]

    actual = factor(
        solar,
        observer,
        0.2,
        np.array([0.01, 100.0]),
        wavelength,
        500.0,
    )

    assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ('opening_angle', 'descending_solar'),
    [(0.0, False), (0.43, False), (0.43, True), (np.pi / 2, False)],
    ids=['opening-minimum', 'interior', 'solar-descending', 'opening-maximum'],
)
def test_zero_solar_normalization_repairs_all_thermal_grid_slices(
    thermal_coefficient_file,
    opening_angle,
    descending_solar,
):
    filename, path, _, _ = thermal_coefficient_file
    solar = np.array([0.0, 0.05, 1.0])
    grid = np.zeros((3, 3, 3, 3, 3))
    grid[:, 1:, :, :, 0] = np.sqrt(np.pi / 2.0)
    grid[:, 1:, :, :, 1] = 0.1
    if descending_solar:
        solar = solar[::-1]
        grid = np.flip(grid, axis=1)
    with h5py.File(path, 'r+') as fp:
        del fp['solar_mu'], fp['database']
        fp['solar_mu'] = solar
        fp['database'] = grid
    factor = surface._compile_projected_beaming_factor(
        opening_angle,
        filename,
    )
    solar_mu = np.array([0.0, 0.025, 0.05])[np.newaxis, :, np.newaxis]
    observer_mu = (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3.0)) / 2.0
    wavelength = np.array([2e-6, 1e-5])
    expected = 0.5 + 0.1 * solar_mu / 0.05 * np.sqrt(3.0 / (2.0 * np.pi)) * (
        2.0 * observer_mu - 1.0
    )
    expected = np.broadcast_to(expected[..., np.newaxis], (2, 3, 2, 2))

    actual = factor(
        solar_mu,
        observer_mu,
        0.3,
        np.array([0.1, 10.0]),
        wavelength,
        500.0,
    )

    assert actual.shape == (2, 3, 2, 2)
    assert_allclose(actual, expected)
    # Degree-one patterns have exact two-point hemisphere quadrature.
    assert_allclose(np.pi * actual.sum(axis=2), np.pi)
    with h5py.File(path, 'r') as fp:
        assert_array_equal(fp['database'][...][:, solar == 0.0], 0.0)


def test_nonpositive_thermal_parameters_only_zero_daytime_pattern(
    thermal_coefficient_file,
):
    filename, _, _, _ = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    solar = np.array([[0.4, -0.2], [0.6, -0.5]])
    observer = np.array([[0.3, 0.7], [0.5, 0.8]])
    wavelength = np.array([1e-9, 5e-6, 0.0])
    expected = np.zeros((2, 2, 3))
    expected[:, 1, :2] = observer[:, 1, np.newaxis]

    with np.errstate(all='raise'):
        actual = factor(
            solar,
            observer,
            0.2,
            np.array([0.0, -0.1]),
            wavelength,
            500.0,
        )

    assert_allclose(actual, expected)


def test_thermal_coordinates_can_change_between_calls(
    thermal_coefficient_file,
):
    filename, _, _, _ = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    thermal_parameter = np.array([0.1, 0.7, 10.0])
    wavelength = np.array([2e-6, 1e-5])
    original = factor(
        0.4,
        0.6,
        0.3,
        thermal_parameter,
        wavelength,
        500.0,
    )

    actual = factor(
        0.4,
        0.6,
        0.3,
        thermal_parameter[::-1],
        wavelength,
        500.0,
    )

    assert_allclose(actual, original[::-1])
    assert not np.allclose(actual, original)


def test_compiler_rejects_mismatched_database_axis_metadata(
    thermal_coefficient_file,
):
    filename, path, _, _ = thermal_coefficient_file
    with h5py.File(path, 'r+') as fp:
        fp['database'].attrs['axes'] = (
            'opening_angle',
            'log_thermal_parameter',
            'solar_mu',
            'log_lambda_T',
            'coefficients',
        )

    with pytest.raises(ValueError, match='database axes'):
        surface._compile_projected_beaming_factor(0.43, filename)


def test_compiler_interpolates_thermal_parameters_for_each_facet_and_time(
    thermal_coefficient_file,
):
    filename, _, axes, grid = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    thermal = np.array([[0.1, 0.7, 1.0], [3.0, 8.0, 10.0]])
    solar = np.array([[0.1, 0.4, 0.9], [0.2, 0.7, 0.5]])
    wavelength = np.array([2e-6, 1e-5])
    coordinates = np.broadcast_arrays(
        0.43,
        solar[..., np.newaxis],
        np.log10(thermal)[..., np.newaxis],
        np.log10(wavelength * 500.0),
    )
    coefficients = RegularGridInterpolator(axes, grid)(
        np.stack(coordinates, axis=-1),
    )
    n, m = _hemispherical_indices(2)
    expected = np.sum(
        coefficients * hemispherical_basis(n, m, 0.7, 0.3),
        axis=-1,
    )

    actual = factor(solar, 0.7, 0.3, thermal, wavelength, 500.0)

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-14)
