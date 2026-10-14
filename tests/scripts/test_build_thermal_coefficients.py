"""Checks for parallel crater coefficient generation and HDF5 output."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import RegularGridInterpolator

from ._build_utils import run_build, run_parallel_build
from neastris.material import surface
from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    estimate_hemispherical_coefficients,
    hemispherical_basis,
)


_SCRIPT = 'build_thermal_coeffieicnets.py'
_AXIS_NAMES = (
    'opening_angle',
    'solar_mu',
    'log_thermal_parameter',
    'log_lambda_T',
)
_BUILD_OPTIONS = (
    '--num_integration_sample',
    '16',
    '--num_estimate_sample',
    '24',
    '--maximum_degree',
    '1',
    '--seed',
    '37',
    '--subsurface_temperature_ratio',
    '0.8',
    '--num_opening_angle_grid',
    '2',
    '--range_opening_angle_grid',
    '0.2',
    '0.8',
    '--num_solar_mu_grid',
    '2',
    '--range_solar_mu_grid',
    '0.1',
    '0.9',
    '--num_log_thermal_parameter_grid',
    '3',
    '--range_log_thermal_parameter_grid',
    '-0.4',
    '0.8',
    '--num_wavelength_grid',
    '2',
    '--range_wavelength_grid',
    '-2.8',
    '-2.2',
)


def test_parallel_builder_preserves_coefficients_and_axis_order(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / 'data'
    directory.mkdir()
    sequential = directory / 'sequential.h5'
    parallel = directory / 'parallel.h5'
    run_build(_SCRIPT, sequential, _BUILD_OPTIONS, monkeypatch)
    run_parallel_build(_SCRIPT, parallel, _BUILD_OPTIONS)
    with (
        h5py.File(sequential, 'r') as first,
        h5py.File(parallel, 'r') as second,
    ):
        grid = first['database'][...]
        assert grid.shape == (2, 2, 3, 2, 3)
        assert np.all(np.isfinite(grid))
        assert_array_equal(grid, second['database'][...])
        axes = tuple(first[name][...] for name in _AXIS_NAMES)
        for name in _AXIS_NAMES:
            assert_array_equal(first[name][...], second[name][...])
        assert tuple(first['database'].attrs['axes']) == (
            *_AXIS_NAMES,
            'coefficients',
        )
        assert tuple(second['database'].attrs['axes']) == (
            *_AXIS_NAMES,
            'coefficients',
        )
        assert_array_equal(axes[0], np.linspace(0.2, 0.8, 2))
        assert_array_equal(axes[1], np.linspace(0.1, 0.9, 2))
        assert_allclose(axes[2], np.linspace(-0.4, 0.8, 3), atol=1e-14)
        assert_allclose(axes[3], np.linspace(-2.8, -2.2, 2), atol=1e-14)
        assert first.attrs['subsurface_temperature_ratio'] == 0.8
        albedo, emissivity = first.attrs['albedo'], first.attrs['emissivity']

    # An off-diagonal node detects switched axes and reordered random draws.
    index = (1, 0, 1)
    rng = np.random.default_rng(37)
    for _ in range(np.ravel_multi_index(index, grid.shape[:-2]) + 1):
        phi = np.pi * rng.uniform(-1, 1, 24)
        mu = rng.uniform(0, 1, 24)
    crater = SphericalCrater(
        solar_mu=axes[1][index[1]],
        opening_angle=axes[0][index[0]],
        albedo=albedo,
        emissivity=emissivity,
        normalized_thermal_parameter=10 ** axes[2][index[2]],
        subsurface_temperature_ratio=0.8,
    )
    intensity = crater.intensity(mu, phi, 10 ** axes[3], n_sample=16, seed=37)
    norm = 2 * intensity.mean(axis=0, keepdims=True)
    normalized = np.divide(
        intensity,
        norm,
        out=np.full_like(intensity, 0.5),
        where=norm > 0,
    )
    expected_node = estimate_hemispherical_coefficients(1, normalized, mu, phi)
    assert_allclose(grid[index], expected_node, atol=1e-14)

    # The generated file must also work with the projected-beaming compiler.
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    factor = surface._compile_projected_beaming_factor(0.5, parallel.name)
    solar = np.array([[0.2, 0.4, 0.8], [0.25, 0.6, 0.8]])
    observer = np.array([[0.3, 0.6, 0.9], [0.4, 0.7, 0.8]])
    azimuth = np.array([[0.2, 0.4, 0.6], [-0.3, 0.1, 0.5]])
    thermal = np.array([0.9, 2.3])
    wavelength = np.power(10.0, [-2.65, -2.35]) / 300.0
    coordinates = np.broadcast_arrays(
        0.5,
        solar[..., np.newaxis],
        np.log10(thermal)[:, np.newaxis, np.newaxis],
        np.log10(wavelength * 300.0),
    )
    coefficients = RegularGridInterpolator(axes, grid)(
        np.stack(coordinates, axis=-1),
    )
    n, m = _hemispherical_indices(1)
    basis = hemispherical_basis(n, m, observer.ravel(), azimuth.ravel())
    basis = basis.reshape(*observer.shape, 3)
    expected = np.sum(coefficients * basis[..., np.newaxis, :], axis=-1)
    actual = factor(solar, observer, azimuth, thermal, wavelength, 300.0)
    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-14)


def test_builder_preserves_existing_file_until_overwrite_is_requested(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / 'coefficients.h5'
    original = b'existing coefficient data'
    output.write_bytes(original)

    with pytest.raises(FileExistsError, match='Output file already exists'):
        run_build(_SCRIPT, output, _BUILD_OPTIONS, monkeypatch)

    assert output.read_bytes() == original

    run_build(_SCRIPT, output, _BUILD_OPTIONS, monkeypatch, '--overwrite')

    with h5py.File(output, 'r') as fp:
        assert fp['database'].shape == (2, 2, 3, 2, 3)


def test_builder_propagates_model_errors_without_partial_file(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / 'failed.h5'

    with pytest.raises(ValueError, match='must be finite and in'):
        run_build(
            _SCRIPT,
            output,
            _BUILD_OPTIONS,
            monkeypatch,
            '--range_opening_angle_grid',
            '-0.1',
            '0.8',
        )

    assert not output.exists()
