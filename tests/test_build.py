"""Checks for parallel crater coefficient generation and HDF5 output."""

import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import RegularGridInterpolator

from neastris.material import surface
from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    estimate_hemispherical_coefficients,
    hemispherical_basis,
)


_ROOT = Path(__file__).resolve().parents[1]
_AXIS_NAMES = (
    'opening_angle', 'solar_mu', 'log_thermal_parameter', 'log_lambda_T',
)
_BUILD_OPTIONS = (
    '--num_integration_sample', '16',
    '--num_estimate_sample', '24',
    '--maximum_degree', '1',
    '--seed', '37',
    '--subsurface_temperature_ratio', '0.8',
    '--num_opening_angle_grid', '2',
    '--range_opening_angle_grid', '0.2', '0.8',
    '--num_solar_mu_grid', '3',
    '--range_solar_mu_grid', '0.2', '0.8',
    '--num_log_thermal_parameter_grid', '4',
    '--range_log_thermal_parameter_grid', '-0.4', '0.8',
    '--num_wavelength_grid', '2',
    '--range_wavelength_grid', '-2.8', '-2.2',
)


def _run_build(output, workers, *extra_options):
    """Run the CLI with small, explicit numerical settings."""

    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=os.pathsep.join(filter(None, (
            str(_ROOT), environment.get('PYTHONPATH'),
        ))),
        PYTHONDONTWRITEBYTECODE='1',
        OPEN3D_DISABLE_WEB_VISUALIZER='true',
        MPLBACKEND='Agg',
        MPLCONFIGDIR=str(output.parent / 'matplotlib'),
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
    )
    return subprocess.run(
        [
            sys.executable,
            str(_ROOT / 'script' / 'build_thermal_coeffieicnets.py'),
            str(output),
            '--workers', str(workers), *_BUILD_OPTIONS, *extra_options,
        ],
        cwd=_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


def test_parallel_builder_preserves_coefficients_and_axis_order(
    tmp_path, monkeypatch,
):
    directory = tmp_path / 'data'
    directory.mkdir()
    sequential = directory / 'sequential.h5'
    parallel = directory / 'parallel.h5'
    for workers, output in ((1, sequential), (2, parallel)):
        result = _run_build(output, workers)
        assert result.returncode == 0, result.stderr
    with (
        h5py.File(sequential, 'r') as first,
        h5py.File(parallel, 'r') as second,
    ):
        grid = first['database'][...]
        assert grid.shape == (2, 3, 4, 2, 3)
        assert np.all(np.isfinite(grid))
        assert_array_equal(grid, second['database'][...])
        axes = tuple(first[name][...] for name in _AXIS_NAMES)
        for name in _AXIS_NAMES:
            assert_array_equal(first[name][...], second[name][...])
        assert tuple(first['database'].attrs['axes']) == (
            *_AXIS_NAMES, 'coefficients',
        )
        assert tuple(second['database'].attrs['axes']) == (
            *_AXIS_NAMES, 'coefficients',
        )
        assert_array_equal(axes[0], np.linspace(0.2, 0.8, 2))
        assert_array_equal(axes[1], np.linspace(0.2, 0.8, 3))
        assert_allclose(axes[2], np.linspace(-0.4, 0.8, 4), atol=1e-14)
        assert_allclose(axes[3], np.linspace(-2.8, -2.2, 2), atol=1e-14)
        assert first.attrs['subsurface_temperature_ratio'] == 0.8
        albedo, emissivity = first.attrs['albedo'], first.attrs['emissivity']

    # Check one node against the model, independently of output assembly.
    rng = np.random.default_rng(37)
    phi = np.pi * rng.uniform(-1, 1, 24)
    mu = rng.uniform(0, 1, 24)
    crater = SphericalCrater(
        solar_mu=axes[1][0], opening_angle=axes[0][0],
        albedo=albedo, emissivity=emissivity,
        normalized_thermal_parameter=10**axes[2][0],
        subsurface_temperature_ratio=0.8,
    )
    intensity = crater.intensity(mu, phi, 10**axes[3], n_sample=16, seed=37)
    norm = 2 * intensity.mean(axis=0, keepdims=True)
    normalized = np.divide(
        intensity, norm, out=np.full_like(intensity, 0.5), where=norm > 0,
    )
    expected_node = estimate_hemispherical_coefficients(1, normalized, mu, phi)
    assert_allclose(grid[0, 0, 0], expected_node, atol=1e-14)

    # The generated file must also work with the projected-beaming compiler.
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    factor = surface._compile_projected_beaming_factor(0.5, parallel.name)
    solar = np.array([[0.2, 0.4, 0.8], [0.25, 0.6, 0.8]])
    observer = np.array([[0.3, 0.6, 0.9], [0.4, 0.7, 0.8]])
    azimuth = np.array([[0.2, 0.4, 0.6], [-0.3, 0.1, 0.5]])
    thermal = np.array([0.9, 2.3])
    wavelength = np.power(10.0, [-2.65, -2.35]) / 300.0
    coordinates = np.broadcast_arrays(
        0.5, solar[..., np.newaxis],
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
):
    output = tmp_path / 'coefficients.h5'
    original = b'existing coefficient data'
    output.write_bytes(original)

    refused = _run_build(output, 1)

    assert refused.returncode != 0
    assert 'FileExistsError' in refused.stderr
    assert output.read_bytes() == original

    overwritten = _run_build(output, 1, '--overwrite')

    assert overwritten.returncode == 0, overwritten.stderr
    with h5py.File(output, 'r') as fp:
        assert fp['database'].shape == (2, 3, 4, 2, 3)


def test_parallel_builder_propagates_model_errors_without_partial_file(
    tmp_path,
):
    output = tmp_path / 'failed.h5'

    result = _run_build(output, 2, '--range_opening_angle_grid', '-0.1', '0.8')

    assert result.returncode != 0
    assert 'ValueError' in result.stderr
    assert not output.exists()
