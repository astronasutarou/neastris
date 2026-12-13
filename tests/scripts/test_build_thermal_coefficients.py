"""Checks for thermal Legendre fitting, process spawning, and HDF5 output."""

import h5py
import numpy as np
import pytest
from numpy.polynomial.legendre import legval
from numpy.testing import assert_allclose, assert_array_equal

from ._build_utils import run_build, run_parallel_build
from neastris.material import surface
from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    estimate_hemispherical_coefficients,
    hemispherical_basis,
)


_SCRIPT = 'build_thermal_coefficients.py'
_AXIS_NAMES = (
    'opening_angle',
    'solar_mu',
    'log_coupling_coefficient',
    'subsurface_temperature_ratio',
    'log_lambda_T',
)
_BUILD_OPTIONS = (
    '--num_integration_sample',
    '16',
    '--num_estimate_sample',
    '24',
    '--maximum_degree',
    '1',
    '--legendre_degree',
    '1',
    '--seed',
    '37',
    '--num_subsurface_temperature_ratio_grid',
    '2',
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
    '--num_log_coupling_coefficient_grid',
    '2',
    '--range_log_coupling_coefficient_grid',
    '-0.4',
    '0.8',
    '--num_wavelength_grid',
    '2',
    '--range_wavelength_grid',
    '-2.8',
    '-2.2',
)


def _evaluate_coefficients(coefficients, axes, coordinates):
    """Evaluate the tensor series at one physical parameter point."""

    for grid, value in zip(axes, coordinates):
        coordinate = 2 * (value - grid[0]) / (grid[-1] - grid[0]) - 1
        coefficients = legval(coordinate, coefficients)
    return coefficients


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
        coefficients = first['database'][...]
        assert coefficients.shape == (2, 2, 2, 2, 2, 3)
        assert np.all(np.isfinite(coefficients))
        assert_array_equal(coefficients, second['database'][...])
        axes = tuple(first[name][...] for name in _AXIS_NAMES)
        for name in _AXIS_NAMES:
            assert_array_equal(first[name][...], second[name][...])
        assert_array_equal(axes[0], np.linspace(0.2, 0.8, 2))
        assert_array_equal(axes[1], np.linspace(0.1, 0.9, 2))
        assert_allclose(axes[2], np.linspace(-0.4, 0.8, 2), atol=1e-14)
        assert_array_equal(axes[3], [0.0, 1.0])
        assert_allclose(axes[4], np.linspace(-2.8, -2.2, 2), atol=1e-14)
        for fp in (first, second):
            assert tuple(fp['database'].attrs['axes']) == (
                *_AXIS_NAMES,
                'coefficients',
            )
            assert fp.attrs['format_version'] == 3
            assert fp['database'].attrs['parameter_basis'] == 'legendre'
            assert fp['database'].attrs['quantity'] == (
                'projected_beaming_factor'
            )
        albedo, emissivity = first.attrs['albedo'], first.attrs['emissivity']

    # The hemisphere integral must remain pi throughout the parameter domain.
    constant = np.zeros(coefficients.shape[:-1])
    constant[(0,) * 5] = np.sqrt(np.pi / 2)
    assert_array_equal(coefficients[..., 0], constant)

    # Independent model values at both bath endpoints detect switched axes
    # and changes in the parent-process random draw order.
    for index in ((1, 0, 1, 0), (1, 0, 1, 1)):
        rng = np.random.default_rng(37)
        for _ in range(np.ravel_multi_index(index, (2, 2, 2, 2)) + 1):
            phi = np.pi * rng.uniform(-1, 1, 24)
            mu = rng.uniform(0, 1, 24)
        crater = SphericalCrater(
            solar_mu=axes[1][index[1]],
            opening_angle=axes[0][index[0]],
            albedo=albedo,
            emissivity=emissivity,
            coupling_coefficient=10 ** axes[2][index[2]],
            subsurface_temperature_ratio=axes[3][index[3]],
        )
        intensity = crater.intensity(
            mu, phi, 10 ** axes[4], n_sample=16, seed=37,
        )
        norm = 2 * intensity.mean(axis=0, keepdims=True)
        normalized = np.divide(
            intensity,
            norm,
            out=np.full_like(intensity, 0.5),
            where=norm > 0,
        )
        expected = estimate_hemispherical_coefficients(
            1, normalized, mu, phi,
        )
        coordinates = [axis[i] for axis, i in zip(axes, index)]
        for w, wavelength in enumerate(axes[4]):
            actual = _evaluate_coefficients(
                coefficients, axes, (*coordinates, wavelength),
            )
            assert_allclose(actual, expected[w], atol=1e-12)

    # The generated file restores off-grid, per-facet-and-time bath ratios.
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    factor = surface._compile_projected_beaming_factor(0.5, parallel.name)
    solar = np.array([[0.2, 0.4, 0.8], [0.25, 0.6, 0.8]])
    observer = np.array([[0.3, 0.6, 0.9], [0.4, 0.7, 0.8]])
    azimuth = np.array([[0.2, 0.4, 0.6], [-0.3, 0.1, 0.5]])
    thermal = np.array([0.9, 2.3])
    ratio = np.array([[0.2, 0.4, 0.8], [0.9, 0.7, 0.3]])
    wavelength = np.power(10.0, [-2.65, -2.35]) / 300.0
    n, m = _hemispherical_indices(1)
    basis = hemispherical_basis(n, m, observer.ravel(), azimuth.ravel())
    basis = basis.reshape(*observer.shape, 3)
    expected = np.empty(observer.shape + wavelength.shape)
    for i, j, w in np.ndindex(expected.shape):
        value = _evaluate_coefficients(
            coefficients,
            axes,
            (
                0.5,
                solar[i, j],
                np.log10(thermal[i]),
                ratio[i, j],
                np.log10(wavelength[w] * 300.0),
            ),
        )
        expected[i, j, w] = value @ basis[i, j]
    actual = factor(
        solar, observer, azimuth, thermal, ratio, wavelength, 300.0,
    )
    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-12)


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
        assert fp['database'].shape == (2, 2, 2, 2, 2, 3)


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


def test_builder_rejects_underdetermined_fit_before_model_sampling(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / 'underdetermined.h5'
    with pytest.raises(SystemExit):
        run_build(
            _SCRIPT,
            output,
            _BUILD_OPTIONS,
            monkeypatch,
            '--legendre_degree',
            '2',
        )
    assert not output.exists()
