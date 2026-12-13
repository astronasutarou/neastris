"""Checks for shadowing coefficient generation and HDF5 output."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.polynomial.legendre import legval3d, legvander

from ._build_utils import run_build, run_parallel_build
from neastris.material import surface
from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    _shadowing_pattern,
    evaluate_hemispherical_expansion,
    hemispherical_basis,
)


_SCRIPT = 'build_shadowing_coefficients.py'
_AXIS_NAMES = ('opening_angle', 'emissivity', 'solar_mu')
_BUILD_OPTIONS = (
    '--num_integration_sample',
    '16',
    '--num_estimate_sample',
    '32',
    '--maximum_degree',
    '1',
    '--legendre_degree',
    '1',
    '--seed',
    '37',
    '--num_opening_angle_grid',
    '2',
    '--range_opening_angle_grid',
    '0.0',
    '0.8',
    '--num_emissivity_grid',
    '2',
    '--range_emissivity_grid',
    '0.4',
    '1.0',
    '--num_solar_mu_grid',
    '3',
    '--range_solar_mu_grid',
    '0.0',
    '0.9',
)


def test_parallel_shadowing_build_preserves_coefficients_and_grid_order(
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
        assert grid.shape == (2, 2, 2, 3)
        assert np.all(np.isfinite(grid))
        assert_array_equal(grid, second['database'][...])
        axes = tuple(first[name][...] for name in _AXIS_NAMES)
        for name in _AXIS_NAMES:
            assert_array_equal(first[name][...], second[name][...])
        assert_array_equal(axes[0], np.linspace(0.0, 0.8, 2))
        assert_array_equal(axes[1], np.linspace(0.4, 1.0, 2))
        assert_allclose(axes[2], np.linspace(0.0, 0.9, 3), atol=1e-14)
        for fp in (first, second):
            assert tuple(fp['database'].attrs['axes']) == (
                *_AXIS_NAMES,
                'coefficients',
            )
            assert fp.attrs['format_version'] == 3
            assert fp['database'].attrs['parameter_basis'] == 'legendre'
            assert fp['database'].attrs['quantity'] == (
                'patterned_direct_reflection'
            )
            assert fp.attrs['albedo_relation'] == 'albedo = 1 - emissivity'

    # Compare the saved fit to the complete, independently sampled grid.
    expected_samples = np.empty((2, 2, 3, 3))
    rng = np.random.default_rng(37)
    for index in np.ndindex(expected_samples.shape[:-1]):
        phi = np.pi * rng.uniform(-1, 1, 32)
        mu = rng.uniform(0, 1, 32)
        angle, emissivity, solar = (
            axis[i] for axis, i in zip(axes, index)
        )
        crater = SphericalCrater(
            solar_mu=solar,
            opening_angle=angle,
            albedo=0.0,
            emissivity=emissivity,
            coupling_coefficient=0.5,
            subsurface_temperature_ratio=0.8,
        )
        shadowing = crater.shadowing(mu, phi, n_sample=16, seed=37)
        n, m = _hemispherical_indices(1)
        pattern = _shadowing_pattern(angle, solar, mu, phi)
        expected_samples[index] = np.linalg.lstsq(
            pattern[..., np.newaxis] * hemispherical_basis(n, m, mu, phi),
            mu * shadowing,
            rcond=None,
        )[0]

    coordinates = [
        2 * (axis - axis[0]) / (axis[-1] - axis[0]) - 1
        for axis in axes
    ]
    x, y, z = np.meshgrid(*coordinates, indexing='ij')
    design = np.einsum(
        '...i,...j,...k->...ijk',
        legvander(x, 1), legvander(y, 1), legvander(z, 1),
    ).reshape(-1, 8)
    expected_coefficients = np.linalg.lstsq(
        design, expected_samples.reshape(-1, 3), rcond=None,
    )[0].reshape(2, 2, 2, 3)
    assert_allclose(grid, expected_coefficients, atol=1e-14)

    # Generated files must restore the full crater-to-flat intensity ratio.
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    angle, emissivity, solar = 0.6, 0.7, 0.55
    factor = surface._compile_shadowing_factor(
        angle,
        emissivity,
        sequential.name,
    )
    s = np.sin(angle / 2.0) ** 2
    albedo = 1.0 - emissivity
    baseline = albedo * s * (1.0 - s) / (1.0 - albedo * s)
    x, y, z = (
        2 * (value - axis[0]) / (axis[-1] - axis[0]) - 1
        for value, axis in zip((angle, emissivity, solar), axes)
    )
    coefficients = legval3d(x, y, z, grid)
    amplitude = evaluate_hemispherical_expansion(coefficients, mu, phi)
    pattern = _shadowing_pattern(angle, solar, mu, phi)
    assert_allclose(
        factor(solar, mu, phi),
        baseline + pattern * np.maximum(amplitude, 0.0) / mu,
        atol=1e-14,
    )


def test_shadowing_build_preserves_existing_file_until_overwrite(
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
        assert fp['database'].shape == (2, 2, 2, 3)


@pytest.mark.parametrize(
    ('options', 'workers'),
    [
        pytest.param(
            ('--range_emissivity_grid', '0.0', '0.9'),
            2,
            id='worker_invalid_emissivity',
        ),
        pytest.param(
            ('--range_opening_angle_grid', '-0.1', '0.8'),
            1,
            id='invalid_opening_angle',
        ),
    ],
)
def test_shadowing_build_propagates_model_errors_without_partial_file(
    tmp_path,
    monkeypatch,
    options,
    workers,
):
    output = tmp_path / 'failed.h5'

    with pytest.raises(ValueError, match='must be finite and in'):
        run_build(
            _SCRIPT,
            output,
            _BUILD_OPTIONS,
            monkeypatch,
            *options,
            '--workers',
            str(workers),
        )

    assert not output.exists()
