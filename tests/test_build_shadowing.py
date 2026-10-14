"""Checks for shadowing coefficient generation and HDF5 output."""

import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material import surface
from neastris.material.crater import (
    SphericalCrater,
    _hemispherical_indices,
    _shadowing_pattern,
    evaluate_hemispherical_expansion,
    hemispherical_basis,
)


_ROOT = Path(__file__).resolve().parents[1]
_AXIS_NAMES = ('opening_angle', 'emissivity', 'solar_mu')
_BUILD_OPTIONS = (
    '--num_integration_sample', '16',
    '--num_estimate_sample', '32',
    '--maximum_degree', '1',
    '--seed', '37',
    '--num_opening_angle_grid', '2',
    '--range_opening_angle_grid', '0.0', '0.8',
    '--num_emissivity_grid', '3',
    '--range_emissivity_grid', '0.4', '1.0',
    '--num_solar_mu_grid', '4',
    '--range_solar_mu_grid', '0.0', '0.9',
)


def _run_build(output, workers, *extra_options):
    """Run the shadowing CLI with explicit numerical settings."""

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
            str(_ROOT / 'script' / 'build_shadowing_coefficients.py'),
            str(output), '--workers', str(workers),
            *_BUILD_OPTIONS, *extra_options,
        ],
        cwd=_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


def test_parallel_shadowing_build_preserves_coefficients_and_grid_order(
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
        assert grid.shape == (2, 3, 4, 3)
        assert np.all(np.isfinite(grid))
        assert_array_equal(grid, second['database'][...])
        axes = tuple(first[name][...] for name in _AXIS_NAMES)
        for name in _AXIS_NAMES:
            assert_array_equal(first[name][...], second[name][...])
        assert_array_equal(axes[0], np.linspace(0.0, 0.8, 2))
        assert_array_equal(axes[1], np.linspace(0.4, 1.0, 3))
        assert_allclose(axes[2], np.linspace(0.0, 0.9, 4), atol=1e-14)
        for fp in (first, second):
            assert tuple(fp['database'].attrs['axes']) == (
                *_AXIS_NAMES, 'coefficients',
            )
            assert fp.attrs['format_version'] == 2
            assert fp['database'].attrs['quantity'] == (
                'patterned_direct_reflection'
            )
            assert fp.attrs['albedo_relation'] == 'albedo = 1 - emissivity'

    # No sunlight gives zero; flat projected reflection equals observer_mu.
    assert_array_equal(grid[:, :, 0], 0.0)
    flat = grid[0, :, 1:]
    assert_allclose(flat[..., 0], np.sqrt(np.pi / 2.0), atol=1e-14)
    assert_allclose(flat[..., 1], np.sqrt(np.pi / 6.0), atol=1e-14)
    assert_allclose(flat[..., 2], 0.0, atol=1e-14)
    observer = np.array([0.2, 0.7])
    reconstructed = evaluate_hemispherical_expansion(
        flat, observer, np.array([-0.3, 0.8]),
    )
    assert_allclose(
        reconstructed,
        np.broadcast_to(observer[..., np.newaxis, np.newaxis],
                        reconstructed.shape),
        atol=1e-14,
    )

    # Check a nonflat node against the independent model evaluation.
    index = (1, 0, 1)
    rng = np.random.default_rng(37)
    for _ in range(np.ravel_multi_index(index, grid.shape[:-1]) + 1):
        phi = np.pi * rng.uniform(-1, 1, 32)
        mu = rng.uniform(0, 1, 32)
    crater = SphericalCrater(
        solar_mu=axes[2][index[2]], opening_angle=axes[0][index[0]],
        albedo=0.0, emissivity=axes[1][index[1]],
        normalized_thermal_parameter=0.5, subsurface_temperature_ratio=0.8,
    )
    shadowing = crater.shadowing(mu, phi, n_sample=16, seed=37)
    n, m = _hemispherical_indices(1)
    pattern = _shadowing_pattern(axes[0][index[0]], axes[2][index[2]], mu, phi)
    expected = np.linalg.lstsq(
        pattern[..., np.newaxis] * hemispherical_basis(n, m, mu, phi),
        mu * shadowing, rcond=None,
    )[0]
    assert_allclose(grid[index], expected, atol=1e-14)

    # Generated files must restore the full crater-to-flat intensity ratio.
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    angle, emissivity, solar = (axis[i] for axis, i in zip(axes, index))
    factor = surface._compile_shadowing_factor(
        angle, emissivity, sequential.name,
    )
    s = np.sin(angle / 2.0)**2
    albedo = 1.0 - emissivity
    baseline = albedo * s * (1.0 - s) / (1.0 - albedo * s)
    amplitude = evaluate_hemispherical_expansion(grid[index], mu, phi)
    assert_allclose(
        factor(solar, mu, phi),
        baseline + pattern * np.maximum(amplitude, 0.0) / mu,
        atol=1e-14,
    )


def test_shadowing_build_preserves_existing_file_until_overwrite(tmp_path):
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
        assert fp['database'].shape == (2, 3, 4, 3)


@pytest.mark.parametrize(
    'options',
    [
        ('--range_emissivity_grid', '0.0', '0.9'),
        ('--range_opening_angle_grid', '-0.1', '0.8'),
    ],
)
def test_shadowing_build_propagates_model_errors_without_partial_file(
    tmp_path, options,
):
    output = tmp_path / 'failed.h5'

    result = _run_build(output, 2, *options)

    assert result.returncode != 0
    assert 'ValueError' in result.stderr
    assert not output.exists()
