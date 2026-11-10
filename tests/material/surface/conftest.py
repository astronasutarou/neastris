"""Synthetic coefficient files shared by surface compilation tests."""

import h5py
import numpy as np
import pytest

from neastris.material import surface
from neastris.material.legendre import _fit_legendre_grid


@pytest.fixture
def coefficient_file(tmp_path, monkeypatch):
    """Create affine Legendre coefficients with three analytic basis modes."""

    directory = tmp_path / 'data'
    directory.mkdir()
    filename = 'affine.h5'
    names = (
        'opening_angle', 'solar_mu', 'log_coupling_coefficient',
        'subsurface_temperature_ratio', 'log_lambda_T',
    )
    axes = (
        np.array([0.0, np.pi / 2]), np.array([0.1, 1.0]),
        np.array([-1.0, 1.0]), np.array([0.0, 1.0]),
        np.array([-4.0, -1.0]),
    )
    g, s, _, u, z = np.meshgrid(*axes, indexing='ij')
    grid = np.stack(
        (
            1 + s + g + 0.05 * z,
            0.2 * s - 0.05 * g + 0.03 * z,
            0.3 * g + 0.04 * z + 0.1 * u,
        ),
        axis=-1,
    )
    with h5py.File(directory / filename, 'w') as fp:
        for name, axis in zip(names, axes):
            fp[name] = axis
        data = fp.create_dataset(
            'database', data=_fit_legendre_grid(grid, axes, 1),
        )
        data.attrs['axes'] = names + ('coefficients',)
        data.attrs['parameter_basis'] = 'legendre'
        data.attrs['quantity'] = 'projected_beaming_factor'
        fp.attrs['format_version'] = 3
        fp.attrs['legendre_degree'] = 1
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename


@pytest.fixture
def projected_beaming(coefficient_file, tmp_path):
    """Compile the factor at a fixed angle and release the source file."""

    factor = surface._compile_projected_beaming_factor(0.4, coefficient_file)
    # Evaluation must use the loaded coefficients after the file is closed.
    (tmp_path / 'data' / coefficient_file).unlink()
    return factor


@pytest.fixture
def shadowing_coefficients(tmp_path, monkeypatch):
    """Create affine coefficients with three analytic hemisphere modes."""

    directory = tmp_path / 'data'
    directory.mkdir()
    filename = 'affine-shadowing.h5'
    axes = (
        np.array([0.0, 0.8, np.pi / 2.0]),
        np.array([0.1, 0.55, 1.0]),
        np.array([0.0, 0.5, 1.0]),
    )
    angle, emissivity, solar = np.meshgrid(*axes, indexing='ij')
    grid = np.stack(
        (
            np.sqrt(2.0 * np.pi)
            * (0.8 + 0.2 * angle + 0.4 * emissivity + 0.3 * solar),
            0.1 * solar + 0.03 * angle + 0.02 * emissivity,
            0.1 * angle + 0.05 * emissivity,
        ),
        axis=-1,
    )
    path = directory / filename
    with h5py.File(path, 'w') as fp:
        for name, values in zip(
            ('opening_angle', 'emissivity', 'solar_mu'),
            axes,
        ):
            fp[name] = values
        data = fp.create_dataset(
            'database', data=_fit_legendre_grid(grid, axes, 2)
        )
        data.attrs['parameter_basis'] = 'legendre'
        data.attrs['axes'] = (
            'opening_angle',
            'emissivity',
            'solar_mu',
            'coefficients',
        )
        data.attrs['quantity'] = 'patterned_direct_reflection'
        fp.attrs['format_version'] = 3
        fp.attrs['legendre_degree'] = 2
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename, path, axes, _fit_legendre_grid(grid, axes, 2)


@pytest.fixture
def shadowing_factor(shadowing_coefficients):
    """Compile an off-grid parameter pair and release the source file."""

    filename, path, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(0.4, 0.7, filename)
    path.unlink()
    return factor
