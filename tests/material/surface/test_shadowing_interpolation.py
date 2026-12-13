"""Checks for crater shadowing polynomial evaluation and file formats."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.polynomial.legendre import legval3d

from neastris.material import surface
from neastris.material.crater import (
    _hemispherical_indices,
    _shadowing_pattern,
    hemispherical_basis,
)

from ._shadowing_reference import multiple_scattering


@pytest.mark.parametrize(
    ('angle', 'emissivity', 'reversed_axes'),
    [
        (0.43, 0.67, ()),
        (0.43, 0.67, (0,)),
        (0.43, 0.67, (1,)),
        (0.43, 0.67, (2,)),
        (0.43, 0.67, (0, 1, 2)),
        (0.0, 0.1, ()),
        (np.pi / 2.0, 1.0, ()),
    ],
)
def test_fixed_parameter_contraction_matches_full_polynomial(
    shadowing_coefficients,
    reversed_axes,
    angle,
    emissivity,
):
    filename, path, axes, original = shadowing_coefficients
    axes = list(axes)
    grid = np.random.default_rng(741).uniform(0.1, 1.0, size=original.shape)
    names = ('opening_angle', 'emissivity', 'solar_mu')
    for axis in reversed_axes:
        axes[axis] = axes[axis][::-1]
    with h5py.File(path, 'r+') as fp:
        for name, values in zip(names, axes):
            fp[name][...] = values
        fp['database'][...] = grid
    factor = surface._compile_shadowing_factor(angle, emissivity, filename)
    solar = np.array([0.0, 0.15, 0.5, 0.9, 1.0])
    observer = np.array([0.3, 0.4, 0.7, 0.8, 1.0])
    azimuth = np.array([-0.3, 0.1, 0.7, 1.2, 1.8])
    coordinates = [
        2.0 * (value - np.min(axis)) / np.ptp(axis) - 1.0
        for value, axis in zip((angle, emissivity, solar), axes)
    ]
    coordinates = np.broadcast_arrays(*coordinates)
    coefficients = np.stack(
        [legval3d(*coordinates, grid[..., i]) for i in range(3)],
        axis=-1,
    )
    n, m = _hemispherical_indices(1)
    amplitude = np.maximum(
        np.sum(
            coefficients
            * hemispherical_basis(
                n,
                m,
                observer,
                azimuth,
            ),
            axis=-1,
        ),
        0.0,
    )
    expected = multiple_scattering(angle, emissivity) + (
        _shadowing_pattern(angle, solar, observer, azimuth)
        * amplitude
        / observer
    )
    expected[solar == 0.0] = 0.0

    actual = factor(solar, observer, azimuth)

    assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize(
    ('angle', 'emissivity'),
    [(-0.1, 0.7), (np.pi, 0.7), (0.4, 0.0), (0.4, 1.1)],
)
def test_fixed_parameters_outside_grid_return_zero(
    shadowing_coefficients,
    angle,
    emissivity,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(angle, emissivity, filename)

    actual = factor(np.array([0.3, 0.7]), 0.7, 0.3)

    assert_array_equal(actual, np.zeros(2))


def test_shadowing_rejects_mismatched_database_axes(shadowing_coefficients):
    filename, path, _, _ = shadowing_coefficients
    with h5py.File(path, 'r+') as fp:
        fp['database'].attrs['axes'] = (
            'opening_angle',
            'solar_mu',
            'emissivity',
            'coefficients',
        )

    with pytest.raises(ValueError, match='database axes'):
        surface._compile_shadowing_factor(0.4, 0.7, filename)


def test_shadowing_rejects_wrong_database_dimensions(shadowing_coefficients):
    filename, path, _, grid = shadowing_coefficients
    with h5py.File(path, 'r+') as fp:
        del fp['database']
        fp['database'] = grid[..., np.newaxis]

    with pytest.raises(ValueError, match='database must have shape'):
        surface._compile_shadowing_factor(0.4, 0.7, filename)


@pytest.mark.parametrize(
    ('version', 'quantity'),
    [(2, 'patterned_direct_reflection'), (3, 'shadowing')],
)
def test_shadowing_rejects_incompatible_coefficient_normalization(
    shadowing_coefficients,
    version,
    quantity,
):
    filename, path, _, _ = shadowing_coefficients
    with h5py.File(path, 'r+') as fp:
        fp.attrs['format_version'] = version
        fp['database'].attrs['quantity'] = quantity

    with pytest.raises(ValueError, match='regenerate'):
        surface._compile_shadowing_factor(0.4, 0.7, filename)
