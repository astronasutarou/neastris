"""Checks for facet-wise coordinates in crater Legendre expansions."""

import h5py
import numpy as np
import pytest
from numpy.polynomial.legendre import legval
from numpy.testing import assert_allclose

from neastris.material import surface
from neastris.material.crater import (
    _hemispherical_indices,
    hemispherical_basis,
)


_AXIS_NAMES = (
    'opening_angle',
    'solar_mu',
    'log_coupling_coefficient',
    'subsurface_temperature_ratio',
    'log_lambda_T',
)


def _evaluate_polynomial(coefficients, axes, coordinates):
    """Evaluate a small tensor independently using scalar Clenshaw calls."""

    coordinates = np.broadcast_arrays(*coordinates)
    result = np.zeros(coordinates[0].shape + (coefficients.shape[-1],))
    for index in np.ndindex(coordinates[0].shape):
        values = [coordinate[index] for coordinate in coordinates]
        if any(
            not np.min(axis) <= value <= np.max(axis)
            for axis, value in zip(axes, values)
        ):
            continue
        value = coefficients
        for axis, coordinate in zip(axes, values):
            x = 2.0 * (coordinate - np.min(axis)) / np.ptp(axis) - 1.0
            value = legval(x, value)
        result[index] = value
    return result


@pytest.fixture
def thermal_coefficient_file(tmp_path, monkeypatch):
    """Write a degree-two tensor with six independent hemisphere modes."""

    directory = tmp_path / 'data'
    directory.mkdir()
    filename = 'thermal.h5'
    axes = (
        np.array([0.0, 0.8, np.pi / 2.0]),
        np.array([0.1, 0.6, 0.9]),
        np.array([-1.0, 0.0, 1.0]),
        np.array([0.0, 0.4, 1.0]),
        np.array([-4.0, -2.5, -1.0]),
    )
    coefficients = np.random.default_rng(241).uniform(
        -0.1, 0.1, size=(3, 3, 3, 3, 3, 6),
    )
    with h5py.File(directory / filename, 'w') as fp:
        for name, axis in zip(_AXIS_NAMES, axes):
            fp[name] = axis
        dataset = fp.create_dataset('database', data=coefficients)
        dataset.attrs['axes'] = _AXIS_NAMES + ('coefficients',)
        dataset.attrs['parameter_basis'] = 'legendre'
        dataset.attrs['quantity'] = 'projected_beaming_factor'
        fp.attrs['format_version'] = 3
        fp.attrs['legendre_degree'] = 2
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename, directory / filename, axes, coefficients


@pytest.mark.parametrize(
    ('opening_angle', 'reversed_axes'),
    [
        (0.43, ()),
        (0.43, (0,)),
        (0.43, (1,)),
        (0.43, (2,)),
        (0.43, (3,)),
        (0.43, (4,)),
        (0.43, (0, 1, 2, 3, 4)),
        (0.0, ()),
        (np.pi / 2, ()),
    ],
)
def test_contracted_thermal_expansion_matches_full_polynomial(
    thermal_coefficient_file,
    opening_angle,
    reversed_axes,
):
    filename, path, axes, coefficients = thermal_coefficient_file
    axes = list(axes)
    with h5py.File(path, 'r+') as fp:
        for axis in reversed_axes:
            axes[axis] = axes[axis][::-1]
            fp[_AXIS_NAMES[axis]][...] = axes[axis]
    factor = surface._compile_projected_beaming_factor(opening_angle, filename)
    path.unlink()
    solar = np.broadcast_to(np.array([0.1, 0.4, 0.9, 1.0]), (3, 4))
    observer = np.linspace(0.1, 0.9, 12).reshape(3, 4)
    azimuth = np.linspace(-0.8, 1.3, 12).reshape(3, 4)
    coupling = np.array([0.1, 0.7, 10.0])
    bath_ratio = np.array([0.0, 0.3, 1.0])
    wavelength = np.array([1e-9, 1e-4 / 500.0, 5e-6, 0.1 / 500.0, 1e-3])
    values = _evaluate_polynomial(
        coefficients,
        axes,
        (
            opening_angle,
            solar[..., np.newaxis],
            np.log10(coupling)[:, np.newaxis, np.newaxis],
            bath_ratio[:, np.newaxis, np.newaxis],
            np.log10(wavelength * 500.0),
        ),
    )
    n, m = _hemispherical_indices(2)
    basis = hemispherical_basis(
        n, m, observer.ravel(), azimuth.ravel(),
    ).reshape(*observer.shape, 6)
    expected = np.sum(values * basis[..., np.newaxis, :], axis=-1)

    actual = factor(
        solar, observer, azimuth, coupling, bath_ratio, wavelength, 500.0,
    )

    assert actual.shape == (3, 4, 5)
    assert_allclose(actual, expected, atol=1e-14)


def test_constant_mode_preserves_hemisphere_normalization(
    thermal_coefficient_file,
):
    filename, path, _, _ = thermal_coefficient_file
    coefficients = np.zeros((3, 3, 3, 3, 3, 3))
    coefficients[0, 0, 0, 0, 0, 0] = np.sqrt(np.pi / 2.0)
    coefficients[0, 0, 0, 1, 0, 1] = 0.1
    with h5py.File(path, 'r+') as fp:
        del fp['database']
        fp['solar_mu'][...] = [0.0, 0.4, 1.0]
        data = fp.create_dataset('database', data=coefficients)
        data.attrs['axes'] = _AXIS_NAMES + ('coefficients',)
        data.attrs['parameter_basis'] = 'legendre'
        data.attrs['quantity'] = 'projected_beaming_factor'
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    observer = (
        (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3.0)) / 2.0
    )[np.newaxis, :]
    bath_ratio = np.array([0.0, 0.4, 1.0])[:, np.newaxis]
    expected = (
        0.5 + 0.1 * (2.0 * bath_ratio - 1.0)
        * np.sqrt(3.0 / (2.0 * np.pi)) * (2.0 * observer - 1.0)
    )
    actual = factor(
        0.0, observer, 0.3, 1.0, bath_ratio, [2e-6, 1e-5], 500.0,
    )

    assert actual.shape == (3, 2, 2)
    assert_allclose(
        actual, np.broadcast_to(expected[..., np.newaxis], (3, 2, 2)),
    )
    assert_allclose(np.pi * actual.sum(axis=1), np.pi)


@pytest.mark.parametrize('parameter', ['coupling', 'bath_ratio'])
def test_facet_parameters_can_change_between_calls(
    thermal_coefficient_file,
    parameter,
):
    filename, _, _, _ = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    coupling = np.array([0.1, 0.7, 10.0]) if parameter == 'coupling' else 1.0
    bath_ratio = (
        np.array([0.0, 0.4, 1.0]) if parameter == 'bath_ratio' else 0.7
    )
    original = factor(0.4, 0.6, 0.3, coupling, bath_ratio, [2e-6, 1e-5], 500.0)
    if parameter == 'coupling':
        coupling = coupling[::-1]
    else:
        bath_ratio = bath_ratio[::-1]
    actual = factor(0.4, 0.6, 0.3, coupling, bath_ratio, [2e-6, 1e-5], 500.0)

    assert_allclose(actual, original[::-1])
    assert not np.allclose(actual, original)


def test_compiler_rejects_mismatched_database_axis_metadata(
    thermal_coefficient_file,
):
    filename, path, _, _ = thermal_coefficient_file
    with h5py.File(path, 'r+') as fp:
        fp['database'].attrs['axes'] = (
            'opening_angle', 'log_coupling_coefficient', 'solar_mu',
            'subsurface_temperature_ratio', 'log_lambda_T', 'coefficients',
        )

    with pytest.raises(ValueError, match='database axes'):
        surface._compile_projected_beaming_factor(0.43, filename)


@pytest.mark.parametrize(
    ('coupling', 'bath_ratio'),
    [
        (np.array([0.01, 100.0]), 0.7),
        (np.array([0.0, -0.1]), 0.7),
        (1.0, np.array([-0.1, -0.2])),
    ],
)
def test_outside_parameters_preserve_nighttime_smooth_pattern(
    thermal_coefficient_file,
    coupling,
    bath_ratio,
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
            solar, observer, 0.2, coupling, bath_ratio, wavelength, 500.0,
        )

    assert_allclose(actual, expected)


@pytest.mark.parametrize('directions', ['scalar', 'facet', 'time'])
def test_expansion_pairs_facet_and_time_thermal_coordinates(
    thermal_coefficient_file,
    directions,
):
    filename, _, axes, coefficients = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    coupling = np.array([[0.1, 0.7, 1.0], [3.0, 8.0, 10.0]])
    bath_ratio = np.array([[0.0, 0.4, 1.0], [0.9, 0.2, 0.7]])
    solar = {
        'scalar': 0.4,
        'facet': np.array([0.4, 0.7]),
        'time': np.array([[0.1, 0.4, 0.9], [0.2, 0.7, 0.5]]),
    }[directions]
    wavelength = np.array([2e-6, 1e-5])
    paired_solar = solar[:, np.newaxis] if np.ndim(solar) == 1 else solar
    values = _evaluate_polynomial(
        coefficients, axes,
        (
            0.43, np.asarray(paired_solar)[..., np.newaxis],
            np.log10(coupling)[..., np.newaxis], bath_ratio[..., np.newaxis],
            np.log10(wavelength * 500.0),
        ),
    )
    n, m = _hemispherical_indices(2)
    expected = np.sum(values * hemispherical_basis(n, m, 0.7, 0.3), axis=-1)

    actual = factor(solar, 0.7, 0.3, coupling, bath_ratio, wavelength, 500.0)

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-14)


def test_bath_ratios_above_one_use_upper_endpoint_response(
    thermal_coefficient_file,
):
    filename, _, _, _ = thermal_coefficient_file
    factor = surface._compile_projected_beaming_factor(0.43, filename)
    solar = np.array([[0.4, 0.6, -0.2], [0.8, 0.2, 0.5]])
    ratio = np.array([[0.4, 1.04, 1.0], [1.2, 0.0, 0.7]])
    coupling = np.array([0.7, 2.0])
    wavelength = np.array([2e-6, 1e-5])
    expected = factor(
        solar, 0.7, 0.3, coupling, np.minimum(ratio, 1.0), wavelength, 500.0,
    )

    actual = factor(solar, 0.7, 0.3, coupling, ratio, wavelength, 500.0)

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-14)
    assert np.all(np.any(actual[ratio > 1.0] != 0.0, axis=-1))
