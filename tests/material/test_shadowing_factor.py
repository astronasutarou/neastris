"""Checks for interpolated spherical-crater reflection ratios."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import RegularGridInterpolator

from neastris.material import surface
from neastris.material.crater import (
    _hemispherical_indices,
    _shadowing_pattern,
    hemispherical_basis,
)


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
        data = fp.create_dataset('database', data=grid)
        data.attrs['axes'] = (
            'opening_angle',
            'emissivity',
            'solar_mu',
            'coefficients',
        )
        data.attrs['quantity'] = 'patterned_direct_reflection'
        fp.attrs['format_version'] = 2
    monkeypatch.setattr(surface, 'files', lambda package: tmp_path)
    return filename, path, axes, grid


@pytest.fixture
def shadowing_factor(shadowing_coefficients):
    """Compile an off-grid parameter pair and release the source file."""

    filename, path, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(0.4, 0.7, filename)
    path.unlink()
    return factor


def _analytic_shadowing(solar, observer, azimuth):
    """Evaluate the affine grid's analytic angular pattern."""

    polar = 2.0 * observer - 1.0
    amplitude = (
        0.8
        + 0.2 * 0.4
        + 0.4 * 0.7
        + 0.3 * solar
        + (0.1 * solar + 0.03 * 0.4 + 0.02 * 0.7)
        * np.sqrt(3.0 / (2.0 * np.pi))
        * polar
        - (0.1 * 0.4 + 0.05 * 0.7)
        * np.sqrt(3.0 / (2.0 * np.pi))
        * np.sqrt(1.0 - polar**2)
        * np.cos(azimuth)
    )
    return _multiple_scattering(0.4, 0.7) + (
        _shadowing_pattern(0.4, solar, observer, azimuth)
        * amplitude
        / observer
    )


def _multiple_scattering(angle, emissivity):
    """Evaluate the analytic uniform-reflection contribution."""

    s = np.sin(angle / 2.0) ** 2
    albedo = 1.0 - emissivity
    return albedo * s * (1.0 - s) / (1.0 - albedo * s)


@pytest.mark.parametrize(
    'shape',
    [(4,), (1,), (2, 3), (2, 1, 3), (2, 0), (0, 3)],
)
def test_shadowing_preserves_direction_axes_and_matches_analytic_pattern(
    shadowing_factor,
    shape,
):
    count = np.prod(shape)
    solar = np.linspace(0.15, 0.9, count).reshape(shape)
    observer = np.linspace(0.2, 0.8, count).reshape(shape)
    azimuth = np.linspace(-0.7, 1.2, count).reshape(shape)

    actual = shadowing_factor(solar, observer, azimuth)

    assert actual.shape == shape
    assert_allclose(
        actual,
        _analytic_shadowing(solar, observer, azimuth),
        atol=1e-14,
    )


def test_shadowing_broadcasts_scalar_and_array_directions(shadowing_factor):
    solar = np.array([[0.2], [0.8]])
    observer = np.array([0.1, 0.5, 0.9])

    actual = shadowing_factor(solar, observer, 0.3)

    assert actual.shape == (2, 3)
    assert_allclose(
        actual,
        _analytic_shadowing(solar, observer, 0.3),
        atol=1e-14,
    )
    scalar = shadowing_factor(0.4, 0.7, 0.3)
    assert scalar.shape == (1,)
    assert_allclose(scalar, _analytic_shadowing(0.4, 0.7, 0.3), atol=1e-14)


@pytest.mark.parametrize('reversed_axes', [(), (0,), (1,), (2,), (0, 1, 2)])
@pytest.mark.parametrize(
    ('angle', 'emissivity'),
    [(0.0, 0.1), (0.43, 0.67), (np.pi / 2.0, 1.0)],
)
def test_fixed_parameter_interpolation_matches_full_grid(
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
        grid = np.flip(grid, axis=axis)
    with h5py.File(path, 'r+') as fp:
        for name, values in zip(names, axes):
            fp[name][...] = values
        fp['database'][...] = grid
    factor = surface._compile_shadowing_factor(angle, emissivity, filename)
    solar = np.array([0.0, 0.15, 0.5, 0.9, 1.0])
    observer = np.array([0.3, 0.4, 0.7, 0.8, 1.0])
    azimuth = np.array([-0.3, 0.1, 0.7, 1.2, 1.8])
    points = np.stack(np.broadcast_arrays(angle, emissivity, solar), axis=-1)
    coefficients = RegularGridInterpolator(tuple(axes), grid)(points)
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
    expected = _multiple_scattering(angle, emissivity) + (
        _shadowing_pattern(angle, solar, observer, azimuth)
        * amplitude
        / observer
    )
    expected[solar == 0.0] = 0.0

    actual = factor(solar, observer, azimuth)

    assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize('emissivity', [0.7, 1.0])
def test_shadowing_clips_direct_reflection_and_preserves_multiple_scattering(
    shadowing_coefficients,
    emissivity,
):
    filename, path, _, original = shadowing_coefficients
    grid = np.zeros_like(original)
    grid[..., 0] = np.sqrt(2.0 * np.pi) * np.array([-1.0, 2.0, 3.0])
    with h5py.File(path, 'r+') as fp:
        fp['database'][...] = grid
    factor = surface._compile_shadowing_factor(0.4, emissivity, filename)
    solar = np.array([0.05, 0.25, 0.5, 0.75])
    baseline = _multiple_scattering(0.4, emissivity)
    expected = baseline + (
        _shadowing_pattern(0.4, solar, 0.7, 0.3)
        * np.array([0.0, 0.5, 2.0, 2.5])
        / 0.7
    )

    actual = factor(solar, 0.7, 0.3)

    assert_allclose(actual, expected, atol=1e-14)
    assert actual[0] == baseline
    assert actual[-1] > 1.0


def test_shadowing_zeroes_unilluminated_hidden_and_outside_grid_directions(
    shadowing_factor,
):
    solar = np.array([-0.2, 0.0, 0.4, 0.5, 1.2, 0.7])
    observer = np.array([0.7, 0.7, 0.0, -0.3, 0.7, 0.7])
    expected = np.zeros(6)
    expected[-1] = _analytic_shadowing(0.7, 0.7, 0.3)

    actual = shadowing_factor(solar, observer, 0.3)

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


@pytest.mark.parametrize(
    ('solar', 'observer'),
    [
        (np.empty((0, 3)), 0.7),
        (np.array([-0.2, 0.0]), 0.7),
        (0.5, np.array([-0.2, 0.0])),
    ],
)
def test_shadowing_skips_interpolation_and_basis_for_inactive_directions(
    shadowing_factor,
    monkeypatch,
    solar,
    observer,
):
    def reject_calculation(*args, **kwargs):
        pytest.fail('inactive directions must not interpolate or expand')

    monkeypatch.setattr(surface, 'hemispherical_basis', reject_calculation)
    monkeypatch.setattr(
        surface.RegularGridInterpolator,
        '__call__',
        reject_calculation,
    )

    actual = shadowing_factor(solar, observer, 0.3)

    shape = np.broadcast_shapes(np.shape(solar), np.shape(observer))
    assert actual.shape == shape
    assert_array_equal(actual, np.zeros(shape))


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


@pytest.mark.parametrize('azimuth', [-np.pi, np.pi])
def test_hemisphere_preserves_constant_shadowed_wall_reflection(
    shadowing_coefficients,
    azimuth,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(np.pi / 2, 0.7, filename)
    phase = np.linspace(0.05, np.pi / 2 - 0.05, 41)

    actual = factor(np.cos(phase), np.sin(phase), azimuth)

    assert_allclose(actual, 0.3 / (4.0 - 2.0 * 0.3), atol=1e-14)


def test_shadowed_hemisphere_skips_interpolation_and_expansion(
    shadowing_coefficients,
    monkeypatch,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(np.pi / 2, 0.7, filename)

    def reject_calculation(*args, **kwargs):
        pytest.fail('zero-pattern directions must use the analytic baseline')

    monkeypatch.setattr(surface, 'hemispherical_basis', reject_calculation)
    monkeypatch.setattr(
        surface.RegularGridInterpolator,
        '__call__',
        reject_calculation,
    )

    actual = factor(np.array([0.5, 0.6]), np.array([0.5, 0.8]), np.pi)

    assert_allclose(actual, 0.3 / (4.0 - 2.0 * 0.3), atol=1e-14)


def test_shallow_crater_keeps_direct_reflection_in_half_crater_shadow(
    shadowing_coefficients,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(0.4, 0.7, filename)

    actual = factor(0.5, 0.5, np.pi)

    assert_allclose(actual, _analytic_shadowing(0.5, 0.5, np.pi), atol=1e-14)
    assert actual[0] > _multiple_scattering(0.4, 0.7)


@pytest.mark.parametrize(
    ('version', 'quantity'),
    [(1, 'shadowing'), (1, 'patterned_direct_reflection'), (2, 'shadowing')],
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


def test_shadowing_keeps_fractional_reflection_at_integer_normal_incidence(
    shadowing_factor,
):
    actual = shadowing_factor(1, 1, 0)

    assert_allclose(actual, _analytic_shadowing(1.0, 1.0, 0.0), atol=1e-14)
