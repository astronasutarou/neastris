"""Checks for crater shadowing patterns and physical boundary cases."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material import surface
from neastris.material.crater import _shadowing_pattern

from ._shadowing_reference import multiple_scattering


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
    return multiple_scattering(0.4, 0.7) + (
        _shadowing_pattern(0.4, solar, observer, azimuth)
        * amplitude
        / observer
    )


@pytest.mark.parametrize(
    'shape',
    [(1,), (2, 1, 3), (2, 0)],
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


@pytest.mark.parametrize('emissivity', [0.7, 1.0])
def test_shadowing_clips_direct_reflection_and_preservesmultiple_scattering(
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
    baseline = multiple_scattering(0.4, emissivity)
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


@pytest.mark.parametrize('azimuth', [-np.pi, np.pi])
def test_hemisphere_preserves_constant_shadowed_wall_reflection(
    shadowing_coefficients,
    monkeypatch,
    azimuth,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(np.pi / 2, 0.7, filename)
    phase = np.linspace(0.05, np.pi / 2 - 0.05, 41)

    def reject_calculation(*args, **kwargs):
        pytest.fail('zero-pattern directions must use the analytic baseline')

    monkeypatch.setattr(surface, 'hemispherical_basis', reject_calculation)
    monkeypatch.setattr(
        surface.RegularGridInterpolator,
        '__call__',
        reject_calculation,
    )

    actual = factor(np.cos(phase), np.sin(phase), azimuth)

    assert_allclose(actual, 0.3 / (4.0 - 2.0 * 0.3), atol=1e-14)


def test_shallow_crater_keeps_direct_reflection_in_half_crater_shadow(
    shadowing_coefficients,
):
    filename, _, _, _ = shadowing_coefficients
    factor = surface._compile_shadowing_factor(0.4, 0.7, filename)

    actual = factor(0.5, 0.5, np.pi)

    assert_allclose(actual, _analytic_shadowing(0.5, 0.5, np.pi), atol=1e-14)
    assert actual[0] > multiple_scattering(0.4, 0.7)


def test_shadowing_keeps_fractional_reflection_at_integer_normal_incidence(
    shadowing_factor,
):
    actual = shadowing_factor(1, 1, 0)

    assert_allclose(actual, _analytic_shadowing(1.0, 1.0, 0.0), atol=1e-14)
