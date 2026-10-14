"""Geometric limits of the fixed direct-reflection prefactor."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material.crater import _shadowing_pattern


def test_flat_pattern_is_unity_for_all_paired_directions():
    solar = np.array([0.0, 0.2, 0.7, 1.0])
    observer = np.array([0.8, 0.3, 0.5, 1.0])
    azimuth = np.array([-np.pi, -0.4, 0.7, np.pi])

    actual = _shadowing_pattern(0.0, solar, observer, azimuth)

    assert_array_equal(actual, np.ones(4))


@pytest.mark.parametrize('azimuth', [-np.pi, np.pi])
def test_hemisphere_pattern_vanishes_for_disjoint_wall_regions(azimuth):
    solar = np.array([0.2, 0.5, 0.6, 0.8])
    observer = np.array([0.2, 0.5, 0.8, 0.6])

    actual = _shadowing_pattern(np.pi / 2, solar, observer, azimuth)

    assert_array_equal(actual, np.zeros(4))


@pytest.mark.parametrize('delta', [1e-8, 1e-4, 0.2])
def test_hemisphere_pattern_resolves_a_narrow_visible_lit_lune(delta):
    # At i=e=pi/4 the common wall region is a lune of area delta.
    mu = np.sqrt(0.5)

    actual = _shadowing_pattern(np.pi / 2, mu, mu, np.pi - delta)

    assert_allclose(actual, delta / (2.0 * np.pi), rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize('angle', [np.pi / 6, np.pi / 3, 1.4])
def test_shallow_pattern_stays_positive_when_half_crater_regions_are_disjoint(
    angle,
):
    actual = _shadowing_pattern(angle, 0.8, 0.6, np.pi)

    assert_allclose(actual, np.cos(angle), atol=1e-14)
    assert actual > 0.0


def test_hemisphere_keeps_overlap_at_quadrature_for_a_tilted_facet():
    # A normal tilted out of the Sun-observer plane has shared lit walls.
    solar = observer = np.sqrt((1.0 - 0.5**2) / 2.0)
    azimuth = np.arccos(-solar * observer / (1.0 - solar**2))

    actual = _shadowing_pattern(np.pi / 2, solar, observer, azimuth)

    assert actual > 0.0


def test_pattern_is_symmetric_in_azimuth_and_exchanging_directions():
    solar = np.array([[0.2], [0.7]])
    observer = np.array([0.3, 0.6, 0.9])
    azimuth = np.array([-2.5, 0.4, 1.7])

    actual = _shadowing_pattern(1.1, solar, observer, azimuth)

    assert actual.shape == (2, 3)
    assert np.all((actual >= np.cos(1.1)) & (actual <= 1.0))
    assert_allclose(actual, _shadowing_pattern(1.1, solar, observer, -azimuth))
    assert_allclose(actual, _shadowing_pattern(1.1, observer, solar, azimuth))
